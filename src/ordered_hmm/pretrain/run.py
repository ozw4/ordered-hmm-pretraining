"""The encoder runs of the paper.

In every run the random initialization follows the seed only if the loader is built
before the model and the modules are created in the order used here.
"""

from __future__ import annotations

from pathlib import Path

import torch

from ordered_hmm.checkpoint import load_encoder, save_checkpoint
from ordered_hmm.clustering.targets import load_labels
from ordered_hmm.config import CONDITIONS, Config
from ordered_hmm.data.datasets import (
    CropDataset,
    MaskedCropDataset,
    OrderedTargetDataset,
    RotatedPairDataset,
)
from ordered_hmm.data.volume import SeismicVolume
from ordered_hmm.losses import mae_reconstruction_loss, ordered_state_loss
from ordered_hmm.models.barlow_twins import BarlowTwins3D, barlow_twins_loss
from ordered_hmm.models.prototypes import MultiResolutionOrderedPrototypeHeads
from ordered_hmm.models.vit import unfreeze_top_encoder_blocks
from ordered_hmm.pretrain.loop import Objective, build_loader, train
from ordered_hmm.runtime import resolve_device, seed_everything


class Run:
    """Settings, data and device of one pretraining stage."""

    def __init__(self, config: Config, stage: str, device: str | None = None) -> None:
        self.config = config
        self.common = config["pretrain"]
        self.settings = self.common[stage]
        self.device = resolve_device(device)
        self.volume = SeismicVolume.from_directory(config.data_dir)
        seed_everything(config["seed"])

    def dataset(self, kind: type[CropDataset], **options: object) -> CropDataset:
        """Return the crop dataset of one objective."""
        return kind(
            self.volume,
            self.config.crops(),
            seed=self.config["seed"],
            length=self.common["samples_per_epoch"],
            **options,
        )

    def loader(self, dataset: CropDataset, *, drop_last: bool = False):
        """Return the shuffled loader."""
        return build_loader(
            dataset,
            self.settings["batch_size"],
            self.common["workers"],
            self.config["seed"],
            self.device,
            drop_last=drop_last,
        )

    def optimizer(self, parameters) -> torch.optim.Optimizer:
        """Return AdamW with the settings of this stage."""
        return torch.optim.AdamW(
            parameters, lr=self.settings["lr"], weight_decay=self.common["weight_decay"]
        )

    def train(
        self, objective: Objective, loader, output: Path, max_steps: int | None
    ) -> None:
        """Run the epochs of this stage."""
        train(
            objective,
            loader,
            output,
            epochs=self.settings["epochs"],
            precision=self.settings["precision"],
            grad_clip=self.common["grad_clip"],
            device=self.device,
            max_steps=max_steps,
        )


def pretrain_random(config: Config) -> Path:
    """Save the untrained encoder."""
    seed_everything(config["seed"])
    output = config.source_checkpoint("random")
    save_checkpoint(output, model=config.build_encoder().state_dict(), epoch=0, step=0)
    return output


def pretrain_mae(
    config: Config,
    *,
    continued: bool = False,
    device: str | None = None,
    max_steps: int | None = None,
) -> Path:
    """Train the masked autoencoder, or continue it without pseudo-labels.

    The continuation updates the last encoder block and the reconstruction decoder. It
    is the baseline with the same number of additional epochs as pseudo-label training.
    """
    run = Run(config, "mae_continue" if continued else "mae", device)
    mae = run.common["mae"]
    loader = run.loader(run.dataset(MaskedCropDataset, mask_ratio=mae["mask_ratio"]))
    model = config.build_encoder().to(run.device)
    output = config.source_checkpoint("mae")
    parameters = list(model.parameters())
    if continued:
        load_encoder(output, model)
        output = config.checkpoint("mae", "none")
        unfreeze_top_encoder_blocks(model, run.settings["unfreeze_blocks"])
        for module in (
            model.mask_token,
            model.encoder_to_decoder,
            model.decoder,
            model.prediction_head,
        ):
            module.requires_grad_(requires_grad=True)
        parameters = [p for p in model.parameters() if p.requires_grad]

    def loss(batch: dict) -> dict:
        return mae_reconstruction_loss(
            **model(batch["x"], batch["mask"]),
            spatial_mask=batch["mask"],
            valid_mask=batch["valid"],
            patch_size=model.patch_size,
            visible_weight=mae["visible_weight"],
            eps=mae["target_eps"],
            min_std=mae["target_min_std"],
        )

    objective = Objective(
        {"model": model}, parameters, run.optimizer(parameters), loss, model.train
    )
    run.train(objective, loader, output, max_steps)
    return output


def pretrain_barlow_twins(
    config: Config, *, device: str | None = None, max_steps: int | None = None
) -> Path:
    """Train the encoder with local Barlow Twins on rotated views."""
    run = Run(config, "bt", device)
    s = run.settings
    data = run.dataset(
        RotatedPairDataset,
        regions=s["regions"],
        window=tuple(s["window"]),
        noise_std=s["noise_std"],
    )
    loader = run.loader(data, drop_last=True)
    backbone = config.build_encoder().to(run.device)
    model = BarlowTwins3D(backbone, s["projector_dim"]).to(run.device)
    parameters = list(model.pretraining_parameters())

    def loss(batch: dict) -> dict:
        z_a, z_b = model(**batch)
        return barlow_twins_loss(
            z_a, z_b, redundancy_weight=s["redundancy_weight"], eps=s["eps"]
        )

    objective = Objective(
        {"model": backbone, "projector": model.projector},
        parameters,
        run.optimizer(parameters),
        loss,
        model.train,
    )
    output = config.source_checkpoint("bt")
    run.train(objective, loader, output, max_steps)
    return output


def pretrain_ordered(
    config: Config,
    init: str,
    condition: str,
    *,
    device: str | None = None,
    max_steps: int | None = None,
) -> Path:
    """Train the last encoder block and prototype heads on fixed pseudo-labels."""
    method, ks = CONDITIONS[condition]
    run = Run(config, "ordered", device)
    s = run.settings
    labels = load_labels(config.target_dir(init, method), ks)
    loader = run.loader(run.dataset(OrderedTargetDataset, labels=labels))
    model = load_encoder(config.source_checkpoint(init), config.build_encoder())
    unfreeze_top_encoder_blocks(model, s["unfreeze_blocks"])
    model.to(run.device)
    # The published runs built a second encoder for diagnostics at this point. Building
    # and dropping it keeps the random state, and hence the initial heads, identical.
    config.build_encoder()
    heads = MultiResolutionOrderedPrototypeHeads(
        model.encoder_dim, ks, s["projection_dim"], s["temperature"]
    ).to(run.device)
    encoder_parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = run.optimizer(
        [
            {"params": list(heads.parameters()), "lr": s["lr"]},
            {"params": encoder_parameters, "lr": s["encoder_lr"]},
        ]
    )

    def set_mode() -> None:
        # Only the updated block leaves evaluation mode.
        model.eval()
        for block in model.encoder.layers[-s["unfreeze_blocks"] :]:
            block.train()
        heads.train()

    def loss(batch: dict) -> dict:
        tokens, _, _ = model.encode_tokens(batch["x"], batch["valid"])
        return ordered_state_loss(
            heads(tokens),
            {k: batch[f"k{k}"].flatten(1) for k in ks},
            batch["supervised"].flatten(1),
            usage_weight=s["usage_weight"],
            entropy_floor_fraction=s["entropy_floor_fraction"],
        )

    objective = Objective(
        {"model": model, "heads": heads},
        [*encoder_parameters, *heads.parameters()],
        optimizer,
        loss,
        set_mode,
    )
    output = config.checkpoint(init, condition)
    run.train(objective, loader, output, max_steps)
    return output
