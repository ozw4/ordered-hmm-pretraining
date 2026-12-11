"""Command line interface. Run the stages in the order given in docs/reproduce.md."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from ordered_hmm.config import CONDITIONS, INITIALIZATIONS, SIZES, SURVEYS, load_config

#: Survey, section and layout of every figure drawn from data.
FIGURES = {
    2: ("f3", "crossline", 530),
    3: ("parihaka", "inline", 566),
    4: ("volve", "crossline", 2211),
    5: ("f3", "crossline", 765),
    6: ("f3", "crossline", 530),
}
PRETRAIN_STAGES = ("random", "mae", "bt", "mae-continue", "ordered")


def build_parser() -> argparse.ArgumentParser:
    """Return the parser with one subcommand per stage."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config-dir", type=Path, default=Path("configs"))
    common.add_argument("--data-root", type=Path, default=Path("data"))
    common.add_argument("--run-root", type=Path, default=Path("runs"))
    survey = argparse.ArgumentParser(add_help=False, parents=[common])
    survey.add_argument("--survey", choices=SURVEYS, required=True)
    device = argparse.ArgumentParser(add_help=False)
    device.add_argument("--device", help="PyTorch device; default is CUDA if available")

    parser = argparse.ArgumentParser(prog="ordered-hmm", description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)

    def stage(name: str, text: str, *parents: argparse.ArgumentParser):
        return stages.add_parser(name, help=text, description=text, parents=parents)

    p = stage("prepare", "Convert the downloaded files of a survey.", survey)
    p.add_argument("--raw", type=Path, required=True, help="directory of raw files")

    p = stage("pretrain", "Train one encoder.", survey, device)
    p.add_argument("objective", choices=PRETRAIN_STAGES)
    p.add_argument("--init", choices=INITIALIZATIONS, help="for 'ordered'")
    labeled = [name for name, labels in CONDITIONS.items() if labels]
    p.add_argument("--condition", choices=labeled, help="for 'ordered'")
    p.add_argument("--max-steps", type=int, help="stop early, for a trial run")

    p = stage("embed", "Extract token embeddings of a whole survey.", survey, device)
    p.add_argument("--init", choices=INITIALIZATIONS, required=True)
    p.add_argument(
        "--condition",
        choices=("source", *CONDITIONS),
        required=True,
        help="'source' is the encoder that provides the pseudo-labels",
    )

    p = stage("targets", "Cluster the source embeddings into pseudo-labels.", survey)
    p.add_argument("method", choices=("hmm", "kmeans"))
    p.add_argument("--init", choices=INITIALIZATIONS, required=True)

    p = stage("decode", "Train and test downstream decoders.", survey, device)
    p.add_argument("--init", choices=INITIALIZATIONS, required=True)
    p.add_argument("--condition", choices=tuple(CONDITIONS), required=True)
    p.add_argument("--size", choices=SIZES, nargs="+", default=SIZES)
    p.add_argument("--layout", type=int, nargs="+", default=range(5))

    p = stage("figure", "Draw one figure of the paper.", common, device)
    p.add_argument("number", type=int, choices=tuple(FIGURES))
    p.add_argument("--line", type=int, help="draw another line of the same direction")
    p.add_argument("--output", type=Path, help="output path without suffix")

    p = stage("table", "Average the test metrics of finished decoders.", common)
    p.add_argument("number", type=int, choices=(2, 3))
    p.add_argument("--survey", choices=SURVEYS, nargs="+", default=SURVEYS)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Run one stage."""
    parser = build_parser()
    args = parser.parse_args(argv)

    def config(survey: str):
        return load_config(
            survey,
            config_dir=args.config_dir,
            data_root=args.data_root,
            run_root=args.run_root,
        )

    ordered = args.stage == "pretrain" and args.objective == "ordered"
    if ordered and not (args.init and args.condition):
        parser.error("'pretrain ordered' needs --init and --condition")
    RUNNERS[args.stage](args, config)


def _prepare(args: argparse.Namespace, config) -> None:
    from ordered_hmm.surveys import f3, parihaka, volve

    target = config(args.survey).data_dir
    {"f3": f3, "parihaka": parihaka, "volve": volve}[args.survey].prepare(
        args.raw, target
    )
    print(target)


def _pretrain(args: argparse.Namespace, config) -> None:
    from ordered_hmm.pretrain import run

    settings = config(args.survey)
    options = {"device": args.device, "max_steps": args.max_steps}
    if args.objective == "random":
        path = run.pretrain_random(settings)
    elif args.objective == "bt":
        path = run.pretrain_barlow_twins(settings, **options)
    elif args.objective == "ordered":
        path = run.pretrain_ordered(settings, args.init, args.condition, **options)
    else:
        continued = args.objective == "mae-continue"
        path = run.pretrain_mae(settings, continued=continued, **options)
    print(path)


def _embed(args: argparse.Namespace, config) -> None:
    from ordered_hmm import embedding
    from ordered_hmm.checkpoint import load_encoder
    from ordered_hmm.data.volume import SeismicVolume
    from ordered_hmm.runtime import resolve_device

    settings = config(args.survey)
    source = args.condition == "source"
    checkpoint = (
        settings.source_checkpoint(args.init)
        if source
        else settings.checkpoint(args.init, args.condition)
    )
    model = load_encoder(checkpoint, settings.build_encoder())
    output = settings.embedding_dir(args.init, args.condition)
    embedding.save_embeddings(
        output,
        *embedding.extract_embeddings(
            model.to(resolve_device(args.device)),
            SeismicVolume.from_directory(settings.data_dir),
            settings.embedding(),
            settings.preprocessing(),
        ),
    )
    print(output)


def _targets(args: argparse.Namespace, config) -> None:
    from ordered_hmm.clustering.targets import build_labels

    print(build_labels(config(args.survey), args.init, args.method))


def _decode(args: argparse.Namespace, config) -> None:
    from ordered_hmm.decoder.run import run_decoder

    settings = config(args.survey)
    for size in args.size:
        for layout in args.layout:
            output = settings.decoder_dir(args.init, args.condition, layout, size)
            if not (output / "metrics.json").exists():
                run_decoder(
                    settings, args.init, args.condition, layout, size, args.device
                )
            print(output)


def _figure(args: argparse.Namespace, config) -> None:
    from ordered_hmm.figures.comparison import draw_comparison, save_figure
    from ordered_hmm.figures.pseudo_labels import draw_pseudo_labels
    from ordered_hmm.figures.sections import Section

    survey, domain, line = FIGURES[args.number]
    section = Section(config(survey), domain, args.line or line, args.device)
    if args.number == 5:
        figure = draw_pseudo_labels(section)
    else:
        figure = draw_comparison(section, ablation=args.number == 6)
    output = args.output or args.run_root / "figures" / f"figure{args.number}"
    for path in save_figure(figure, output):
        print(path)


def _table(args: argparse.Namespace, config) -> None:
    from ordered_hmm.figures.tables import format_table

    print(format_table([config(survey) for survey in args.survey], args.number))


RUNNERS = {
    "prepare": _prepare,
    "pretrain": _pretrain,
    "embed": _embed,
    "targets": _targets,
    "decode": _decode,
    "figure": _figure,
    "table": _table,
}

if __name__ == "__main__":
    main()
