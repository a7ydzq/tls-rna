import argparse
import logging
from pathlib import Path
from tarfile import TarError

from .catalogue_audit import download_records, inspect_metadata
from .comparison import comparison
from .counts import load_scores
from .intake import read_inputs
from .local_geo import import_files
from .protocol import read_protocol
from .reconciliation import reconcile
from .renal import screen
from .sources import MATURITY, SERIES, Catalog, acquire, catalog
from .storage import write_json
from .study import run, write_study


def arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="follicle-review")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--data", type=Path, default=Path("geo"))
    commands = parser.add_subparsers(dest="action", required=True)
    fetch = commands.add_parser("fetch", help="Retrieve registered GEO sample files")
    fetch.add_argument("--workers", type=int, default=3)
    fetch.add_argument("--series", choices=SERIES)
    fetch.add_argument(
        "--local", type=Path, help="Read registered files or GEO RAW archives offline"
    )
    audit = commands.add_parser("audit", help="Verify all registered files")
    audit.add_argument("--output", type=Path, required=True)
    metadata = commands.add_parser(
        "metadata", help="Cross-check archived GEO and Zenodo records"
    )
    metadata.add_argument("--download", action="store_true")
    metadata.add_argument("--archive", type=Path, required=True)
    metadata.add_argument("--output", type=Path, required=True)
    compare = commands.add_parser("compare", help="Check displayed values against a study run")
    compare.add_argument("--results", type=Path, required=True)
    compare.add_argument("--output", type=Path, required=True)
    replay = commands.add_parser(
        "reconcile", help="Replay stored decisions and verify denominators"
    )
    replay.add_argument("--results", type=Path, required=True)
    replay.add_argument("--output", type=Path, required=True)
    study = commands.add_parser("study", help="Compute RNA contrasts and review budgets")
    study.add_argument("--output", type=Path, required=True)
    study.add_argument(
        "--details", action="store_true", help="Retain individual selection traces"
    )
    study.add_argument("--figures", action="store_true")
    study.add_argument("--set", action="append", default=[], metavar="FIELD=VALUE")
    control = commands.add_parser("control", help="Exercise a separate pairwise training check")
    control.add_argument("--output", type=Path, required=True)
    control.add_argument("--set", action="append", default=[], metavar="FIELD=VALUE")
    return parser


def run_control(
    registry: Catalog, directory: Path, out: Path, overrides: tuple[str, ...]
) -> None:
    from .control import fit_control, read_plan

    plan = read_plan(overrides)
    for asset in registry.required(MATURITY):
        asset.check(directory / asset.name)
    sections = screen(registry, directory).paired
    selected = {s.sample.number: s for s in sections}
    if plan.section not in selected:
        raise ValueError("Control section must have both maturity labels")
    scores = load_scores(selected[plan.section], directory, read_protocol())
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Choose an empty control directory")
    result = fit_control(scores, plan, out / "state.pt")
    write_json(out / "control.json", result)


def execute(args: argparse.Namespace) -> None:
    registry = catalog(args.root)
    if args.action == "fetch":
        if args.local is not None:
            summary = import_files(registry, args.local, args.data, args.series)
        else:
            summary = acquire(registry, args.data, args.workers, args.series)
        logging.info("Verified GEO files %s", summary)
    elif args.action == "audit":
        write_json(args.output, read_inputs(registry, args.data, read_protocol()).files)
    elif args.action == "metadata":
        if args.download:
            download_records(args.root, registry, args.archive)
        write_json(args.output, inspect_metadata(args.root, registry, args.archive))
    elif args.action == "compare":
        result = comparison(args.root, args.results, args.output)
        logging.info("Displayed values %s", result)
        if result["status"] != "PASS":
            raise ValueError("Differences from the printed values")
    elif args.action == "reconcile":
        write_json(args.output, reconcile(args.results))
    elif args.action == "control":
        run_control(registry, args.data, args.output, tuple(args.set))
    elif args.action == "study":
        protocol = read_protocol(tuple(args.set))
        study = run(registry, args.data, protocol)
        write_study(study, args.output, args.details, args.figures)
        logging.info("Completed %d paired sections", len(study.profiles))
    else:
        raise ValueError("Unknown analysis")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = arguments()
    try:
        execute(parser.parse_args())
    except (ValueError, OSError, EOFError, ArithmeticError, TarError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
