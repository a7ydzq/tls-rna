from dataclasses import asdict, dataclass
from pathlib import Path

from .contrasts import Profile, compare, pooled
from .counts import score_panels
from .inspection import FieldReview, review
from .intake import read_inputs
from .matching import match
from .protocol import Protocol
from .reference import align_prostate, count_nuclei
from .renal import Cohort, retention, secondary
from .section_totals import (
    composition,
    estimates,
    influence,
    outcome_grid,
    paired_hits,
    permutation_rows,
    random_diagnostics,
    summarize,
)
from .sources import NUCLEI, Catalog
from .statistics import resolution
from .storage import digest, write_json, write_table


@dataclass(frozen=True)
class Study:
    protocol: Protocol
    cohort: Cohort
    profiles: list[Profile]
    reviews: list[FieldReview]
    overlap: list[dict[str, object]]
    donor_rows: list[dict[str, object]]
    alignments: list[dict[str, object]]
    audit: dict[str, object]
    inputs: dict[str, object]
    matrices: list[dict[str, object]]

    def __post_init__(self) -> None:
        expected = [s.sample.number for s in self.cohort.paired]
        if expected != [profile.number for profile in self.profiles]:
            raise ValueError("Contrast cohort does not match selected sections")
        if expected != [field.number for field in self.reviews]:
            raise ValueError("Inspection cohort does not match selected sections")
        if len(set(expected)) != len(expected):
            raise ValueError("Duplicate paired section")


def run(registry: Catalog, directory: Path, protocol: Protocol) -> Study:
    inputs = read_inputs(registry, directory, protocol)
    cohort = inputs.maturity
    binary, overlap = secondary(inputs.binary, cohort, protocol.defaults.interval_level)
    reference = registry.cohort(NUCLEI)[0].file(directory, "nuclei")
    donors, donor_rows = count_nuclei(reference, protocol.defaults, registry.specimens)
    prostate, alignments = align_prostate(registry, directory)
    audit = {
        "maturity": retention(cohort),
        "binary": binary,
        "nuclei": donors,
        "spatial": prostate,
    }
    profiles = []
    reviews = []
    for section in cohort.paired:
        scores = score_panels(section, inputs.paired_counts[section.sample.number], protocol)
        pairing = match(scores, protocol.caliper)
        profiles.append(compare(scores, pairing, protocol.defaults.variance))
        reviews.append(review(scores, protocol))
    return Study(
        protocol,
        cohort,
        profiles,
        reviews,
        overlap,
        donor_rows,
        alignments,
        audit,
        inputs.files,
        inputs.matrices,
    )


def write_audits(study: Study, out: Path) -> None:
    write_json(out / "settings.json", asdict(study.protocol))
    write_json(out / "cohorts.json", study.audit)
    write_json(out / "file_audit.json", study.inputs)
    write_table(out / "renal_matrices.tsv", study.matrices)
    selection = (s.inventory() for s in study.cohort.all_sections)
    write_table(out / "maturity_census.tsv", selection)
    write_table(out / "overlap.tsv", study.overlap)
    write_table(out / "donor_counts.tsv", study.donor_rows)
    write_table(out / "coordinate_pairs.tsv", study.alignments)
    design = resolution(study.protocol.alpha, study.protocol.power)
    write_table(out / "independent_units.tsv", design)


def write_contrasts(study: Study, out: Path) -> None:
    profiles = study.profiles
    write_table(out / "table2.tsv", pooled(profiles))
    write_table(out / "table3.tsv", (p.balance() for p in profiles))
    write_table(out / "support.tsv", (p.support() for p in profiles))
    write_table(out / "depth.tsv", (row for p in profiles for row in p.depth_summary()))
    write_table(out / "panels.tsv", (row for p in profiles for row in p.scores.panel_report()))
    write_table(
        out / "contrasts.tsv", (row.row() for p in profiles for row in p.contrasts.values())
    )
    pairs = [row for p in profiles for row in p.matching.distances(p.scores)]
    if pairs:
        write_table(out / "matching.tsv", pairs)


def write_review(study: Study, out: Path, details: bool) -> None:
    fields = study.reviews
    main = study.protocol.primary
    groups = outcome_grid(fields, study.protocol)
    write_table(out / "table4.tsv", summarize(groups, study.protocol))
    write_table(out / "table5.tsv", paired_hits(fields, main))
    write_table(out / "omissions.tsv", influence(fields, main))
    write_table(out / "composition.tsv", composition(fields, main))
    write_table(out / "weighting.tsv", estimates(groups))
    write_table(out / "random_diagnostics.tsv", random_diagnostics(fields))
    write_table(out / "by_section.tsv", (o.row() for field in fields for o in field.outcomes))
    write_table(
        out / "regions.tsv", (row for f in fields for row in f.targets.report(f.scores.section))
    )
    write_table(out / "reached.tsv", (r for f in fields for r in f.reached_components(main)))
    if details:
        write_table(out / "permutations.tsv", permutation_rows(fields))
        write_table(out / "visits.tsv", (r for f in fields for r in f.spot_rows(main)))
        write_table(
            out / "decisions.tsv",
            (
                row
                for f in fields
                for method in ("lineage", "trio")
                for row in f.trace_rows(method, main)
            ),
        )


def write_study(study: Study, output: Path, details: bool, figures: bool) -> None:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Choose an empty results directory")
    output.mkdir(parents=True, exist_ok=True)
    write_audits(study, output)
    write_contrasts(study, output)
    write_review(study, output, details)
    if figures:
        from .figures import draw

        draw(study, output)
    files = {
        p.name: {"bytes": p.stat().st_size, "sha256": digest(p)}
        for p in sorted(output.iterdir())
        if p.is_file()
    }
    write_json(output / "results.json", files)
