import csv
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .protocol import Defaults
from .sources import SPATIAL, Catalog, SpecimenRoster
from .statistics import ratio
from .storage import open_text
from .visium import alignment, read_barcodes, read_positions


@dataclass
class Donor:
    samples: set[str] = field(default_factory=set)
    nuclei: int = 0
    broad: int = 0
    specific: int = 0
    both: int = 0

    def observe(self, sample: str, broad: bool, specific: bool) -> None:
        self.samples.add(sample)
        self.nuclei += 1
        self.broad += int(broad)
        self.specific += int(specific)
        self.both += int(broad and specific)

    def record(self, index: int, total: int) -> dict[str, object]:
        return {
            "donor_order": index,
            "primary_samples": len(self.samples),
            "nuclei": self.nuclei,
            "broad": self.broad,
            "specific": self.specific,
            "both": self.both,
            "within_donor": ratio(self.broad, self.nuclei),
            "share": ratio(self.broad, total),
            "agreement_given_broad": ratio(self.both, self.broad),
        }


def concentration(counts: list[int]) -> float | None:
    if any(c < 0 for c in counts):
        raise ValueError("Negative donor count")
    return ratio(sum(counts) ** 2, sum(c * c for c in counts))


def count_nuclei(
    path: Path, defaults: Defaults, specimens: SpecimenRoster
) -> tuple[dict[str, object], list[dict[str, object]]]:
    donors: dict[int, Donor] = defaultdict(Donor)
    lymph: set[str] = set()
    seen: set[str] = set()
    represented: Counter[str] = Counter()
    with open_text(path) as handle:
        reader = csv.reader(handle)
        fields = next(reader, [])
        required = ("Patient", "TuorLN", "RNA:name", defaults.broad, defaults.specific)
        if any(fields.count(key) != 1 for key in required):
            raise ValueError("Missing or repeated donor annotation column")
        a, b, c, d, e = [fields.index(key) for key in required]
        for row in reader:
            if len(row) != len(fields) or not row[0] or row[0] in seen:
                raise ValueError("Malformed or repeated nucleus")
            seen.add(row[0])
            donor, site, sample = row[a], row[b], row[c].removesuffix("SubSample")
            if not re.fullmatch(r"Pat\d+", donor) or site not in ("Tu", "LN"):
                raise ValueError("Unrecognized sample stratum")
            if not re.fullmatch(donor + "_" + site + r"\d+", sample):
                raise ValueError("Sample conflicts with donor or tissue")
            if not row[0].startswith(sample + "_"):
                raise ValueError("Nucleus identifier disagrees with specimen")
            represented[sample] += 1
            if site == "LN":
                lymph.add(sample)
                continue
            donors[int(donor[3:])].observe(sample, row[d] == "BCell", row[e] == "BCells")
    specimens.verify(represented.keys())
    if not donors:
        raise ValueError("No primary tumor nuclei")
    counts = [donors[i].broad for i in sorted(donors)]
    total = sum(counts)
    top = sum(sorted(counts, reverse=True)[:2])
    agreement = sum(group.both for group in donors.values())
    summary: dict[str, object] = {
        "primary_samples": sum(len(group.samples) for group in donors.values()),
        "excluded_samples": len(lymph),
        "excluded_nuclei": sum(represented[sample] for sample in lymph),
        "annotation_rows": represented.total(),
        "registered_specimens": specimens.count,
        "donors": len(donors),
        "nuclei": sum(group.nuclei for group in donors.values()),
        "broad": total,
        "both": agreement,
        "concordance": ratio(agreement, total),
        "largest_two": top,
        "largest_two_fraction": ratio(top, total),
        "effective_donors": concentration(counts),
    }
    return summary, [donors[i].record(i, total) for i in sorted(donors)]


def align_prostate(
    registry: Catalog, directory: Path
) -> tuple[dict[str, int], list[dict[str, object]]]:
    rows: list[dict[str, object]] = []
    totals: Counter[str] = Counter()
    for sample in registry.cohort(SPATIAL):
        tissue = read_positions(sample.file(directory, "positions"))
        keys = read_barcodes(sample.file(directory, "barcodes"))
        report = alignment(tissue, keys)
        values = asdict(report)
        totals.update(values)
        rows.append(
            {
                "sample": sample.accession,
                "section": sample.number,
                **values,
                "concordant": report.concordant,
            }
        )
    totals["sections"] = len(rows)
    totals["concordant_sections"] = sum(bool(row["concordant"]) for row in rows)
    return dict(totals), rows
