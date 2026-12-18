from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .protocol import IMM, NEG, POS, SFL
from .sources import MATURITY, Catalog
from .statistics import exact_interval, ratio
from .visium import Section, read_section


@dataclass(frozen=True)
class Cohort:
    all_sections: tuple[Section, ...]

    def __post_init__(self) -> None:
        if not self.paired:
            raise ValueError("No complete maturity contrast")
        if len({s.sample.accession for s in self.all_sections}) != len(self.all_sections):
            raise ValueError("Repeated section accession")

    @property
    def paired(self) -> tuple[Section, ...]:
        return tuple(s for s in self.all_sections if s.paired)

    @property
    def immature_only(self) -> tuple[Section, ...]:
        return tuple(s for s in self.all_sections if IMM in s.labels and SFL not in s.labels)


def screen(registry: Catalog, directory: Path) -> Cohort:
    return Cohort(tuple(read_section(s, directory) for s in registry.cohort(MATURITY)))


def census(sections: tuple[Section, ...]) -> dict[str, int]:
    labels = Counter(label for s in sections for label in s.labels)
    size = sum(s.size for s in sections)
    counts = {
        "sections": len(sections),
        "annotations": sum("annotation" in s.sample.assets for s in sections),
        "tissue": size,
        "rows": size - labels[None],
        "no_row": labels[None],
        "blank": labels[""],
        "nonempty": size - labels[None] - labels[""],
        "sfl": labels[SFL],
        "immature": labels[IMM],
        "tls": labels[POS],
        "non_tls": labels[NEG],
        "pfl": labels["TLS_PFL"],
        "aggregate": labels["T_agg"],
        "off_tissue_rows": sum(s.outside for s in sections),
    }
    return counts


def retention(cohort: Cohort) -> dict[str, object]:
    all_counts = census(cohort.all_sections)
    paired_counts = census(cohort.paired)
    single_counts = census(cohort.immature_only)
    return {
        "all": all_counts,
        "paired": paired_counts,
        "immature_only": single_counts,
        "sfl_fraction": ratio(paired_counts["sfl"], all_counts["sfl"]),
        "immature_fraction": ratio(paired_counts["immature"], all_counts["immature"]),
        "selected": [s.sample.number for s in cohort.paired],
    }


@dataclass(frozen=True)
class Overlap:
    sample: str
    coordinate_matches: tuple[int, ...]
    size_matches: tuple[int, ...]
    digest_matches: tuple[int, ...]

    @property
    def counterparts(self) -> tuple[int, ...]:
        return tuple(i for i in self.coordinate_matches if i in self.size_matches)

    def row(self, section: Section) -> dict[str, object]:
        if section.sample.accession != self.sample:
            raise ValueError("Mismatched overlap row")
        return {
            **section.inventory(),
            "positions_sha256": section.positions_sha256,
            "matrix_bytes": section.matrix_bytes,
            "by_position": ",".join(map(str, self.coordinate_matches)),
            "by_size": ",".join(map(str, self.size_matches)),
            "joint": ",".join(map(str, self.counterparts)),
            "by_matrix_sha256": ",".join(map(str, self.digest_matches)),
            "selected": not self.counterparts and section.binary,
        }


def overlap(primary: tuple[Section, ...], others: tuple[Section, ...]) -> list[Overlap]:
    by_hash: dict[str, list[int]] = defaultdict(list)
    by_size: dict[int, list[int]] = defaultdict(list)
    by_digest: dict[str, list[int]] = defaultdict(list)
    for section in primary:
        fingerprint, size = section.key
        by_hash[fingerprint].append(section.sample.number)
        by_size[size].append(section.sample.number)
        by_digest[section.sample.assets["matrix"].sha256].append(section.sample.number)
    return [
        Overlap(
            item.sample.accession,
            tuple(by_hash[item.positions_sha256]),
            tuple(by_size[item.matrix_bytes]),
            tuple(by_digest[item.sample.assets["matrix"].sha256]),
        )
        for item in others
    ]


def secondary(
    other: tuple[Section, ...], cohort: Cohort, level: float
) -> tuple[dict[str, object], list[dict[str, object]]]:
    matches = overlap(cohort.all_sections, other)
    pairs = list(zip(other, matches, strict=True))
    unique = tuple(s for s, audit in pairs if not audit.counterparts)
    both = tuple(s for s in unique if s.binary)
    counts = census(both)
    file_counts: Counter[str] = Counter()
    rows = []
    for section, entry in pairs:
        outside = Counter(section.excluded_labels)
        raw = Counter(v for v in section.labels if v is not None)
        raw.update(outside)
        if not entry.counterparts and section.binary:
            file_counts.update(raw)
        rows.append(
            {
                **entry.row(section),
                "annotation_tls": raw[POS],
                "annotation_negative": raw[NEG],
                "outside_tls": outside[POS],
                "outside_negative": outside[NEG],
            }
        )
    file_total = file_counts[POS] + file_counts[NEG]
    aligned_total = counts["tls"] + counts["non_tls"]
    if not aligned_total or not file_total:
        raise ValueError("No binary labels in the screened secondary series")
    summary = {
        "all": census(other),
        "removed": len(other) - len(unique),
        "removed_with_identical_matrix": sum(
            bool(set(item.counterparts) & set(item.digest_matches)) for item in matches
        ),
        "digest_only_matches": sum(
            bool(set(item.digest_matches) - set(item.counterparts)) for item in matches
        ),
        "retained": census(unique),
        "both": counts,
        "annotation_files": {
            "tls": file_counts[POS],
            "non_tls": file_counts[NEG],
            "denominator": file_total,
            "prevalence": file_counts[POS] / file_total,
            "blank": file_counts[""],
            "tissue_minus_rows": counts["tissue"] - file_counts.total(),
            "spot_interval": exact_interval(file_counts[POS], file_total, level),
        },
        "excluded_annotation_rows": {
            "tls": file_counts[POS] - counts["tls"],
            "non_tls": file_counts[NEG] - counts["non_tls"],
            "blank": file_counts[""] - counts["blank"],
            "all": counts["off_tissue_rows"],
        },
        "aligned": {
            "tls": counts["tls"],
            "non_tls": counts["non_tls"],
            "no_row": counts["no_row"],
            "blank": counts["blank"],
            "denominator": aligned_total,
            "prevalence": counts["tls"] / aligned_total,
            "excluded": counts["tissue"] - aligned_total,
            "spot_interval": exact_interval(counts["tls"], aligned_total, level),
        },
        "interval_level": level,
        "paired_counterparts": sorted(
            set(i for entry in matches for i in entry.counterparts)
            & {s.sample.number for s in cohort.paired}
        ),
    }
    return summary, rows
