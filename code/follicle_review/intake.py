from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .counts import Counts, read_counts
from .protocol import Protocol
from .renal import Cohort, screen
from .sources import BINARY, MATURITY, Catalog, inspect_assets, paper_subset
from .visium import Section, alignment, read_section


@dataclass(frozen=True)
class RenalInputs:
    maturity: Cohort
    binary: tuple[Section, ...]
    paired_counts: dict[int, Counts]
    matrices: list[dict[str, object]]
    files: dict[str, object]


def inspect_matrix(section: Section, counts: Counts) -> dict[str, object]:
    positions = alignment(section.spots, counts.barcodes)
    if not positions.concordant:
        raise ValueError(
            f"Filtered matrix and coordinates disagree in {section.sample.accession}: {positions}"
        )
    by_barcode = {
        s.barcode: label for s, label in zip(section.spots, section.labels, strict=True)
    }
    zero_ids = np.flatnonzero(counts.depth == 0)
    empty_labels = [by_barcode[counts.barcodes[i]] for i in zero_ids]
    total = int(counts.depth.sum(dtype=np.int64))
    if total <= 0:
        raise ValueError(f"No RNA counts in {section.sample.accession}")
    return {
        "series": section.sample.series,
        "sample": section.sample.accession,
        "section": section.sample.stem,
        "matrix_bytes": section.matrix_bytes,
        "matrix_sha256": section.sample.assets["matrix"].sha256,
        "rna_features": counts.feature_count,
        "matrix_columns": positions.listed,
        "tissue_coordinates": positions.tissue,
        "shared_barcodes": positions.shared,
        "off_tissue_annotations": section.outside,
        "annotation_rows_in_matrix": sum(label is not None for label in section.labels),
        "blank_labels_in_matrix": section.labels.count(""),
        "missing_labels_in_matrix": section.labels.count(None),
        "umi_total": total,
        "median_depth": float(np.median(counts.depth)),
        "zero_depth": int(zero_ids.size),
        "zero_depth_blank": empty_labels.count(""),
        "zero_depth_no_row": empty_labels.count(None),
        "zero_depth_labeled": sum(bool(label) for label in empty_labels),
        "maturity_contrast": section.sample.series == MATURITY and section.paired,
    }


def read_inputs(registry: Catalog, directory: Path, protocol: Protocol) -> RenalInputs:
    files = inspect_assets(registry, directory)
    cohort = screen(registry, directory)
    binary = tuple(read_section(s, directory) for s in registry.cohort(BINARY))
    selected = {s.sample.accession for s in cohort.paired}
    files["paired_and_spatial"] = paper_subset(registry, selected)
    retained = {}
    rows = []
    for section in (*cohort.all_sections, *binary):
        path = section.sample.file(directory, "matrix")
        counts = read_counts(path, protocol)
        rows.append(inspect_matrix(section, counts))
        if section.sample.accession in selected:
            retained[section.sample.number] = counts
    files["renal_matrices"] = rows
    return RenalInputs(cohort, binary, retained, rows, files)
