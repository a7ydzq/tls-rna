import csv
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

from .protocol import IMM, NEG, POS, SFL
from .sources import Sample
from .storage import digest, open_text


@dataclass(frozen=True, slots=True)
class Location:
    barcode: str
    row: int
    column: int
    pixel_y: int
    pixel_x: int

    @property
    def grid(self) -> tuple[int, int]:
        return self.row, self.column


@dataclass(frozen=True)
class Alignment:
    listed: int
    tissue: int
    shared: int
    extra: int
    missing: int
    repeated: int

    @property
    def concordant(self) -> bool:
        return not (self.extra or self.missing or self.repeated)


@dataclass(frozen=True)
class Section:
    sample: Sample
    spots: tuple[Location, ...]
    labels: tuple[str | None, ...]
    positions_sha256: str
    excluded_labels: tuple[str, ...]
    matrix_bytes: int

    def __post_init__(self) -> None:
        if not self.spots or len(self.spots) != len(self.labels):
            raise ValueError("Labels do not align to tissue")
        if len({s.grid for s in self.spots}) != len(self.spots):
            raise ValueError("Repeated in-tissue position")
        if len({s.barcode for s in self.spots}) != len(self.spots):
            raise ValueError("Repeated in-tissue barcode")

    @property
    def outside(self) -> int:
        return len(self.excluded_labels)

    @property
    def size(self) -> int:
        return len(self.spots)

    @property
    def paired(self) -> bool:
        return SFL in self.labels and IMM in self.labels

    @property
    def binary(self) -> bool:
        return POS in self.labels and NEG in self.labels

    @property
    def key(self) -> tuple[str, int]:
        return self.positions_sha256, self.matrix_bytes

    def indices(self, label: str) -> tuple[int, ...]:
        return tuple(i for i, value in enumerate(self.labels) if value == label)

    def inventory(self) -> dict[str, int | str | bool]:
        counts = Counter(self.labels)
        return {
            "sample": self.sample.accession,
            "section": self.sample.stem,
            "spots": self.size,
            "has_file": "annotation" in self.sample.assets,
            "rows": self.size - counts[None],
            "nonempty": self.size - counts[None] - counts[""],
            "no_row": counts[None],
            "blank": counts[""],
            "off_tissue_rows": self.outside,
            "sfl": counts[SFL],
            "immature": counts[IMM],
            "non_tls": counts[NEG],
            "binary_tls": counts[POS],
            "pfl": counts["TLS_PFL"],
            "t_aggregate": counts["T_agg"],
            "fold": counts["Folded area"],
            "ambiguous": sum(
                n
                for key, n in counts.items()
                if key not in {SFL, IMM, NEG, POS, "TLS_PFL", "T_agg", "Folded area", "", None}
            ),
        }


def position_index(path: Path) -> tuple[tuple[Location, ...], set[str]]:
    occupied: set[tuple[int, int]] = set()
    barcodes: set[str] = set()
    tissue: list[Location] = []
    with open_text(path) as stream:
        for index, fields in enumerate(csv.reader(stream)):
            if index == 0 and fields[:2] == ["barcode", "in_tissue"]:
                continue
            if len(fields) != 6:
                raise ValueError("Expected six coordinate columns")
            barcode = fields[0].strip()
            if not barcode or barcode in barcodes:
                raise ValueError("Missing or repeated barcode in positions")
            barcodes.add(barcode)
            flag, row, col, y, x = map(int, fields[1:])
            if flag not in (0, 1) or min(row, col) < 0 or (row + col) % 2:
                raise ValueError("Invalid Visium indicator or array coordinate")
            if (row, col) in occupied:
                raise ValueError("Repeated grid address")
            occupied.add((row, col))
            if flag:
                tissue.append(Location(barcode, row, col, y, x))
    if not tissue:
        raise ValueError("No tissue coordinates")
    return tuple(tissue), barcodes


def read_positions(path: Path) -> tuple[Location, ...]:
    spots, _ = position_index(path)
    return spots


def read_labels(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    with open_text(path) as stream:
        rows = csv.reader(stream)
        header = next(rows, [])
        if len(header) != 2 or header[0] != "Barcode":
            raise ValueError("Expected barcode and TLS label")
        if header[1] not in ("TLS", "TLS_annotation", "TLS_2_cat"):
            raise ValueError("Unrecognized annotation scheme")
        for fields in rows:
            if len(fields) != 2:
                raise ValueError("Malformed annotation row")
            key, value = (s.strip() for s in fields)
            if not key or key in result:
                raise ValueError("Empty or repeated annotation barcode")
            result[key] = value
    return result


def read_barcodes(path: Path) -> tuple[str, ...]:
    with open_text(path) as stream:
        result = tuple(line.rstrip("\r\n") for line in stream)
    if not result or any(not key or "\t" in key for key in result):
        raise ValueError("Expected one barcode per line")
    return result


def alignment(spots: tuple[Location, ...], keys: tuple[str, ...]) -> Alignment:
    tissue = {s.barcode for s in spots}
    listed = set(keys)
    if len(tissue) != len(spots):
        raise ValueError("Positions are not unique")
    return Alignment(
        len(keys),
        len(tissue),
        len(tissue & listed),
        len(listed - tissue),
        len(tissue - listed),
        len(keys) - len(listed),
    )


def read_section(sample: Sample, directory: Path) -> Section:
    position_file = sample.file(directory, "positions")
    spots, known = position_index(position_file)
    annotations = (
        read_labels(sample.file(directory, "annotation"))
        if "annotation" in sample.assets
        else {}
    )
    labels = tuple(annotations.get(spot.barcode) for spot in spots)
    if not annotations.keys() <= known:
        raise ValueError(f"Annotation barcode outside the array for {sample.accession}")
    tissue = {s.barcode for s in spots}
    excluded = tuple(value for key, value in annotations.items() if key not in tissue)
    matrix_size = sample.file(directory, "matrix").stat().st_size
    return Section(sample, spots, labels, digest(position_file, True), excluded, matrix_size)


def attach(section: Section, keys: tuple[str, ...]) -> Section:
    report = alignment(section.spots, keys)
    if not report.concordant:
        raise ValueError(f"Barcode mismatch in {section.sample.accession}: {report}")
    order = {spot.barcode: i for i, spot in enumerate(section.spots)}
    positions = tuple(order[key] for key in keys)
    return replace(
        section,
        spots=tuple(section.spots[i] for i in positions),
        labels=tuple(section.labels[i] for i in positions),
    )
