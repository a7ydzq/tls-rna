from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from numpy.typing import NDArray

from .protocol import Protocol
from .visium import Section, attach

Vector = NDArray[np.float64]
Index = NDArray[np.int64]


@dataclass(frozen=True)
class Counts:
    barcodes: tuple[str, ...]
    symbols: tuple[str, ...]
    depth: Index
    selected: Index
    feature_count: int

    def __post_init__(self) -> None:
        n = len(self.barcodes)
        if self.depth.shape != (n,) or self.selected.shape != (len(self.symbols), n):
            raise ValueError("Inconsistent count dimensions")
        if len(set(self.barcodes)) != n or not n or not all(self.barcodes):
            raise ValueError("Invalid matrix barcodes")
        if len(set(self.symbols)) != len(self.symbols) or self.feature_count < len(
            self.symbols
        ):
            raise ValueError("Invalid gene list")
        if np.any(self.depth < 0) or np.any(self.selected < 0):
            raise ValueError("Negative library or entry")
        if np.any(self.selected.sum(axis=0) > self.depth):
            raise ValueError("Panel counts exceed library size")


@dataclass(frozen=True)
class Scores:
    section: Section
    counts: Counts
    values: dict[str, Vector]
    present: dict[str, tuple[str, ...]]
    absent: dict[str, tuple[str, ...]]

    @property
    def log_depth(self) -> Vector:
        return np.log10(1.0 + self.counts.depth.astype(np.float64))

    def panel_report(self) -> list[dict[str, object]]:
        return [
            {
                "section": self.section.sample.number,
                "panel": key,
                "denominator": len(self.present[key]),
                "present": ",".join(self.present[key]),
                "absent": ",".join(self.absent[key]),
                "features": self.counts.feature_count,
                "mean": float(values.mean()),
                "sd": float(values.std(ddof=1)),
                "positive_spots": int(np.count_nonzero(values)),
            }
            for key, values in self.values.items()
        ]


def row_lookup(
    names: tuple[str, ...], feature_types: tuple[str, ...], genes: tuple[str, ...]
) -> tuple[tuple[str, ...], Index, NDArray[np.bool_]]:
    if len(names) != len(feature_types):
        raise ValueError("Feature names and types disagree")
    wanted = set(genes)
    lookup = np.full(len(names), -1, dtype=np.int64)
    is_rna = np.asarray(feature_types) == "Gene Expression"
    found: list[str] = []
    for index, name in enumerate(names):
        if is_rna[index] and name in wanted:
            if name in found:
                raise ValueError(f"Ambiguous RNA symbol {name}")
            lookup[index] = len(found)
            found.append(name)
    if not found:
        raise ValueError("No RNA marker present")
    return tuple(found), lookup, is_rna


def read_sparse_block(
    group: h5py.Group,
    pointers: Index,
    lo: int,
    hi: int,
    lookup: Index,
    rna: NDArray[np.bool_],
    depth: Index,
    selected: Index,
) -> None:
    start, stop = int(pointers[lo]), int(pointers[hi])
    idx = np.asarray(group["indices"][start:stop], dtype=np.int64)
    data = np.asarray(group["data"][start:stop], dtype=np.int64)
    if np.any(idx < 0) or np.any(idx >= lookup.size) or np.any(data < 0):
        raise ValueError("Invalid sparse entry")
    boundaries = pointers[lo : hi + 1] - start
    cumulative = np.empty(data.size + 1, dtype=np.int64)
    cumulative[0] = 0
    np.cumsum(data if rna.all() else data * rna[idx], out=cumulative[1:])
    depth[lo:hi] = np.diff(cumulative[boundaries])
    chosen = lookup[idx]
    hits = np.flatnonzero(chosen >= 0)
    columns = np.searchsorted(boundaries[1:], hits, side="right") + lo
    np.add.at(selected, (chosen[hits], columns), data[hits])


def read_counts(path: Path, protocol: Protocol) -> Counts:
    with h5py.File(path, "r") as handle:
        group = handle["matrix"]
        features = group["features"]
        n_genes, n_spots = map(int, group["shape"][...])
        barcodes = tuple(group["barcodes"].asstr()[...].tolist())
        names = tuple(features["name"].asstr()[...].tolist())
        types = tuple(features["feature_type"].asstr()[...].tolist())
        if (len(names), len(barcodes)) != (n_genes, n_spots):
            raise ValueError("Inconsistent matrix shape")
        if any(group[key].dtype.kind not in "iu" for key in ("data", "indices", "indptr")):
            raise ValueError("Expected integer sparse counts and indices")
        symbols, lookup, rna = row_lookup(names, types, protocol.genes)
        pointers = np.asarray(group["indptr"][...], dtype=np.int64)
        if (
            pointers.shape != (n_spots + 1,)
            or pointers[0] != 0
            or np.any(np.diff(pointers) < 0)
        ):
            raise ValueError("Invalid column pointer")
        for key in ("indices", "data"):
            if group[key].shape != (int(pointers[-1]),):
                raise ValueError("Incorrect sparse array length")
        selected = np.zeros((len(symbols), n_spots), dtype=np.int64)
        depth = np.zeros(n_spots, dtype=np.int64)
        width = protocol.defaults.block_columns
        for lo in range(0, n_spots, width):
            hi = min(n_spots, lo + width)
            read_sparse_block(group, pointers, lo, hi, lookup, rna, depth, selected)
    return Counts(barcodes, symbols, depth, selected, int(rna.sum()))


def score_panels(section: Section, counts: Counts, protocol: Protocol) -> Scores:
    ordered = attach(section, counts.barcodes)
    index = {symbol: i for i, symbol in enumerate(counts.symbols)}
    library = counts.depth.astype(np.float64)
    fractions = np.zeros(counts.selected.shape, dtype=np.float64)
    np.divide(counts.selected, library, out=fractions, where=library > 0)
    transformed = np.log1p(fractions * protocol.factor)
    values: dict[str, Vector] = {}
    present: dict[str, tuple[str, ...]] = {}
    absent: dict[str, tuple[str, ...]] = {}
    for key, genes in protocol.panels.items():
        present[key] = tuple(g for g in genes if g in index)
        absent[key] = tuple(g for g in genes if g not in index)
        if not present[key]:
            raise ValueError(f"No available genes for {key}")
        members = [index[g] for g in present[key]]
        values[key] = np.asarray(transformed[members].mean(axis=0), dtype=np.float64)
    return Scores(ordered, counts, values, present, absent)


def load_scores(section: Section, directory: Path, protocol: Protocol) -> Scores:
    if not section.paired:
        raise ValueError("Both maturity labels are required for a contrast")
    counts = read_counts(section.sample.file(directory, "matrix"), protocol)
    return score_panels(section, counts, protocol)
