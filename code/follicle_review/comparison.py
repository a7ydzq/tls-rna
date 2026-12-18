import csv
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path

from .storage import digest, read_json, write_table


@dataclass(frozen=True)
class Cell:
    table: str
    row: str
    field: str
    printed: str
    observed: str
    tolerance: str
    status: str


def compare_cell(
    table: str,
    key: str,
    field: str,
    printed: float | None,
    observed: str,
    places: int | None,
) -> Cell:
    expected = "NE" if printed is None else str(printed)
    if places is not None and (not isinstance(places, int) or places < 0):
        raise ValueError("Negative or fractional display precision")
    tolerance = Decimal(0) if places is None else Decimal("0.5").scaleb(-places)
    if printed is None or observed == "NE":
        agrees = observed == expected
    else:
        actual = Decimal(observed)
        target = Decimal(expected)
        agrees = actual.is_finite() and abs(actual - target) <= tolerance
    return Cell(
        table, key, field, expected, observed, str(tolerance), "PASS" if agrees else "FAIL"
    )


def read_grid(path: Path, key: str, pivot: bool) -> dict[str, dict[str, str]]:
    grid: dict[str, dict[str, str]] = {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if not reader.fieldnames or key not in reader.fieldnames:
            raise ValueError("Missing table key")
        if len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("Duplicate table header")
        for row in reader:
            if None in row or any(v is None for v in row.values()):
                raise ValueError("Irregular table width")
            index = row[key]
            if pivot:
                col = row["section"]
                current = grid.setdefault(index, {})
                if col in current:
                    raise ValueError("Repeated AUROC on one panel and section")
                current[col] = row["auroc"]
            else:
                if index in grid:
                    raise ValueError(f"Duplicate row in {path.name}")
                grid[index] = row
    return grid


def cells(root: Path, results: Path) -> Iterator[Cell]:
    specs = read_json(root / "printed_values.json")
    if not specs:
        raise ValueError("No comparison values")
    for table, spec in specs.items():
        if not table.isidentifier():
            raise ValueError("Invalid reference table")
        row_key = spec["key"]
        fields = spec["fields"].split()
        pivot = table == "contrasts"
        data = read_grid(results / (table + ".tsv"), row_key, pivot)
        if not spec["data"] or not fields or len(set(fields)) != len(fields):
            raise ValueError("No unique reference fields")
        for name, printed in spec["data"].items():
            if name not in data:
                raise ValueError(f"Missing {table} row {name}")
            for field, value in zip(fields, printed, strict=True):
                if field not in data[name]:
                    raise ValueError(f"Missing {table} field {field}")
                yield compare_cell(
                    table, name, field, value, data[name][field], spec["decimals"]
                )


def validate_results(results: Path) -> int:
    records = read_json(results / "results.json")
    if not records:
        raise ValueError("Empty results index")
    for name, entry in records.items():
        if name != Path(name).name or name in (".", ".."):
            raise ValueError("Unexpected result location")
        path = results / name
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError(name)
        if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
            raise ValueError(f"Result has changed: {name}")
    return len(records)


def comparison(root: Path, results: Path, out: Path) -> dict[str, object]:
    checked = validate_results(results)
    observations = list(cells(root, results))
    if out.resolve().parent == results.resolve():
        raise ValueError("Keep comparisons separate from study results")
    write_table(out, (asdict(cell) for cell in observations))
    tallies: dict[str, Counter[str]] = {}
    for cell in observations:
        tallies.setdefault(cell.table, Counter())[cell.status] += 1
    failures = sum(r.status != "PASS" for r in observations)
    return {
        "status": "FAIL" if failures else "PASS",
        "files": checked,
        "cells": len(observations),
        "differences": failures,
        "groups": {table: dict(counts) for table, counts in tallies.items()},
    }
