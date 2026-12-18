import csv
import math
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

from .comparison import validate_results
from .storage import read_json

Row = dict[str, str]


def records(directory: Path, name: str) -> Iterator[Row]:
    path = directory / (name + ".tsv")
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        for i, row in enumerate(reader, 2):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"Invalid record in {name} on line {i}")
            yield row


def boolean(value: str) -> bool:
    if value not in ("True", "False"):
        raise ValueError("Invalid boolean measurement")
    return value == "True"


def equal(actual: str, expected: float | int | None, field: str) -> None:
    if expected is None:
        if actual != "NE":
            raise ValueError(f"Undefined measurement expected in {field}")
    elif actual == "NE" or not math.isclose(
        float(actual), expected, rel_tol=1e-12, abs_tol=1e-13
    ):
        raise ValueError(f"Inconsistent {field}")


@dataclass(frozen=True)
class SpotRecord:
    index: int
    row: int
    column: int
    depth: int
    label: str
    component: int | None
    methods: frozenset[str]
    lineage: float
    organizer: float

    @classmethod
    def parse(cls, row: Row) -> "SpotRecord":
        methods = frozenset(
            key.removesuffix("_visited")
            for key, value in row.items()
            if key.endswith("_visited") and boolean(value)
        )
        component = None if row["region"] == "NE" else int(row["region"])
        return cls(
            int(row["matrix_index"]),
            int(row["row"]),
            int(row["column"]),
            int(row["depth"]),
            row["label"],
            component,
            methods,
            float(row["lineage"]),
            float(row["organizer"]),
        )


def site_records(directory: Path) -> dict[int, list[SpotRecord]]:
    sections: dict[int, list[SpotRecord]] = defaultdict(list)
    addresses: dict[int, set[tuple[int, int]]] = defaultdict(set)
    for row in records(directory, "visits"):
        key = int(row["section"])
        spot = SpotRecord.parse(row)
        if len(sections[key]) != spot.index or spot.depth < 0:
            raise ValueError("Invalid visit order or depth")
        address = (spot.row, spot.column)
        if address in addresses[key]:
            raise ValueError("Duplicate location in visit file")
        addresses[key].add(address)
        sections[key].append(spot)
    if not sections:
        raise ValueError("Empty visit log")
    return dict(sections)


def reconcile_regions(
    directory: Path, sections: dict[int, list[SpotRecord]], methods: set[str], minimum: int
) -> dict[tuple[int, str], Counter[str]]:
    grouped: dict[tuple[int, int], list[SpotRecord]] = defaultdict(list)
    for key, spots in sections.items():
        for spot in spots:
            if not spot.methods <= methods:
                raise ValueError("Unexpected visit method")
            if spot.component is not None:
                grouped[key, spot.component].append(spot)
    totals: dict[tuple[int, str], Counter[str]] = defaultdict(Counter)
    for row in records(directory, "reached"):
        section = int(row["section"])
        component = int(row["component"])
        block = grouped.pop((section, component), [])
        if len(block) != int(row["size"]) or len(block) < minimum:
            raise ValueError("Component membership mismatch")
        if {v.label for v in block} != {row["label"]}:
            raise ValueError("Nonuniform region labels")
        if row["label"] not in ("TLS_SFL", "TLS_immature"):
            raise ValueError("Ineligible maturity class")
        label = "sfl" if row["label"] == "TLS_SFL" else "immature"
        for method in methods:
            hits = sum(method in s.methods for s in block)
            reached = hits / len(block) >= 0.5
            if hits != int(row[method + "_count"]) or reached != boolean(row[method + "_hit"]):
                raise ValueError("Regional coverage mismatch")
            counts = totals[section, method]
            counts["target_spots"] += hits
            counts["eligible_spots"] += len(block)
            counts["region_hits"] += int(reached)
            counts["regions"] += 1
            counts[label + "_regions"] += 1
            counts[label + "_hits"] += int(reached)
    if grouped:
        raise ValueError("Unreported components")
    return dict(totals)


def reconcile_decisions(
    directory: Path, sections: dict[int, list[SpotRecord]], pct: int
) -> int:
    positions = {
        key: {(spot.row, spot.column): spot.index for spot in spots}
        for key, spots in sections.items()
    }
    inspected: dict[tuple[int, str], set[int]] = defaultdict(set)
    centers: dict[tuple[int, str], set[int]] = defaultdict(set)
    last: dict[tuple[int, str], tuple[float, int]] = {}
    entries = 0
    for row in records(directory, "decisions"):
        key = int(row["section"])
        method = row["method"]
        which = key, method
        center = int(row["center"])
        if int(row["percent"]) != pct or not 0 <= center < len(sections[key]):
            raise ValueError("Invalid decision center or budget")
        if center in centers[which] or int(row["rank"]) != len(centers[which]) + 1:
            raise ValueError("Invalid decision order")
        centers[which].add(center)
        rank_key = (-float(row["score"]), center)
        if which in last and rank_key <= last[which]:
            raise ValueError("Unstable score ranking")
        last[which] = rank_key
        location = sections[key][center]
        patch = set()
        for dy in range(-1, 2):
            for dx in range(-2, 3):
                if 3 * dy * dy + dx * dx in (0, 4):
                    address = location.row + dy, location.column + dx
                    if address in positions[key]:
                        patch.add(positions[key][address])
        cumulative = inspected[which]
        added = patch - cumulative
        if int(row["patch_size"]) != len(patch) or int(row["new_spots"]) != len(added):
            raise ValueError("Decision area mismatch")
        fits = (len(cumulative) + len(added)) * 100 <= pct * len(sections[key])
        if boolean(row["accepted"]) != fits:
            raise ValueError("Decision violates budget rule")
        if fits:
            cumulative.update(added)
        if int(row["inspected"]) != len(cumulative):
            raise ValueError("Invalid cumulative area")
        entries += 1
    for key, spots in sections.items():
        for method in ("lineage", "trio"):
            expected = {s.index for s in spots if method in s.methods}
            if expected != inspected[key, method]:
                raise ValueError("Decision log and visited spots differ")
            if len(expected) < len(spots) * pct // 100 and len(centers[key, method]) != len(
                spots
            ):
                raise ValueError("Review stopped before exhaustion")
    return entries


def reconcile_pairs(
    directory: Path, sections: dict[int, list[SpotRecord]], limit: float
) -> int:
    used: dict[int, set[int]] = defaultdict(set)
    counts: Counter[int] = Counter()
    registered = {int(r["section"]): int(r["pairs"]) for r in records(directory, "support")}
    if set(registered) != set(sections):
        raise ValueError("Missing matching section")
    if not sum(registered.values()):
        return 0
    for row in records(directory, "matching"):
        key = int(row["section"])
        first = int(row["sfl_column"])
        second = int(row["immature_column"])
        if first in used[key] or second in used[key]:
            raise ValueError("Reused column in matching table")
        if not 0 <= min(first, second) <= max(first, second) < len(sections[key]):
            raise ValueError("Invalid match index")
        used[key].update((first, second))
        a, b = sections[key][first], sections[key][second]
        if (a.label, b.label) != ("TLS_SFL", "TLS_immature"):
            raise ValueError("Incorrect label orientation")
        if not 0 <= float(row["distance"]) <= limit:
            raise ValueError("Pair exceeds caliper")
        equal(row["delta_lineage"], a.lineage - b.lineage, "paired lineage")
        equal(row["delta_organizer"], a.organizer - b.organizer, "paired organizer")
        val = math.log10((a.depth + 1) / (b.depth + 1))
        equal(row["delta_log_depth"], val, "paired log depth")
        counts[key] += 1
        if counts[key] != int(row["pair"]):
            raise ValueError("Missing pair index")
    if any(counts[key] != size for key, size in registered.items()):
        raise ValueError("Incorrect number of matched pairs")
    return counts.total()


def metric_values(counts: Counter[str]) -> dict[str, float | None]:
    metrics: dict[str, float | None] = {}
    for key, a, b in [
        ("region_recall", "region_hits", "regions"),
        ("sfl_recall", "sfl_hits", "sfl_regions"),
        ("immature_recall", "immature_hits", "immature_regions"),
        ("spot_recall", "target_spots", "eligible_spots"),
        ("precision", "target_spots", "inspected"),
    ]:
        if not 0 <= counts[a] <= counts[b]:
            raise ValueError("Invalid coverage count")
        metrics[key] = counts[a] / counts[b] if counts[b] else None
    return metrics


def permutation_metrics(
    directory: Path, trials: int
) -> dict[tuple[int, int], dict[str, float | None]]:
    samples: dict[tuple[int, int], list[dict[str, float | None]]] = defaultdict(list)
    for row in records(directory, "permutations"):
        key = int(row["section"]), int(row["percent"])
        if int(row["draw"]) != len(samples[key]) + 1:
            raise ValueError("Missing or duplicate permutation")
        counts = Counter({k: int(v) for k, v in row.items()})
        counts["region_hits"] = counts["sfl_hits"] + counts["immature_hits"]
        counts["regions"] = counts["sfl_regions"] + counts["immature_regions"]
        samples[key].append(metric_values(counts))
    output: dict[tuple[int, int], dict[str, float | None]] = {}
    for key, values in samples.items():
        if len(values) != trials:
            raise ValueError("Unexpected number of permutations")
        output[key] = {}
        for name in values[0]:
            defined = [x for row in values if (x := row[name]) is not None]
            output[key][name] = fmean(defined) if len(defined) == trials else None
    return output


def reconcile(directory: Path) -> dict[str, int]:
    files = validate_results(directory)
    config = read_json(directory / "settings.json")
    if not (directory / "visits.tsv").exists():
        raise ValueError("A study run with --details is required")
    sections = site_records(directory)
    pct = config["primary"]
    outcomes = list(records(directory, "by_section"))
    methods = {o["method"] for o in outcomes if o["method"] != "random"}
    totals = reconcile_regions(directory, sections, methods, config["minimum_region"])
    decisions = reconcile_decisions(directory, sections, pct)
    pairs = reconcile_pairs(directory, sections, config["caliper"])
    random = permutation_metrics(directory, config["permutations"])
    draws = len(random) * config["permutations"]
    seen = set()
    for row in outcomes:
        key, method, budget = int(row["section"]), row["method"], int(row["percent"])
        address = key, method, budget
        if address in seen or key not in sections or budget not in config["percentages"]:
            raise ValueError("Unexpected outcome")
        seen.add(address)
        limit = len(sections[key]) * budget // 100
        equal(row["budget"], limit, "cap")
        if float(row["inspected"]) > limit:
            raise ValueError("Review exceeds the section budget")
        if method == "random":
            measured = random.pop((key, budget))
        elif budget == pct:
            observed = totals.pop((key, method))
            observed["inspected"] = sum(method in v.methods for v in sections[key])
            for name, count in observed.items():
                equal(row[name], count, name)
            measured = metric_values(observed)
        else:
            continue
        for name, metric in measured.items():
            equal(row[name], metric, name)
    expected = len(sections) * (1 + len(methods)) * len(config["percentages"])
    if random or totals or len(seen) != expected:
        raise ValueError("Incomplete inspection results")
    return {
        "files": files,
        "tissue": sum(map(len, sections.values())),
        "pairs": pairs,
        "decisions": decisions,
        "permutation_budget_evaluations": draws,
        "section_budget_methods": len(seen),
    }
