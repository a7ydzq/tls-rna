from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass
from statistics import fmean

import numpy as np

from .counts import Scores, Vector
from .lattice import Lattice, Targets, components, members, neighborhoods
from .protocol import COMBINATIONS, IMM, SFL, Protocol
from .statistics import ratio, standardize


@dataclass(frozen=True)
class Ranking:
    method: str
    centers: tuple[int, ...]
    means: Vector | None

    @classmethod
    def descending(cls, method: str, values: Vector) -> "Ranking":
        if not np.isfinite(values).all() or values.ndim != 1:
            raise ValueError("Invalid patch scores")
        return cls(method, tuple(np.argsort(-values, kind="stable").tolist()), values)


def rankings(scores: Scores, lattice: Lattice, targets: Targets) -> Iterator[Ranking]:
    for name, values in scores.values.items():
        yield Ranking.descending(name, lattice.means(values))
    z = {key: standardize(scores.values[key]) for key in COMBINATIONS["trio"]}
    for name, names in COMBINATIONS.items():
        combined = np.sum([z[key] for key in names], axis=0)
        yield Ranking.descending(name, lattice.means(combined))
    yield Ranking("raster", lattice.raster, None)
    yield Ranking.descending("oracle", lattice.fractions(targets.annotated))


@dataclass(frozen=True)
class Decision:
    rank: int
    center: int
    new_spots: int
    inspected: int
    accepted: bool


@dataclass(frozen=True)
class Selection:
    mask: int
    decisions: tuple[Decision, ...]
    remaining: int

    @property
    def size(self) -> int:
        return self.mask.bit_count()


def inspect(
    patches: tuple[int, ...], order: Iterable[int], budget: int, trace: bool = False
) -> Selection:
    if budget < 0 or budget > len(patches):
        raise ValueError("Invalid budget")
    reviewed = 0
    remaining = budget
    decisions: list[Decision] = []
    for rank, center in enumerate(order, 1):
        if not remaining:
            break
        patch = patches[center]
        new = (patch & ~reviewed).bit_count()
        fits = new <= remaining
        if fits:
            reviewed |= patch
            remaining -= new
        if trace:
            decisions.append(Decision(rank, center, new, budget - remaining, fits))
    return Selection(reviewed, tuple(decisions), remaining)


@dataclass(frozen=True)
class Coverage:
    inspected: int
    eligible_spots: int
    target_spots: int
    sfl_regions: int
    immature_regions: int
    sfl_hits: int
    immature_hits: int

    @property
    def hits(self) -> int:
        return self.sfl_hits + self.immature_hits

    @property
    def regions(self) -> int:
        return self.sfl_regions + self.immature_regions

    @property
    def region_recall(self) -> float | None:
        return ratio(self.hits, self.regions)

    @property
    def spot_recall(self) -> float | None:
        return ratio(self.target_spots, self.eligible_spots)

    @property
    def precision(self) -> float | None:
        return ratio(self.target_spots, self.inspected)

    def metrics(self) -> dict[str, float | int | None]:
        return {
            **asdict(self),
            "regions": self.regions,
            "region_hits": self.hits,
            "region_recall": self.region_recall,
            "spot_recall": self.spot_recall,
            "precision": self.precision,
            "sfl_recall": ratio(self.sfl_hits, self.sfl_regions),
            "immature_recall": ratio(self.immature_hits, self.immature_regions),
        }


def measure(targets: Targets, selected: int) -> Coverage:
    sfl = targets.group(SFL)
    immature = targets.group(IMM)
    return Coverage(
        selected.bit_count(),
        targets.eligible.bit_count(),
        (selected & targets.eligible).bit_count(),
        len(sfl),
        len(immature),
        sum(r.reached(selected) for r in sfl),
        sum(r.reached(selected) for r in immature),
    )


@dataclass(frozen=True)
class Outcome:
    section: int
    method: str
    percentage: int
    budget: int
    replicates: int
    values: dict[str, float | int | None]

    def row(self) -> dict[str, object]:
        return {
            "section": self.section,
            "method": self.method,
            "percent": self.percentage,
            "budget": self.budget,
            "replicates": self.replicates,
            **self.values,
        }

    def value(self, name: str) -> float:
        result = self.values[name]
        if result is None:
            raise ValueError(f"Undefined {name} on section {self.section}")
        return float(result)


def average_metrics(replicates: Sequence[Coverage]) -> dict[str, float | None]:
    if not replicates:
        raise ValueError("At least one permutation is required")
    rows = [coverage.metrics() for coverage in replicates]
    means = {}
    for key in rows[0]:
        observed = [float(v) for r in rows if (v := r[key]) is not None]
        means[key] = fmean(observed) if len(observed) == len(rows) else None
    return means


def random_review(
    section: int, lattice: Lattice, targets: Targets, protocol: Protocol
) -> tuple[list[Outcome], dict[int, list[Coverage]]]:
    generator = np.random.default_rng(protocol.seed + section)
    budgets = protocol.budgets(lattice.size)
    trials: dict[int, list[Coverage]] = {key: [] for key in budgets}
    shared = protocol.defaults.random_budget_order == "shared"
    groups = [tuple(budgets)] if shared else [(key,) for key in budgets]
    for group in groups:
        for _ in range(protocol.permutations):
            order = generator.permutation(lattice.size).tolist()
            for pct in group:
                chosen = inspect(lattice.patches, order, budgets[pct])
                trials[pct].append(measure(targets, chosen.mask))
    means = [
        Outcome(section, "random", pct, budgets[pct], len(rows), average_metrics(rows))
        for pct, rows in trials.items()
    ]
    return means, trials


@dataclass(frozen=True)
class FieldReview:
    scores: Scores
    lattice: Lattice
    targets: Targets
    orders: dict[str, Ranking]
    selections: dict[tuple[str, int], Selection]
    outcomes: list[Outcome]
    permutations: dict[int, list[Coverage]]

    @property
    def number(self) -> int:
        return self.scores.section.sample.number

    def coverage(self, method: str, percentage: int) -> Coverage:
        return measure(self.targets, self.selections[method, percentage].mask)

    def reached_components(self, percentage: int) -> Iterator[dict[str, object]]:
        for i, region in enumerate(self.targets.regions, 1):
            row: dict[str, object] = {
                "section": self.number,
                "component": i,
                "label": region.label,
                "size": region.size,
            }
            for method in self.orders:
                inspected = self.selections[method, percentage].mask
                row[method + "_count"] = region.coverage(inspected)
                row[method + "_hit"] = region.reached(inspected)
            yield row

    def trace_rows(self, method: str, percentage: int) -> Iterator[dict[str, object]]:
        order = self.orders[method]
        selection = self.selections[method, percentage]
        for decision in selection.decisions:
            center = decision.center
            yield {
                "section": self.number,
                "method": method,
                "percent": percentage,
                **asdict(decision),
                "score": float(order.means[center]) if order.means is not None else None,
                "patch_size": self.lattice.patches[center].bit_count(),
            }

    def spot_rows(self, percentage: int) -> Iterator[dict[str, object]]:
        section = self.scores.section
        regions = {
            index: k
            for k, region in enumerate(self.targets.regions, 1)
            for index in members(region.mask)
        }
        for i, spot in enumerate(section.spots):
            yield {
                "section": self.number,
                "matrix_index": i,
                "row": spot.row,
                "column": spot.column,
                "depth": int(self.scores.counts.depth[i]),
                "label": section.labels[i],
                "region": regions.get(i),
                **{k: float(v[i]) for k, v in self.scores.values.items()},
                **{
                    method
                    + "_visited": bool(self.selections[method, percentage].mask & (1 << i))
                    for method in self.orders
                },
            }


def review(scores: Scores, protocol: Protocol) -> FieldReview:
    section = scores.section
    number = section.sample.number
    grid = neighborhoods(section)
    targets = components(section, grid, protocol.minimum_region)
    if not targets.regions:
        raise ValueError("Section has no eligible target components")
    orders = {item.method: item for item in rankings(scores, grid, targets)}
    selections = {}
    outcomes: list[Outcome] = []
    for method, order in orders.items():
        for pct, cap in protocol.budgets(section.size).items():
            trace = pct == protocol.primary and method in ("lineage", "trio")
            chosen = inspect(grid.patches, order.centers, cap, trace)
            selections[method, pct] = chosen
            values = measure(targets, chosen.mask).metrics()
            outcomes.append(Outcome(number, method, pct, cap, 1, values))
    random, trials = random_review(number, grid, targets, protocol)
    return FieldReview(scores, grid, targets, orders, selections, outcomes + random, trials)
