from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import asdict
from statistics import fmean, stdev

from .inspection import FieldReview, Outcome
from .protocol import ORDERS, Protocol
from .statistics import ratio


def outcome_grid(
    reviews: list[FieldReview], protocol: Protocol
) -> dict[tuple[str, int], list[Outcome]]:
    groups: dict[tuple[str, int], list[Outcome]] = defaultdict(list)
    expected = {(key, p) for key in ORDERS for p in protocol.percentages}
    seen: set[int] = set()
    for item in reviews:
        if item.number in seen:
            raise ValueError("Repeated section")
        seen.add(item.number)
        keys = {(o.method, o.percentage) for o in item.outcomes}
        if keys != expected or len(item.outcomes) != len(expected):
            raise ValueError("Incomplete or repeated section outcomes")
        for outcome in item.outcomes:
            if outcome.section != item.number:
                raise ValueError("Section changes within an outcome grid")
            groups[outcome.method, outcome.percentage].append(outcome)
    if not seen:
        raise ValueError("No sections")
    return dict(groups)


def macro(rows: list[Outcome], name: str) -> float | None:
    if not rows or any(o.values[name] is None for o in rows):
        return None
    return fmean(o.value(name) for o in rows)


def pooled_ratio(rows: list[Outcome], hits: str, total: str) -> float | None:
    return ratio(sum(o.value(hits) for o in rows), sum(o.value(total) for o in rows))


def summarize(
    groups: dict[tuple[str, int], list[Outcome]], protocol: Protocol
) -> list[dict[str, object]]:
    result = []
    for method in ORDERS:
        row: dict[str, object] = {"method": method}
        for pct in protocol.percentages:
            row[f"region_{pct}"] = macro(groups[method, pct], "region_recall")
        primary = groups[method, protocol.primary]
        row["spot_recall"] = macro(primary, "spot_recall")
        row["precision"] = macro(primary, "precision")
        result.append(row)
    return result


def estimates(groups: dict[tuple[str, int], list[Outcome]]) -> Iterator[dict[str, object]]:
    for (method, pct), rows in sorted(groups.items()):
        yield {
            "method": method,
            "percent": pct,
            "sections": len(rows),
            "macro_regions": macro(rows, "region_recall"),
            "pooled_regions": pooled_ratio(rows, "region_hits", "regions"),
            "macro_sfl": macro(rows, "sfl_recall"),
            "pooled_sfl": pooled_ratio(rows, "sfl_hits", "sfl_regions"),
            "macro_immature": macro(rows, "immature_recall"),
            "pooled_immature": pooled_ratio(rows, "immature_hits", "immature_regions"),
            "macro_spots": macro(rows, "spot_recall"),
            "pooled_spots": pooled_ratio(rows, "target_spots", "eligible_spots"),
            "macro_precision": macro(rows, "precision"),
            "pooled_precision": pooled_ratio(rows, "target_spots", "inspected"),
        }


def paired_hits(reviews: list[FieldReview], percentage: int) -> list[dict[str, object]]:
    records: list[dict[str, int]] = []
    for review in reviews:
        base = review.coverage("lineage", percentage)
        composite = review.coverage("trio", percentage)
        records.append(
            {
                "inspected": base.inspected,
                "composite_inspected": composite.inspected,
                "sfl_hits": base.sfl_hits,
                "sfl_regions": base.sfl_regions,
                "immature_hits": base.immature_hits,
                "immature_regions": base.immature_regions,
                "regions": base.regions,
                "lineage_hits": base.hits,
                "composite_hits": composite.hits,
                "eligible_spots": base.eligible_spots,
                "lineage_spots": base.target_spots,
                "composite_spots": composite.target_spots,
            }
        )
    if not records:
        raise ValueError("No paired sections")
    totals = {key: sum(r[key] for r in records) for key in records[0]}
    result: list[dict[str, object]] = [
        {"section": f"P-{v.number}", **row} for v, row in zip(reviews, records, strict=True)
    ]
    result.append({"section": "All", **totals})
    return result


def influence(reviews: list[FieldReview], percentage: int) -> Iterator[dict[str, object]]:
    if len(reviews) < 2:
        raise ValueError("Omission analysis requires multiple sections")
    for omit in [None, *(review.number for review in reviews)]:
        retained = [v for v in reviews if v.number != omit]
        means = {}
        for method in ("lineage", "trio"):
            counts = [v.coverage(method, percentage) for v in retained]
            means[method] = fmean(c.hits / c.regions for c in counts)
        yield {
            "omitted": "none" if omit is None else f"P-{omit}",
            "sections": len(retained),
            "lineage": means["lineage"],
            "trio": means["trio"],
            "difference": means["trio"] - means["lineage"],
        }


def composition(reviews: list[FieldReview], percentage: int) -> Iterator[dict[str, object]]:
    for review in reviews:
        base = review.selections["lineage", percentage].mask
        combined = review.selections["trio", percentage].mask
        common = base & combined
        eligible = review.targets.eligible
        regions = review.targets.regions
        retained = sum(r.reached(base) and r.reached(combined) for r in regions)
        b = review.coverage("lineage", percentage)
        c = review.coverage("trio", percentage)
        yield {
            "section": review.number,
            "sfl_share": ratio(b.sfl_regions, b.regions),
            "sfl_share_lineage": ratio(b.sfl_hits, b.hits),
            "sfl_share_trio": ratio(c.sfl_hits, c.hits),
            "shared_inspection": common.bit_count(),
            "shared_target_spots": (common & eligible).bit_count(),
            "shared_hits": retained,
            "lineage_only_hits": b.hits - retained,
            "trio_only_hits": c.hits - retained,
            "spot_difference": c.target_spots - b.target_spots,
            "region_difference": c.hits - b.hits,
        }


def random_diagnostics(reviews: list[FieldReview]) -> Iterator[dict[str, object]]:
    for review in reviews:
        for pct, replicates in review.permutations.items():
            for key in ("region_recall", "spot_recall", "precision"):
                values = [row.metrics()[key] for row in replicates]
                finite = [float(x) for x in values if x is not None]
                sigma = stdev(finite) if len(finite) > 1 else None
                yield {
                    "section": review.number,
                    "percent": pct,
                    "metric": key,
                    "trials": len(values),
                    "defined": len(finite),
                    "mean": fmean(finite) if finite else None,
                    "sd_between_permutations": sigma,
                    "monte_carlo_se": sigma / len(finite) ** 0.5 if sigma is not None else None,
                }


def permutation_rows(reviews: Iterable[FieldReview]) -> Iterator[dict[str, object]]:
    for review in reviews:
        for pct, replicates in review.permutations.items():
            for index, entry in enumerate(replicates, 1):
                yield {
                    "section": review.number,
                    "percent": pct,
                    "draw": index,
                    **asdict(entry),
                }
