from dataclasses import asdict, dataclass

import numpy as np

from .counts import Index, Scores, Vector
from .matching import Matching, check_maximum
from .protocol import IMM, NEG, SFL
from .statistics import Difference, auroc, difference, ratio


@dataclass(frozen=True)
class Contrast:
    section: int
    panel: str
    auc: float
    full: Difference
    matched: Difference | None

    def row(self) -> dict[str, object]:
        result: dict[str, object] = {
            "section": self.section,
            "panel": self.panel,
            "auroc": self.auc,
        }
        for key, value in asdict(self.full).items():
            result["full_" + key] = value
            result["matched_" + key] = getattr(self.matched, key) if self.matched else None
        return result


@dataclass(frozen=True)
class Profile:
    scores: Scores
    matching: Matching
    contrasts: dict[str, Contrast]

    @property
    def number(self) -> int:
        return self.scores.section.sample.number

    def depths(self, label: str) -> Index:
        indices = self.scores.section.indices(label)
        return self.scores.counts.depth[list(indices)]

    def balance(self) -> dict[str, object]:
        organizer = self.contrasts["organizer"]
        result: dict[str, object] = {"section": self.number}
        for name in ("lineage", "log_depth"):
            matched = self.contrasts[name].matched
            result[name] = matched.smd if matched else None
        result["full_raw"] = organizer.full.raw
        result["matched_raw"] = organizer.matched.raw if organizer.matched else None
        result["full_smd"] = organizer.full.smd
        result["matched_smd"] = organizer.matched.smd if organizer.matched else None
        return result

    def depth_summary(self) -> list[dict[str, object]]:
        rows = []
        for label in (NEG, IMM, SFL):
            data = self.depths(label)
            if not data.size:
                continue
            q1, median, q3 = np.quantile(data, (0.25, 0.5, 0.75))
            rows.append(
                {
                    "section": self.number,
                    "label": label,
                    "spots": int(data.size),
                    "lower": float(q1),
                    "median": float(median),
                    "upper": float(q3),
                    "zero_depth": int((data == 0).sum()),
                }
            )
        return rows

    def support(self) -> dict[str, object]:
        result = asdict(self.matching.bound)
        result["section"] = self.number
        result["maximum_diagnostic"] = check_maximum(self.matching.graph, self.matching.bound)
        return result


def compare(scores: Scores, matching: Matching, pooling: str) -> Profile:
    left, right = matching.paired_indices
    full_left = list(matching.graph.sfl)
    full_right = list(matching.graph.immature)
    outcomes: dict[str, Contrast] = {}
    series: dict[str, Vector] = {**scores.values, "log_depth": scores.log_depth}
    for name, values in series.items():
        a, b = values[full_left], values[full_right]
        matched = difference(values[left], values[right], pooling) if left.size else None
        outcomes[name] = Contrast(
            scores.section.sample.number, name, auroc(a, b), difference(a, b, pooling), matched
        )
    return Profile(scores, matching, outcomes)


def describe(profiles: list[Profile], name: str) -> dict[str, object]:
    if not profiles:
        raise ValueError("Empty profile set")
    sfl = np.concatenate([p.depths(SFL) for p in profiles])
    immature = np.concatenate([p.depths(IMM) for p in profiles])
    non_tls = sum(len(p.scores.section.indices(NEG)) for p in profiles)
    spots = sum(p.scores.section.size for p in profiles)
    left, right = float(np.median(sfl)), float(np.median(immature))
    return {
        "section": name,
        "spots": spots,
        "sfl": int(sfl.size),
        "immature": int(immature.size),
        "non_tls": non_tls,
        "other": spots - non_tls - int(sfl.size + immature.size),
        "median_sfl": left,
        "median_immature": right,
        "ratio": ratio(left, right),
        "pairs": sum(p.matching.bound.pairs for p in profiles),
        "ceiling": sum(p.matching.bound.ceiling for p in profiles),
        "zero_depth": sum(int(np.count_nonzero(p.scores.counts.depth == 0)) for p in profiles),
    }


def pooled(profiles: list[Profile]) -> list[dict[str, object]]:
    rows = [describe([p], f"P-{p.number}") for p in profiles]
    rows.append(describe(profiles, "All"))
    return rows
