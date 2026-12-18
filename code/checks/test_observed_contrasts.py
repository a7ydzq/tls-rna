import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import NormalDist, fmean, median, quantiles, stdev

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment
from scipy.stats import beta, binom, binomtest, rankdata

from follicle_review.study import Study


def read_table(root: Path, table: str) -> list[dict[str, str]]:
    with (root / "observations" / (table + ".tsv")).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def test_depth_quartiles_and_pooled_medians(root: Path, study: Study) -> None:
    reported = {(int(row["section"]), row["label"]): row for row in read_table(root, "depth")}
    pooled = defaultdict(list)
    sections = {row["section"]: row for row in read_table(root, "table2")}
    labeled = Counter()
    total = 0
    for profile in study.profiles:
        counts = profile.scores.counts
        labels = profile.scores.section.labels
        groups = defaultdict(list)
        for tag, depth in zip(labels, counts.depth.tolist(), strict=True):
            groups[tag].append(depth)
            pooled[tag].append(depth)
        total += len(labels)
        labeled.update(labels)
        row = sections[f"P-{profile.number}"]
        assert int(row["spots"]) == len(labels)
        assert int(row["zero_depth"]) == sum(v.count(0) for v in groups.values())
        for tag, name in (
            ("TLS_SFL", "sfl"),
            ("TLS_immature", "immature"),
            ("NO_TLS", "non_tls"),
        ):
            values = groups[tag]
            record = reported.pop((profile.number, tag))
            assert len(values) == int(record["spots"]) == int(row[name])
            assert values.count(0) == int(record["zero_depth"])
            expected = quantiles(values, n=4, method="inclusive")
            assert [float(record[k]) for k in ("lower", "median", "upper")] == expected
            if name in ("sfl", "immature"):
                assert float(row["median_" + name]) == median(values)
        ratio = median(groups["TLS_SFL"]) / median(groups["TLS_immature"])
        assert float(row["ratio"]) == pytest.approx(ratio)
    assert not reported
    union = sections["All"]
    assert int(union["spots"]) == total
    assert int(union["other"]) == total - sum(
        labeled[k] for k in ("TLS_SFL", "TLS_immature", "NO_TLS")
    )
    left = median(pooled["TLS_SFL"])
    right = median(pooled["TLS_immature"])
    assert float(union["median_sfl"]) == left
    assert float(union["median_immature"]) == right
    assert float(union["ratio"]) == pytest.approx(left / right)


def test_measured_gene_denominators(root: Path, study: Study) -> None:
    rows = read_table(root, "panels")
    summaries = {(int(row["section"]), row["panel"]): row for row in rows}
    assert len(summaries) == len(rows)
    for profile in study.profiles:
        scores = profile.scores
        genes = set(scores.counts.symbols)
        for name, expected in study.protocol.panels.items():
            row = summaries.pop((profile.number, name))
            included = [g for g in expected if g in genes]
            absent = [g for g in expected if g not in genes]
            assert row["present"] == ",".join(included)
            assert row["absent"] == ",".join(absent)
            assert int(row["denominator"]) == len(included)
            assert int(row["features"]) == scores.counts.feature_count
            vector = scores.values[name].tolist()
            assert min(vector) >= 0
            assert int(row["positive_spots"]) == sum(x > 0 for x in vector)
            assert float(row["mean"]) == pytest.approx(fmean(vector))
            assert float(row["sd"]) == pytest.approx(stdev(vector))
            for value, depth in zip(vector, scores.counts.depth, strict=True):
                if not depth:
                    assert value == 0
    assert not summaries


def test_rank_sums_and_observed_ties(root: Path, study: Study) -> None:
    rows = read_table(root, "contrasts")
    entries = {(int(row["section"]), row["panel"]): row for row in rows}
    ties = 0
    for profile in study.profiles:
        labels = profile.scores.section.labels
        groups = np.array(labels)
        panels = dict(profile.scores.values)
        panels["log_depth"] = np.log10(profile.scores.counts.depth + 1)
        for panel, vector in panels.items():
            left = vector[groups == "TLS_SFL"]
            right = vector[groups == "TLS_immature"]
            n, m = len(left), len(right)
            ranks = rankdata(np.concatenate((left, right)), method="average")
            u = ranks[:n].sum() - n * (n + 1) / 2
            other = ranks[n:].sum() - m * (m + 1) / 2
            assert u + other == n * m
            ties += len(set(left).intersection(right))
            assert float(entries.pop((profile.number, panel))["auroc"]) == pytest.approx(
                u / (n * m)
            )
    assert ties > 0
    assert not entries


def test_greedy_certificate_on_tissue(root: Path, study: Study) -> None:
    support = {int(r["section"]): r for r in read_table(root, "support")}
    totals = Counter()
    for profile in study.profiles:
        group = profile.matching
        graph = group.graph
        report = support.pop(profile.number)
        left = {e.sfl for e in group.accepted}
        right = {e.immature for e in group.accepted}
        k = len(group.accepted)
        assert len(left) == len(right) == k
        assert int(report["pairs"]) == k
        assert int(report["eligible_edges"]) == len(graph.edges)
        assert int(report["sfl_with_neighbor"]) == len({edge.sfl for edge in graph.edges})
        assert int(report["immature_with_neighbor"]) == len(
            {edge.immature for edge in graph.edges}
        )
        for edge in graph.edges:
            assert edge.sfl in left or edge.immature in right
        available = np.zeros((len(graph.sfl), len(graph.immature)), dtype=np.int8)
        for edge in graph.edges:
            available[edge.sfl, edge.immature] = 1
        rows, cols = linear_sum_assignment(available, maximize=True)
        size = int(available[rows, cols].sum())
        assert int(report["maximum_diagnostic"]) == size
        upper = min(*available.shape, len(left) + len(right))
        assert k <= size <= upper
        assert int(report["ceiling"]) == upper
        assert int(report["unavoidable_unmatched"]) == len(graph.sfl) - upper
        assert float(report["retained"]) == pytest.approx(k / len(graph.sfl))
        distances = [e.distance for e in group.accepted]
        assert float(report["mean_distance"]) == pytest.approx(fmean(distances))
        assert float(report["max_distance"]) == max(distances)
        totals.update(pairs=k, maximum=size, ceiling=upper)
    assert not support
    assert totals["pairs"] < totals["maximum"] < totals["ceiling"]


def test_pair_columns_and_signed_differences(root: Path, study: Study) -> None:
    pairs = defaultdict(list)
    for row in read_table(root, "matching"):
        pairs[int(row["section"])].append(row)
    for profile in study.profiles:
        scores = profile.scores
        rows = pairs.pop(profile.number)
        labels = scores.section.labels
        lineage = scores.values["lineage"]
        organizer = scores.values["organizer"]
        depth = [math.log10(int(x) + 1) for x in scores.counts.depth]
        ids = [i for i, v in enumerate(labels) if v in ("TLS_SFL", "TLS_immature")]
        scales = [stdev(float(values[i]) for i in ids) for values in (lineage, depth)]
        used = set()
        distance = 0.0
        assert len(rows) == len(profile.matching.accepted)
        for index, row in enumerate(rows, 1):
            i = int(row["sfl_column"])
            j = int(row["immature_column"])
            assert int(row["pair"]) == index
            assert labels[i] == "TLS_SFL" and labels[j] == "TLS_immature"
            assert not {i, j} & used
            used.update((i, j))
            dl = float(lineage[i] - lineage[j])
            dd = depth[i] - depth[j]
            assert float(row["delta_lineage"]) == pytest.approx(dl)
            assert float(row["delta_log_depth"]) == pytest.approx(dd)
            assert float(row["delta_organizer"]) == pytest.approx(organizer[i] - organizer[j])
            length = math.hypot(dl / scales[0], dd / scales[1])
            assert float(row["distance"]) == pytest.approx(length)
            assert distance <= length + 1e-12 and length <= study.protocol.caliper
            distance = length
    assert not pairs


def test_binary_interval_tail_probabilities(study: Study) -> None:
    audit = study.audit["binary"]
    tail = (1 - audit["interval_level"]) / 2
    for key in ("annotation_files", "aligned"):
        counts = audit[key]
        positive, negative = counts["tls"], counts["non_tls"]
        assert positive + negative == counts["denominator"]
        lower, upper = counts["spot_interval"]
        assert lower < counts["prevalence"] < upper
        assert binom.sf(positive - 1, positive + negative, lower) == pytest.approx(tail)
        assert binom.cdf(positive, positive + negative, upper) == pytest.approx(tail)


def test_independent_unit_resolution(root: Path, study: Study) -> None:
    table = read_table(root, "independent_units")
    assert [int(row["independent_units"]) for row in table] == list(range(2, 12))
    for row in table:
        n = int(row["independent_units"])
        assert float(row["sign_floor"]) == pytest.approx(binomtest(n, n).pvalue)
        if n < 4 or n > 10:
            assert row["critical_r"] == row["detectable_r"] == "NE"
            continue
        critical = float(row["critical_r"])
        density = beta((n - 2) / 2, (n - 2) / 2, loc=-1, scale=2)
        assert 2 * density.sf(critical) == pytest.approx(study.protocol.alpha)
        detectable = float(row["detectable_r"])
        assert critical < detectable < 1
        scale = 1 / math.sqrt(n - 3)
        transformed = NormalDist(math.atanh(detectable), scale)
        cutoff = math.atanh(critical)
        chance = transformed.cdf(-cutoff) + 1 - transformed.cdf(cutoff)
        assert chance == pytest.approx(study.protocol.power)
