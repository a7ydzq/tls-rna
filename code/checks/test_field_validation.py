import csv
import gzip
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

import h5py
import numpy as np
import pytest
from scipy.sparse import csc_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.stats import zscore

from follicle_review.study import Study


def test_raw_counts_with_scipy_csc(study: Study, geo: Path) -> None:
    for profile in study.profiles:
        scores = profile.scores
        file = next(geo.glob(f"*_P_{profile.number}_filtered_feature_bc_matrix.h5"))
        with h5py.File(file, "r") as handle:
            m = handle["matrix"]
            raw = csc_matrix(
                (m["data"][:], m["indices"][:], m["indptr"][:]), shape=tuple(m["shape"][:])
            )
            genes = [s.decode() for s in m["features/name"][:]]
            assert set(m["features/feature_type"][:]) == {b"Gene Expression"}
            order = [v.decode() for v in m["barcodes"][:]]
        assert order == [spot.barcode for spot in scores.section.spots]
        depth = np.ravel(raw.sum(axis=0))
        np.testing.assert_array_equal(scores.counts.depth, depth)
        normalized = raw.multiply(10000 / np.maximum(depth, 1)).tocsr()
        normalized.data = np.log(normalized.data + 1)
        lookup = {gene: i for i, gene in enumerate(genes)}
        for key, panel in study.protocol.panels.items():
            subset = [lookup[g] for g in panel if g in lookup]
            expected = normalized[subset].toarray().mean(axis=0)
            np.testing.assert_allclose(scores.values[key], expected, atol=2e-15)
            assert len(subset) == len(scores.present[key])
        del raw, normalized


def test_raw_coordinate_and_label_join(study: Study, geo: Path) -> None:
    for profile in study.profiles:
        field = profile.scores.section
        sample = field.sample.accession
        with gzip.open(next(geo.glob(sample + "*positions*")), "rt") as handle:
            spatial = {
                row[0]: tuple(map(int, row[2:])) for row in csv.reader(handle) if row[1] == "1"
            }
        with gzip.open(next(geo.glob(sample + "*TLS*")), "rt") as handle:
            reader = csv.reader(handle)
            next(reader)
            labels = dict(reader)
        assert spatial.keys() == set(profile.scores.counts.barcodes)
        for i, spot in enumerate(field.spots):
            assert spatial[spot.barcode] == (spot.row, spot.column, spot.pixel_y, spot.pixel_x)
            assert field.labels[i] == labels.get(spot.barcode)
        missing = set(x for absent in profile.scores.absent.values() for x in absent)
        assert missing == (set() if profile.number == 1 else {"CD83", "FCER2"})


def test_distance_graph_and_maximality(study: Study) -> None:
    for profile in study.profiles:
        scores = profile.scores
        left = [i for i, x in enumerate(scores.section.labels) if x == "TLS_SFL"]
        right = [i for i, x in enumerate(scores.section.labels) if x == "TLS_immature"]
        values = np.stack([scores.values["lineage"], np.log10(1 + scores.counts.depth)], axis=1)
        standardized = zscore(values[left + right], axis=0, ddof=1)
        d = cdist(standardized[: len(left)], standardized[len(left) :])
        valid = set(zip(*np.where(d <= 0.2), strict=True))
        got = {(e.sfl, e.immature) for e in profile.matching.graph.edges}
        assert got == valid
        assert tuple(left) == profile.matching.graph.sfl
        assert tuple(right) == profile.matching.graph.immature
        for edge in profile.matching.accepted:
            smallest = min(valid, key=lambda pair: (d[pair], *pair))
            assert smallest == (edge.sfl, edge.immature)
            assert edge.distance == pytest.approx(d[smallest])
            valid = {
                pair for pair in valid if pair[0] != smallest[0] and pair[1] != smallest[1]
            }
        assert not valid


def test_direct_auc_and_group_variances(study: Study) -> None:
    for profile in study.profiles:
        scores = profile.scores
        sfl = np.array(scores.section.labels) == "TLS_SFL"
        imm = np.array(scores.section.labels) == "TLS_immature"
        i, j = profile.matching.paired_indices
        for name, vec in scores.values.items():
            result = profile.contrasts[name]
            delta = vec[sfl, None] - vec[None, imm]
            expected = (
                np.count_nonzero(delta > 0) + 0.5 * np.count_nonzero(delta == 0)
            ) / delta.size
            assert result.auc == pytest.approx(expected)
            for summary, a, b in [
                (result.full, vec[sfl], vec[imm]),
                (result.matched, vec[i], vec[j]),
            ]:
                assert summary is not None
                numerator = mean(a) - mean(b)
                assert summary.raw == pytest.approx(numerator)
                scatter = sum((x - mean(v)) ** 2 for v in (a, b) for x in v)
                if scatter == 0:
                    assert summary.smd is None
                else:
                    scale = math.sqrt(scatter / (len(a) + len(b) - 2))
                    assert summary.smd == pytest.approx(numerator / scale)


def physical_neighbors(coordinates: list[tuple[int, int]]) -> list[set[int]]:
    xy = np.asarray(coordinates, dtype=float)
    xy[:, 0] *= math.sqrt(3)
    tree = cKDTree(xy)
    nearest = tree.query_ball_point(xy, 2.001)
    return [set(group) for group in nearest]


def test_spatial_components_in_euclidean_coordinates(study: Study) -> None:
    for field in study.reviews:
        section = field.scores.section
        neighbors = physical_neighbors([(s.row, s.column) for s in section.spots])
        for index, patch in enumerate(neighbors):
            encoded = sum(2**j for j in patch)
            assert field.lattice.patches[index] == encoded
        for label in ("TLS_SFL", "TLS_immature"):
            ids = [i for i, x in enumerate(section.labels) if x == label]
            adjacency = np.array([[j in neighbors[i] for j in ids] for i in ids])
            n, groups = connected_components(adjacency, directed=False)
            observed = {r.mask for r in field.targets.regions if r.label == label}
            expected = set()
            for group in range(n):
                chosen = [i for i, index in zip(ids, groups, strict=True) if index == group]
                if len(chosen) >= 3:
                    expected.add(sum(2**j for j in chosen))
            assert observed == expected


def test_full_field_ranking_inputs(study: Study) -> None:
    for field in study.reviews:
        section = field.scores.section
        patches = physical_neighbors([s.grid for s in section.spots])
        series = field.scores.values.copy()
        combined = np.zeros(section.size)
        for i, key in enumerate(["lineage", "organizer", "germinal"]):
            xs = series[key]
            combined += (xs - mean(xs)) / stdev(xs)
            if i:
                series["duo" if i == 1 else "trio"] = combined.copy()
        series["oracle"] = np.array(
            [float(s in ("TLS_SFL", "TLS_immature")) for s in section.labels]
        )
        for method, values in series.items():
            observed = field.orders[method]
            manual = np.array(
                [math.fsum(values[j] for j in patch) / len(patch) for patch in patches]
            )
            np.testing.assert_allclose(observed.means, manual, rtol=1e-12, atol=1e-13)
            ordered = manual[list(observed.centers)]
            assert np.all(np.diff(ordered) <= 1e-12)
            for i, j in zip(observed.centers, observed.centers[1:]):
                if observed.means[i] == observed.means[j]:
                    assert i < j


def test_all_deterministic_routes(study: Study) -> None:
    for field in study.reviews:
        coords = [spot.grid for spot in field.scores.section.spots]
        neighborhoods = physical_neighbors(coords)
        assert list(field.orders["raster"].centers) == sorted(
            range(len(coords)), key=coords.__getitem__
        )
        for (method, pct), plan in field.selections.items():
            cap = math.floor(len(coords) * pct / 100)
            whole: set[int] = set()
            for center in field.orders[method].centers:
                additions = neighborhoods[center] - whole
                if len(additions) <= cap - len(whole):
                    whole.update(additions)
            assert plan.mask == sum(2**j for j in whole)
            assert plan.remaining == cap - len(whole)
            assert plan.size <= cap
            if plan.decisions:
                assert plan.decisions[-1].inspected == len(whole)
                assert sum(d.new_spots for d in plan.decisions if d.accepted) == len(whole)


def test_donor_totals_from_distinct_fields(study: Study, geo: Path) -> None:
    broad = Counter()
    agreement = Counter()
    nuclei = Counter()
    with gzip.open(next(geo.glob("GSM8381648*csv.gz")), "rt") as stream:
        rows = csv.reader(stream)
        headings = next(rows)
        marker = headings.index("broad_clusters_122023_short")
        atlas = headings.index("ATAC:pat_clust_putative_annotations")
        for row in rows:
            donor, site, _ = row[0].split("_", 2)
            if site.startswith("Tu"):
                order = int(donor.removeprefix("Pat"))
                nuclei[order] += 1
                if row[marker] == "B":
                    broad[order] += 1
                    agreement[order] += int(row[atlas] == "BCells")
    for entry in study.donor_rows:
        k = entry["donor_order"]
        assert entry["nuclei"] == nuclei[k]
        assert entry["broad"] == broad[k]
        assert entry["both"] == agreement[k]


def test_region_counts_from_section_membership(root: Path, study: Study) -> None:
    with (root / "observations" / "regions.tsv").open() as source:
        regions = list(csv.DictReader(source, delimiter="\t"))
    with (root / "observations" / "reached.tsv").open() as source:
        reached = {
            (int(row["section"]), int(row["component"])): row
            for row in csv.DictReader(source, delimiter="\t")
        }
    excluded_total = 0
    for field in study.reviews:
        section = field.scores.section
        members = defaultdict(list)
        with (root / "observations" / "visits.tsv").open() as source:
            for row in csv.DictReader(source, delimiter="\t"):
                if int(row["section"]) != field.number or row["region"] == "NE":
                    continue
                members[int(row["region"])].append(row)
        metadata = [r for r in regions if int(r["section"]) == field.number]
        assigned = set()
        for detail in metadata:
            number = int(detail["component"])
            key = (field.number, number)
            size = int(detail["size"])
            threshold = math.ceil(size / 2)
            assert int(detail["minimum_hits"]) == threshold
            if size < study.protocol.minimum_region:
                assert detail["eligible"] == "False"
                assert key not in reached and number not in members
                excluded_total += size
                continue
            assert detail["eligible"] == "True"
            visits = members.pop(number)
            assert len(visits) == size
            assert {r["label"] for r in visits} == {detail["label"]}
            coordinates = {int(r["matrix_index"]) for r in visits}
            assert len(coordinates) == size and coordinates.isdisjoint(assigned)
            assigned.update(coordinates)
            for col, attribute in (("centroid_row", "row"), ("centroid_col", "column")):
                location = mean(getattr(section.spots[j], attribute) for j in coordinates)
                assert float(detail[col]) == pytest.approx(location)
            summary = reached.pop(key)
            assert summary["label"] == detail["label"]
            assert int(summary["size"]) == size
            for method in field.orders:
                count = sum(visit[method + "_visited"] == "True" for visit in visits)
                assert int(summary[method + "_count"]) == count
                assert (summary[method + "_hit"] == "True") == (count >= threshold)
        assert not members
        labels = Counter(section.labels)
        targets = labels["TLS_SFL"] + labels["TLS_immature"]
        assert sum(int(row["size"]) for row in metadata) == targets
        assert len(assigned) == field.targets.eligible.bit_count()
    assert not reached
    assert excluded_total == sum(
        item.size for f in study.reviews for item in f.targets.excluded
    )


def test_primary_patch_decisions_on_measured_grid(root: Path, study: Study) -> None:
    log = defaultdict(list)
    with (root / "observations" / "decisions.tsv").open() as source:
        for record in csv.DictReader(source, delimiter="\t"):
            key = (int(record["section"]), record["method"])
            log[key].append(record)
    late_acceptances = 0
    overlapping = 0
    for field in study.reviews:
        coords = [spot.grid for spot in field.scores.section.spots]
        neighbors = physical_neighbors(coords)
        budget = math.floor(study.protocol.primary * len(coords) / 100)
        for method in ("lineage", "trio"):
            order = field.orders[method]
            reviewed = set()
            past_rejection = False
            for rank, row in enumerate(log.pop((field.number, method)), 1):
                assert int(row["rank"]) == rank
                index = int(row["center"])
                assert order.centers[rank - 1] == index
                assert int(row["percent"]) == study.protocol.primary
                assert float(row["score"]) == pytest.approx(order.means[index])
                patch = neighbors[index]
                assert len(patch) == int(row["patch_size"])
                overlap = patch.intersection(reviewed)
                assert int(row["new_spots"]) == len(patch) - len(overlap)
                overlapping += int(bool(overlap))
                candidate = reviewed.union(patch)
                if len(candidate) <= budget:
                    assert row["accepted"] == "True"
                    late_acceptances += int(past_rejection and candidate != reviewed)
                    reviewed = candidate
                else:
                    assert row["accepted"] == "False"
                    past_rejection = True
                assert int(row["inspected"]) == len(reviewed)
            selected = field.selections[method, study.protocol.primary]
            assert reviewed == {i for i in range(len(coords)) if selected.mask >> i & 1}
            assert len(reviewed) <= budget
    assert not log
    assert overlapping > 0
    assert late_acceptances > 0


def test_shared_permutations_on_original_coordinates(study: Study) -> None:
    for field in study.reviews:
        section = field.scores.section
        patches = physical_neighbors([s.grid for s in section.spots])
        labels = section.labels
        regions = []
        annotated = {
            i for i, label in enumerate(labels) if label in {"TLS_SFL", "TLS_immature"}
        }
        while annotated:
            start = annotated.pop()
            component = {start}
            queue = [start]
            while queue:
                around = patches[queue.pop()] & annotated
                adjacent = {j for j in around if labels[j] == labels[start]}
                component.update(adjacent)
                annotated.difference_update(adjacent)
                queue.extend(adjacent)
            if len(component) >= study.protocol.minimum_region:
                regions.append((labels[start], component))
        eligible = set().union(*(group for _, group in regions))
        trials = field.permutations
        order_rng = np.random.Generator(np.random.PCG64(study.protocol.seed + field.number))
        for draw in range(study.protocol.permutations):
            order = order_rng.permutation(len(patches)).tolist()
            for percentage in study.protocol.percentages:
                cap = math.floor(len(patches) * percentage / 100)
                seen = set()
                for index in order:
                    if len(seen) == cap:
                        break
                    new = patches[index].difference(seen)
                    if len(seen) + len(new) <= cap:
                        seen.update(new)
                hits = Counter()
                for label, component in regions:
                    if len(component.intersection(seen)) >= math.ceil(len(component) / 2):
                        hits[label] += 1
                observed = trials[percentage][draw]
                assert observed.inspected == len(seen)
                assert observed.eligible_spots == len(eligible)
                assert observed.target_spots == len(seen.intersection(eligible))
                assert observed.sfl_hits == hits["TLS_SFL"]
                assert observed.immature_hits == hits["TLS_immature"]
        for outcome in field.outcomes:
            if outcome.method != "random":
                continue
            sequence = trials[outcome.percentage]
            assert outcome.replicates == len(sequence) == study.protocol.permutations
            recalls = [(c.sfl_hits + c.immature_hits) / len(regions) for c in sequence]
            precision = [c.target_spots / c.inspected for c in sequence]
            assert outcome.values["region_recall"] == pytest.approx(mean(recalls))
            assert outcome.values["precision"] == pytest.approx(mean(precision))
