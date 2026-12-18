import csv
import gzip
import hashlib
from collections import Counter
from pathlib import Path

import pytest

from follicle_review.study import Study


def test_selection_from_all_annotation_files(geo: Path, study: Study) -> None:
    counts = Counter()
    paired = []
    single = []
    for file in sorted(geo.glob("*_P_*_TLS_annotation.csv.gz")):
        number = int(file.name.split("_")[2])
        with gzip.open(file, "rt") as stream:
            rows = csv.reader(stream)
            next(rows)
            labels = Counter(r[1] for r in rows)
        counts.update(labels)
        if labels["TLS_immature"]:
            if labels["TLS_SFL"]:
                paired.append(number)
            else:
                single.append(number)
    assert paired == [p.number for p in study.profiles]
    assert single == [s.sample.number for s in study.cohort.immature_only]
    assert counts["TLS_SFL"] == 246 and counts["TLS_immature"] == 1417
    assert counts[""] == 99 and counts.total() == 74274
    assert counts.total() - counts[""] == 74175
    selection = study.audit["maturity"]
    assert selection["all"]["tissue"] == 75358
    assert selection["selected"] == [1, 3, 8, 14, 16]
    assert selection["paired"]["immature"] == 377
    assert selection["immature_only"]["sections"] == 9
    assert selection["immature_only"]["immature"] == 1040
    assert selection["immature_fraction"] == pytest.approx(377 / 1417)


def test_two_part_overlap_keys(geo: Path, study: Study) -> None:
    sizes = {
        f.name.split("_")[0]: f.stat().st_size
        for f in geo.glob("*_filtered_feature_bc_matrix.h5")
    }
    primary = {}
    for f in sorted(geo.glob("*_P_*_tissue_positions_list.csv.gz")):
        key, _, section, *_ = f.name.split("_")
        blob = gzip.decompress(f.read_bytes())
        primary[int(section)] = (hashlib.sha256(blob).hexdigest(), sizes[key])
    matched = set()
    for item in study.overlap:
        key = item["sample"]
        file = next(geo.glob(f"{key}_*positions*"))
        raw = gzip.decompress(file.read_bytes())
        assert hashlib.sha256(raw).hexdigest() == item["positions_sha256"]
        pair = (item["positions_sha256"], sizes[key])
        joint = [n for n, entry in primary.items() if entry == pair]
        assert ",".join(map(str, joint)) == item["joint"]
        if joint:
            matched.add(key)
            assert not item["selected"]
    assert len(matched) == 11 and len(study.overlap) == 24
    assert study.audit["binary"]["retained"]["tissue"] == 37543
    assert study.audit["binary"]["paired_counterparts"] == [1, 3, 8, 14]


def test_binary_label_discrepancy(geo: Path, study: Study) -> None:
    tissue_total = 0
    all_labels = Counter()
    aligned = Counter()
    outside = Counter()
    gaps = 0
    for item in study.overlap:
        if not item["selected"]:
            continue
        prefix = item["sample"]
        with gzip.open(next(geo.glob(prefix + "*positions*")), "rt") as stream:
            flags = {r[0]: r[1] for r in csv.reader(stream)}
        with gzip.open(next(geo.glob(prefix + "*annotation*")), "rt") as stream:
            rows = csv.reader(stream)
            next(rows)
            annotations = dict(rows)
        tissue = {k for k, flag in flags.items() if flag == "1"}
        tissue_total += len(tissue)
        gaps += len(tissue - annotations.keys())
        for k, v in annotations.items():
            all_labels[v] += 1
            if k in tissue:
                aligned[v] += 1
            else:
                assert flags[k] == "0"
                outside[v] += 1
    assert all_labels == Counter({"TLS": 390, "NO_TLS": 18153, "": 1})
    assert aligned + outside == all_labels
    assert outside == Counter({"TLS": 1, "NO_TLS": 8})
    assert tissue_total == 19383 and gaps == 848
    report = study.audit["binary"]
    assert report["both"]["sections"] == 6
    assert report["both"]["no_row"] == gaps
    assert report["annotation_files"]["denominator"] == all_labels.total() - 1
    assert report["annotation_files"]["tissue_minus_rows"] == 839
    assert report["aligned"]["denominator"] == aligned.total() - 1
    assert report["aligned"]["prevalence"] == pytest.approx(389 / 18534)
    assert report["annotation_files"]["prevalence"] == pytest.approx(390 / 18543)
    low, high = report["annotation_files"]["spot_interval"]
    assert round(100 * low, 2) == 1.90
    assert round(100 * high, 2) == 2.32


def test_spatial_concordance_is_per_section(geo: Path, study: Study) -> None:
    total = 0
    for row in study.alignments:
        prefix = "*_TRNA_" + str(row["section"]) + "_"
        with gzip.open(next(geo.glob(prefix + "barcodes*")), "rt") as handle:
            barcodes = Counter(line.strip() for line in handle)
        with gzip.open(next(geo.glob(prefix + "tissue*")), "rt") as handle:
            positions = Counter(r[0] for r in csv.reader(handle) if r[1] == "1")
        assert barcodes == positions
        assert max(barcodes.values()) == 1
        assert row["shared"] == len(barcodes)
        total += len(barcodes)
    assert total == 41985
    assert study.audit["spatial"]["concordant_sections"] == 17
    assert study.audit["spatial"]["repeated"] == 0


def test_donor_strata(study: Study) -> None:
    groups = study.donor_rows
    total = sum(d["broad"] for d in groups)
    shares = [d["broad"] / total for d in groups]
    info = study.audit["nuclei"]
    assert sum(d["primary_samples"] for d in groups) == 27
    assert sum(d["nuclei"] for d in groups) == 194824
    assert info["excluded_samples"] == 11
    assert info["broad"] == total == 7400
    assert info["both"] == 3053
    assert sum(shares) == pytest.approx(1)
    assert sum(x * x for x in shares) * info["effective_donors"] == pytest.approx(1)
    assert info["largest_two"] == 7366
    assert info["concordance"] == pytest.approx(3053 / 7400)
