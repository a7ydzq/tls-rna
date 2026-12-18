import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import median

import h5py
import numpy as np

from follicle_review.local_geo import import_files
from follicle_review.sources import MATURITY, SPATIAL, catalog
from follicle_review.study import Study


def test_all_filtered_matrices(study: Study, geo: Path) -> None:
    rows = {entry["sample"]: entry for entry in study.matrices}
    paths = sorted(geo.glob("GSM*_filtered_feature_bc_matrix.h5"))
    assert len(rows) == len(paths) == 43
    labeled_zero = 0
    for path in paths:
        sample = path.name.split("_")[0]
        row = rows[sample]
        assert row["matrix_bytes"] == path.stat().st_size
        with path.open("rb") as source:
            assert row["matrix_sha256"] == hashlib.file_digest(source, "sha256").hexdigest()
        with h5py.File(path, "r") as source:
            m = source["matrix"]
            raw = m["data"][:]
            offsets = m["indptr"][:].astype(np.int64)
            keys = m["barcodes"].asstr()[:].tolist()
            assert m["shape"][:].tolist() == [row["rna_features"], len(keys)]
            assert set(m["features/feature_type"][:]) == {b"Gene Expression"}
        depth = np.asarray([raw[i:j].sum(dtype=np.int64) for i, j in zip(offsets, offsets[1:])])
        assert int(depth.sum()) == row["umi_total"]
        assert median(depth.tolist()) == row["median_depth"]
        with gzip.open(next(geo.glob(sample + "_*positions*")), "rt") as stream:
            tissue = {fields[0] for fields in csv.reader(stream) if fields[1] == "1"}
        assert set(keys) == tissue and len(keys) == len(tissue)
        assert row["matrix_columns"] == row["shared_barcodes"] == len(keys)
        annotation = next(geo.glob(sample + "_*TLS_annotation*"), None)
        labels = {}
        if annotation is not None:
            with gzip.open(annotation, "rt") as stream:
                rows_in = csv.reader(stream)
                next(rows_in)
                labels = dict(rows_in)
        outside = set(labels) - set(keys)
        assert len(outside) == row["off_tissue_annotations"]
        if outside:
            assert sample == "GSM5924043"
            assert sorted(labels[k] for k in outside) == ["NO_TLS"] * 8 + ["TLS"]
        zeros = {keys[j] for j, d in enumerate(depth) if d == 0}
        assert len(zeros) == row["zero_depth"]
        if row["series"] == MATURITY:
            assert zeros == {k for k, v in labels.items() if v == ""}
            labeled_zero += len(zeros)
    assert labeled_zero == 99


def test_joint_overlap_and_h5_identity(study: Study, geo: Path) -> None:
    files = {p.name.split("_")[0]: p for p in geo.glob("*.h5")}
    count = 0
    for entry in study.overlap:
        if not entry["joint"]:
            assert not entry["by_matrix_sha256"]
            continue
        for number in entry["joint"].split(","):
            left = files[entry["sample"]]
            right = next(geo.glob(f"*_P_{number}_filtered_feature_bc_matrix.h5"))
            assert left.read_bytes() == right.read_bytes()
            count += 1
    assert count == study.audit["binary"]["removed_with_identical_matrix"] == 11
    assert study.audit["binary"]["digest_only_matches"] == 0


def test_untreated_and_tumor_roster(root: Path, geo: Path, study: Study) -> None:
    source = next(geo.glob("GSM8381648*.csv.gz"))
    primary = Counter()
    excluded = Counter()
    with gzip.open(source, "rt") as handle:
        reader = csv.reader(handle)
        fields = next(reader)
        origin = fields.index("TuorLN")
        for row in reader:
            specimen = row[0].rsplit("_", 1)[0]
            if row[origin] == "Tu":
                primary[specimen] += 1
            else:
                assert row[origin] == "LN"
                excluded[specimen] += 1
    assert not primary.keys() & excluded.keys()
    all_names = primary.keys() | excluded.keys()
    inventory = json.loads((root / "inputs.json").read_text())
    roster = inventory["prostate_specimens"]
    assert set(roster) == {"count", "sha256"}
    assert len(all_names) == roster["count"]
    fingerprint = hashlib.sha256()
    for index, name in enumerate(sorted(all_names)):
        if index:
            fingerprint.update(b"\n")
        fingerprint.update(name.encode("ascii"))
    assert fingerprint.hexdigest() == roster["sha256"]
    summary = study.audit["nuclei"]
    assert summary["registered_specimens"] == len(all_names)
    assert summary["primary_samples"] == len(primary)
    assert summary["excluded_samples"] == len(excluded)
    assert summary["nuclei"] == primary.total()
    assert summary["excluded_nuclei"] == excluded.total()
    assert summary["annotation_rows"] == primary.total() + excluded.total()
    untreated = {a["sample"] for a in inventory["assets"] if a["series"] == "GSE278936"}
    assert untreated == {row["sample"] for row in study.alignments}


def test_renal_file_roles_by_series(root: Path, study: Study) -> None:
    report = json.loads((root / "source_review.json").read_text())
    inventory = json.loads((root / "inputs.json").read_text())
    assets = inventory["assets"]
    by_name = {item["name"]: item for item in assets}
    assert len(by_name) == len(assets)
    assert report["registered_roles"] == Counter(item["role"] for item in assets)
    for item in report["series"]:
        code = item["accession"]
        subset = [a for a in assets if a["series"] == code]
        assert item["verified_sample_files"] == len(subset)
        assert item["selected"] == len({r["sample"] for r in subset})
        if not subset:
            assert code not in study.inputs
            continue
        received = study.inputs[code]
        assert received["files"] == len(subset)
        assert received["bytes"] == sum(r["size"] for r in subset)
        assert received["samples"] == item["selected"]
        fields = {row["sample"] for row in study.matrices if row["series"] == code}
        assert len(fields) == item["filtered_matrices"]
        assert fields == {a["sample"] for a in subset if a["role"] == "matrix"}


def test_local_import_of_spatial_files(geo: Path, root: Path, tmp_path: Path) -> None:
    registry = catalog(root)
    destination = tmp_path / "spatial"
    files = {path.name for path in geo.glob("*_TRNA_*")}
    received = import_files(registry, geo, destination, SPATIAL)
    assert received["individual"] == len(files)
    assert {f.name for f in destination.iterdir()} == files
    modified = {}
    for name in files:
        source = geo / name
        saved = destination / name
        assert saved.read_bytes() == source.read_bytes()
        modified[name] = saved.stat().st_mtime_ns
    reused = import_files(registry, geo, destination, SPATIAL)
    assert reused == {"present": len(files)}
    for name, stamp in modified.items():
        assert (destination / name).stat().st_mtime_ns == stamp


def test_label_availability_at_each_tissue_site(geo: Path, study: Study) -> None:
    sections = {s.sample.accession: s for s in study.cohort.all_sections}
    for entry in study.matrices:
        sample = entry["sample"]
        source = next(geo.glob(sample + "_*positions*"))
        with gzip.open(source, "rt") as stream:
            marked = {s[0]: int(s[1]) for s in csv.reader(stream)}
        annotation_path = next(geo.glob(sample + "_*TLS_annotation.csv.gz"), None)
        annotations = {}
        if annotation_path:
            with gzip.open(annotation_path, "rt") as stream:
                rows = csv.reader(stream)
                next(rows)
                for barcode, label in rows:
                    assert barcode in marked and barcode not in annotations
                    annotations[barcode] = label
        values = Counter(annotations.get(key) for key, flag in marked.items() if flag)
        assert values[None] == entry["missing_labels_in_matrix"]
        assert values[""] == entry["blank_labels_in_matrix"]
        assert values.total() - values[None] == entry["annotation_rows_in_matrix"]
        if sample in sections:
            section = sections[sample]
            assert Counter(section.labels) == values
            both = values["TLS_SFL"] > 0 and values["TLS_immature"] > 0
            assert both == entry["maturity_contrast"]
            assert (section in study.cohort.paired) == both
        else:
            assert not entry["maturity_contrast"]
