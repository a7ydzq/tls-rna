import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

import pytest

from follicle_review.comparison import comparison
from follicle_review.reconciliation import reconcile
from follicle_review.section_totals import (
    composition,
    estimates,
    influence,
    outcome_grid,
    random_diagnostics,
)
from follicle_review.study import Study, write_study


@pytest.fixture(scope="module")
def detailed(study: Study, tmp_path_factory: pytest.TempPathFactory) -> Path:
    location = tmp_path_factory.mktemp("report")
    write_study(study, location, True, False)
    return location


def test_recomputed_files_agree_with_observed(root: Path, detailed: Path) -> None:
    base = root / "observations"
    summary = json.loads((base / "results.json").read_text())
    for name, entry in summary.items():
        observed = base / name
        assert observed.stat().st_size == entry["bytes"]
        assert hashlib.sha256(observed.read_bytes()).hexdigest() == entry["sha256"]
        if name.endswith(".png"):
            assert observed.read_bytes().startswith(b"\x89PNG")
        else:
            assert observed.read_bytes() == (detailed / name).read_bytes(), name


def test_read_only_comparison(root: Path, detailed: Path, tmp_path: Path) -> None:
    references = json.loads((root / "printed_values.json").read_text())
    expected = sum(len(x) for spec in references.values() for x in spec["data"].values())
    target = tmp_path / "comparison.tsv"
    result = comparison(root, detailed, target)
    assert result["cells"] == expected
    assert result["differences"] == 0
    with target.open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    assert len(rows) == expected
    assert {row["status"] for row in rows} == {"PASS"}
    for row in rows:
        if row["printed"] == "NE":
            assert row["observed"] == "NE"
        else:
            error = abs(float(row["printed"]) - float(row["observed"]))
            assert error <= float(row["tolerance"]) + 1e-15
    with pytest.raises(ValueError):
        comparison(root, detailed, detailed / "table2.tsv")


def test_reconciliation_covers_every_visit(detailed: Path, study: Study) -> None:
    totals = reconcile(detailed)
    assert totals["pairs"] == sum(len(p.matching.accepted) for p in study.profiles)
    assert totals["tissue"] == sum(v.lattice.size for v in study.reviews)
    assert totals["permutation_budget_evaluations"] == 5 * 3 * 500
    assert totals["section_budget_methods"] == 5 * 3 * 11
    entries = sum(
        len(s.decisions) for field in study.reviews for s in field.selections.values()
    )
    assert totals["decisions"] == entries
    with pytest.raises(FileExistsError):
        write_study(study, detailed, False, False)


def test_weighting_requires_complete_sections(study: Study) -> None:
    groups = outcome_grid(study.reviews, study.protocol)
    for row in estimates(groups):
        if row["method"] == "random":
            continue
        counts = [v.coverage(row["method"], row["percent"]) for v in study.reviews]
        assert row["macro_regions"] == pytest.approx(mean(v.hits / v.regions for v in counts))
        pooled = sum(v.hits for v in counts) / sum(v.regions for v in counts)
        assert row["pooled_regions"] == pytest.approx(pooled)
        positives = sum(v.target_spots for v in counts)
        assert row["pooled_precision"] == pytest.approx(
            positives / sum(v.inspected for v in counts)
        )
        assert row["macro_spots"] == pytest.approx(
            mean(v.target_spots / v.eligible_spots for v in counts)
        )


def test_omission_and_composition(study: Study) -> None:
    omitted = {row["omitted"]: row for row in influence(study.reviews, 10)}
    assert omitted["P-3"]["difference"] == 0
    assert omitted["none"]["difference"] == pytest.approx(3 / 9 / 5)
    for key in ("P-1", "P-8", "P-14", "P-16"):
        assert omitted[key]["difference"] == pytest.approx(3 / 9 / 4)
    contrasts = {entry["section"]: entry for entry in composition(study.reviews, 10)}
    assert contrasts[14]["sfl_share"] == pytest.approx(3 / 17)
    assert contrasts[14]["sfl_share_lineage"] == 0.5
    assert contrasts[8]["spot_difference"] == -11
    assert contrasts[8]["region_difference"] == 0
    assert sum(r["spot_difference"] for r in contrasts.values()) == -2
    assert sum(r["region_difference"] for r in contrasts.values()) == 3


def test_random_sampling_dispersion(study: Study) -> None:
    for item in random_diagnostics(study.reviews):
        field = next(f for f in study.reviews if f.number == item["section"])
        seq = field.permutations[item["percent"]]
        values = [getattr(c, item["metric"]) for c in seq]
        mu = sum(values) / len(seq)
        ss = sum((v - mu) ** 2 for v in values)
        assert item["mean"] == pytest.approx(mu)
        assert item["sd_between_permutations"] == pytest.approx((ss / (len(seq) - 1)) ** 0.5)
        assert item["monte_carlo_se"] == pytest.approx(
            (ss / (len(seq) * (len(seq) - 1))) ** 0.5
        )


def test_percentage_and_setting_adjustments_are_visible(root: Path) -> None:
    settings = json.loads((root / "observations" / "settings.json").read_text())
    assert settings["primary"] == 10
    assert settings["percentages"] == [5, 10, 20]
    assert settings["defaults"]["random_budget_order"] == "shared"
    assert settings["defaults"]["variance"] == "degrees_of_freedom"
    assert settings["defaults"]["interval_level"] == 0.95
    assert settings["defaults"]["broad"] != settings["defaults"]["specific"]
