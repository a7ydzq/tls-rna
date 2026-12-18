import math
from pathlib import Path
from statistics import fmean, stdev

import numpy as np
import pytest
import torch

from follicle_review.control import (
    control_batch,
    fit_control,
    initialize,
    read_plan,
    restore,
)
from follicle_review.study import Study


def scalar_loss(
    left: list[list[float]], right: list[list[float]], weights: list[float]
) -> float:
    losses = []
    for a in left:
        for b in right:
            score = sum(w * (u - v) for u, v, w in zip(a, b, weights, strict=True))
            losses.append(math.log1p(math.exp(-score)))
    return fmean(losses)


def numerical_gradient(
    left: list[list[float]], right: list[list[float]], point: list[float]
) -> list[float]:
    result = []
    step = 1e-5
    for i in range(len(point)):
        plus, minus = point.copy(), point.copy()
        plus[i] += step
        minus[i] -= step
        result.append(
            (scalar_loss(left, right, plus) - scalar_loss(left, right, minus)) / (2 * step)
        )
    return result


def test_updates_match_finite_differences(study: Study, tmp_path: Path) -> None:
    batch = control_batch(study.profiles[0].scores)
    settings = read_plan()
    state = initialize(settings, batch)
    point = [0.0, 0.0]
    velocity = [0.0, 0.0]
    left, right = batch.sfl.tolist(), batch.immature.tolist()
    snapshot = tmp_path / "stage.pt"
    for i in range(2):
        loss = scalar_loss(left, right, point)
        grad = numerical_gradient(left, right, point)
        for j in range(2):
            velocity[j] = settings.momentum * velocity[j] + grad[j]
            point[j] -= settings.learning_rate * velocity[j]
        stats = state.update(batch)
        assert stats["step"] == i + 1
        assert stats["before"] == pytest.approx(loss)
        np.testing.assert_allclose(stats["gradient"], grad, rtol=1e-8)
        np.testing.assert_allclose(stats["coefficients"], point, rtol=1e-8)
        assert stats["after"] == pytest.approx(scalar_loss(left, right, point))
        assert stats["change"] > 0
        state.save(snapshot)
        state = restore(snapshot, batch)
        assert state.plan == settings
        assert state.iteration == i + 1
        assert state.evaluate(batch) < loss


def test_restored_momentum_on_renal_section(study: Study, tmp_path: Path) -> None:
    plan = read_plan()
    batch = control_batch(study.profiles[0].scores)
    continuous = initialize(plan, batch)
    continuous.update(batch)
    path = tmp_path / "run.pt"
    continuous.save(path)
    before = torch.random.get_rng_state()
    continuous.update(batch)
    resumed = restore(path, batch)
    after = torch.random.get_rng_state()
    resumed.update(batch)
    assert torch.equal(before, after)
    torch.testing.assert_close(
        continuous.model.coefficients, resumed.model.coefficients, atol=0, rtol=0
    )
    a = continuous.optimizer.state_dict()["state"][0]["momentum_buffer"]
    b = resumed.optimizer.state_dict()["state"][0]["momentum_buffer"]
    assert torch.equal(a, b)
    assert resumed.evaluate(batch) == continuous.evaluate(batch)


def test_gradient_on_renal_counts(study: Study, tmp_path: Path) -> None:
    scores = study.profiles[0].scores
    labels = scores.section.labels
    ids = [
        i for tag in ("TLS_SFL", "TLS_immature") for i, name in enumerate(labels) if name == tag
    ]
    b = [float(scores.values["lineage"][i]) for i in ids]
    d = [math.log10(1 + int(scores.counts.depth[i])) for i in ids]
    expected = [
        [(v - fmean(g)) / stdev(g) for v, g in ((x, b), (y, d))]
        for x, y in zip(b, d, strict=True)
    ]
    n = labels.count("TLS_SFL")
    real = control_batch(scores)
    np.testing.assert_allclose(real.sfl.numpy(), expected[:n], atol=1e-13)
    np.testing.assert_allclose(real.immature.numpy(), expected[n:], atol=1e-13)
    plan = read_plan()
    path = tmp_path / "control.pt"
    output = fit_control(scores, plan, path)
    assert output["cross_label_pairs"] == n * (len(ids) - n)
    assert output["shape"] == [n, len(ids) - n]
    rows = output["updates"]
    assert len(rows) == plan.steps == 2
    current = [0.0, 0.0]
    for row in rows:
        manual = numerical_gradient(expected[:n], expected[n:], current)
        np.testing.assert_allclose(row["gradient"], manual, atol=1e-9)
        previous = scalar_loss(expected[:n], expected[n:], current)
        current = row["coefficients"]
        assert row["before"] == pytest.approx(previous)
        assert row["after"] < row["before"]
    restored = restore(path, real)
    final = scalar_loss(expected[:n], expected[n:], current)
    assert restored.evaluate(real) == pytest.approx(final)
    assert output["loss_after_reload"] == pytest.approx(final)
    assert final < math.log(2)
