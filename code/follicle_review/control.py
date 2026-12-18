import hashlib
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as functional

from .counts import Scores
from .protocol import IMM, SFL, settings
from .storage import atomic_path


@dataclass(frozen=True)
class ControlPlan:
    seed: int
    steps: int
    learning_rate: float
    momentum: float
    section: int

    def __post_init__(self) -> None:
        if not 0 <= self.seed < 2**32 or self.steps < 1:
            raise ValueError("Invalid training control schedule")
        if not 0 <= self.momentum < 1 or not 0 < self.learning_rate < math.inf:
            raise ValueError("Invalid optimizer settings")
        if self.section < 1:
            raise ValueError("Invalid section number")


def read_plan(overrides: tuple[str, ...] = ()) -> ControlPlan:
    return ControlPlan(**settings("control.yaml", overrides)["engineering_defaults"])


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass(frozen=True)
class Batch:
    sfl: Tensor
    immature: Tensor
    fingerprint: str

    @property
    def pairs(self) -> int:
        return len(self.sfl) * len(self.immature)


def control_batch(scores: Scores) -> Batch:
    a = list(scores.section.indices(SFL))
    b = list(scores.section.indices(IMM))
    if not a or not b:
        raise ValueError("Two label groups required")
    ordered = np.column_stack((scores.values["lineage"], scores.log_depth))[a + b]
    inputs = torch.tensor(ordered, dtype=torch.float64)
    center = inputs.mean(dim=0)
    spread = inputs.std(dim=0, correction=1)
    scaled = (inputs - center) / torch.where(spread > 0, spread, torch.ones_like(spread))
    signature = hashlib.sha256(ordered.tobytes())
    signature.update(str((len(a), len(b), scores.section.sample.number)).encode())
    return Batch(scaled[: len(a)], scaled[len(a) :], signature.hexdigest())


class PairScore(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.coefficients = nn.Parameter(torch.zeros(2, dtype=torch.float64))

    def forward(self, sfl: Tensor, immature: Tensor) -> Tensor:
        left = sfl.mv(self.coefficients)
        right = immature.mv(self.coefficients)
        return left[:, None] - right[None, :]


def pair_loss(margins: Tensor) -> Tensor:
    if margins.ndim != 2 or not margins.numel():
        raise ValueError("Expected a nonempty matrix of cross-label margins")
    return functional.softplus(-margins).mean()


@dataclass
class State:
    model: PairScore
    optimizer: torch.optim.SGD
    plan: ControlPlan
    iteration: int
    signature: str

    def objective(self, batch: Batch) -> Tensor:
        if batch.fingerprint != self.signature:
            raise ValueError("Changed training batch")
        margins = self.model(batch.sfl, batch.immature)
        if margins.shape != (len(batch.sfl), len(batch.immature)):
            raise ValueError("Cross-label score shape mismatch")
        return pair_loss(margins)

    def evaluate(self, batch: Batch) -> float:
        with torch.no_grad():
            return float(self.objective(batch))

    def update(self, batch: Batch) -> dict[str, object]:
        self.optimizer.zero_grad(set_to_none=True)
        before = self.model.coefficients.detach().clone()
        loss = self.objective(batch)
        if not torch.isfinite(loss):
            raise ArithmeticError("Non-finite control objective")
        torch.autograd.backward([loss])
        gradient = self.model.coefficients.grad
        if gradient is None or not torch.isfinite(gradient).all():
            raise ArithmeticError("Missing or non-finite gradient")
        self.optimizer.step()
        self.iteration += 1
        weights = self.model.coefficients.detach()
        return {
            "step": self.iteration,
            "before": float(loss.detach()),
            "after": self.evaluate(batch),
            "gradient": gradient.tolist(),
            "coefficients": weights.tolist(),
            "change": float(torch.linalg.vector_norm(weights - before)),
        }

    def save(self, target: Path) -> None:
        with atomic_path(target) as temporary:
            torch.save(
                {
                    "plan": asdict(self.plan),
                    "step": self.iteration,
                    "batch_sha256": self.signature,
                    "seed": self.plan.seed,
                    "model": self.model.state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                    "rng": torch.random.get_rng_state(),
                },
                temporary,
            )


def initialize(plan: ControlPlan, batch: Batch) -> State:
    set_seed(plan.seed)
    model = PairScore()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=plan.learning_rate, momentum=plan.momentum
    )
    return State(model, optimizer, plan, 0, batch.fingerprint)


def restore(path: Path, batch: Batch) -> State:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["batch_sha256"] != batch.fingerprint:
        raise ValueError("Stored control refers to a different batch")
    plan = ControlPlan(**payload["plan"])
    if plan.seed != payload["seed"] or payload["step"] < 0:
        raise ValueError("Invalid saved training state")
    state = initialize(plan, batch)
    state.model.load_state_dict(payload["model"], strict=True)
    state.optimizer.load_state_dict(payload["optimizer"])
    torch.random.set_rng_state(payload["rng"])
    state.iteration = payload["step"]
    return state


def fit_control(scores: Scores, plan: ControlPlan, target: Path) -> dict[str, object]:
    if scores.section.sample.number != plan.section:
        raise ValueError("Unexpected control section")
    batch = control_batch(scores)
    state = initialize(plan, batch)
    history = []
    for _ in range(plan.steps):
        history.append(state.update(batch))
        state.save(target)
        previous = state.model.coefficients.detach().clone()
        state = restore(target, batch)
        if not torch.equal(previous, state.model.coefficients):
            raise ArithmeticError("Weights changed on reload")
    return {
        "scope": "Engineering control only. Within-section ranking on the matching covariates.",
        "settings": asdict(plan),
        "features": ["lineage", "log_depth"],
        "batch_sha256": batch.fingerprint,
        "shape": [len(batch.sfl), len(batch.immature)],
        "cross_label_pairs": batch.pairs,
        "updates": history,
        "loss_after_reload": state.evaluate(batch),
    }
