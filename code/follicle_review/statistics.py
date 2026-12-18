import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.stats import beta, norm, t

from .counts import Vector


def ratio(numerator: float, denominator: float) -> float | None:
    return float(numerator / denominator) if denominator else None


def require_vector(x: Vector) -> None:
    if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all():
        raise ValueError("A nonempty vector of finite values is required")


def standardize(x: Vector) -> Vector:
    require_vector(x)
    if x.size == 1 or x.max() == x.min():
        return np.zeros_like(x)
    return np.asarray((x - x.mean()) / x.std(ddof=1), dtype=np.float64)


def auroc(positive: Vector, negative: Vector) -> float:
    require_vector(positive)
    require_vector(negative)
    reference = np.sort(negative)
    wins = np.searchsorted(reference, positive, side="left")
    not_losses = np.searchsorted(reference, positive, side="right")
    return float((wins + not_losses).sum() / (2 * positive.size * negative.size))


@dataclass(frozen=True)
class Difference:
    left: float
    right: float
    raw: float
    pooled_sd: float | None
    smd: float | None


def difference(a: Vector, b: Vector, pooling: str) -> Difference:
    require_vector(a)
    require_vector(b)
    left, right = float(a.mean()), float(b.mean())
    delta = left - right
    if min(a.size, b.size) < 2:
        return Difference(left, right, delta, None, None)
    va = float(a.var(ddof=1)) if np.ptp(a) else 0.0
    vb = float(b.var(ddof=1)) if np.ptp(b) else 0.0
    if pooling == "degrees_of_freedom":
        variance = ((a.size - 1) * va + (b.size - 1) * vb) / (a.size + b.size - 2)
    elif pooling == "equal":
        variance = (va + vb) / 2
    else:
        raise ValueError("Unknown pooled variance definition")
    sd = math.sqrt(variance)
    return Difference(left, right, delta, sd, ratio(delta, sd))


def exact_interval(hits: int, trials: int, level: float) -> tuple[float, float]:
    if not 0 <= hits <= trials or not trials or not 0 < level < 1:
        raise ValueError("Invalid binomial interval arguments")
    tail = (1 - level) / 2
    lower = 0.0 if not hits else float(beta.ppf(tail, hits, trials - hits + 1))
    upper = 1.0 if hits == trials else float(beta.isf(tail, hits + 1, trials - hits))
    return lower, upper


def sign_floor(nonzero: int) -> float:
    if nonzero < 1:
        raise ValueError("At least one independent pair is required")
    return math.ldexp(1.0, 1 - nonzero)


def critical_r(n: int, alpha: float) -> float:
    if n < 4 or not 0 < alpha < 1:
        raise ValueError("Fisher approximation requires at least four observations")
    critical = float(t.isf(alpha / 2, df=n - 2))
    return critical / math.sqrt(critical**2 + n - 2)


def fisher_power(rho: float, n: int, critical: float) -> float:
    if not -1 < rho < 1 or not 0 < critical < 1 or n <= 3:
        raise ValueError("Invalid transformed correlation")
    shift = math.atanh(rho)
    limit = math.atanh(critical)
    scale = math.sqrt(n - 3)
    right = norm.sf((limit - shift) * scale)
    left = norm.cdf((-limit - shift) * scale)
    return float(right + left)


def detectable(n: int, alpha: float, power: float) -> float:
    threshold = critical_r(n, alpha)
    if not fisher_power(0, n, threshold) < power < 1:
        raise ValueError("Target power is outside the attainable interval")
    upper = math.nextafter(1.0, 0.0)
    return float(brentq(lambda r: fisher_power(r, n, threshold) - power, 0.0, upper))


def resolution(alpha: float, power: float) -> list[dict[str, float | int | None]]:
    return [
        {
            "independent_units": n,
            "sign_floor": sign_floor(n),
            "critical_r": critical_r(n, alpha) if 4 <= n <= 10 else None,
            "detectable_r": detectable(n, alpha, power) if 4 <= n <= 10 else None,
        }
        for n in range(2, 12)
    ]
