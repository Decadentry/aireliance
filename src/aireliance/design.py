"""Sample size and pilot-planning tools for reader-level comparisons.

Functions here work on reader-level summary values (one number per
participant, e.g. agreement with AI), which is the unit of randomisation in a
two-arm reader trial such as Ramezanzade et al. (Int Endod J 2026).
"""

from __future__ import annotations

import math
import numbers

import numpy as np
from scipy import optimize, stats


def _check_pos(**kw: float) -> None:
    for k, v in kw.items():
        if not (isinstance(v, numbers.Real) and math.isfinite(float(v)) and v > 0):
            raise ValueError(f"{k} must be a positive finite number")


def _check_ap(alpha: float, power: float) -> None:
    if not 0 < power < 1:
        raise ValueError("power must be in (0, 1)")
    if not 0 < alpha <= 0.5:
        raise ValueError("alpha must be in (0, 0.5]")


def n_per_group_normal(d: float, alpha: float = 0.05, power: float = 0.80) -> float:
    """Normal-approximation n per group for a two-sided two-sample test
    (may be below 2 for very large effects; use n_per_group_t for planning)."""
    _check_pos(d=abs(d) if d else 0.0, alpha=alpha, power=power)
    _check_ap(alpha, power)
    za = stats.norm.ppf(1 - alpha / 2)
    zb = stats.norm.ppf(power)
    return float(2 * (za + zb) ** 2 / d**2)


def power_t(d: float, n: float, alpha: float = 0.05, directional: bool = False) -> float:
    """Exact power of the two-sided pooled two-sample t-test, n per group.

    With ``directional=True`` only rejections in the direction of a positive
    effect count (the probability of a significant result favouring arm 1)."""
    if n < 2:
        raise ValueError("n must be >= 2")
    df = 2 * n - 2
    nc = d * math.sqrt(n / 2)
    tcrit = stats.t.ppf(1 - alpha / 2, df)
    if directional:
        pw = float(stats.nct.sf(tcrit, df, nc))
        if not math.isfinite(pw):
            pw = float(stats.norm.sf(stats.norm.ppf(1 - alpha / 2) - nc))
        return min(max(pw, 0.0), 1.0)
    pw = float(stats.nct.sf(tcrit, df, nc) + stats.nct.cdf(-tcrit, df, nc))
    if not math.isfinite(pw):  # extreme non-centrality: fall back to the normal approximation
        z = stats.norm.ppf(1 - alpha / 2)
        pw = float(stats.norm.sf(z - abs(nc)) + stats.norm.cdf(-z - abs(nc)))
    return min(max(pw, 0.0), 1.0)


def n_per_group_t(d: float, alpha: float = 0.05, power: float = 0.80) -> float:
    """Exact (non-central t) n per group, as a real number (round up to use)."""
    _check_pos(d=abs(d) if d else 0.0, alpha=alpha, power=power)
    _check_ap(alpha, power)
    f = lambda n: power_t(abs(d), n, alpha) - power  # noqa: E731
    if f(2.0) >= 0:
        return 2.0
    hi = 4.0
    while f(hi) < 0:
        hi *= 2
        if hi > 1e9:
            raise ValueError("effect too small: n exceeds 1e9")
    return float(optimize.brentq(f, hi / 2 if hi > 4 else 2.0, hi))


def hedges_correction(n1: int, n2: int) -> float:
    """Small-sample correction factor J (Hedges g = J * d)."""
    df = n1 + n2 - 2
    return float(math.exp(math.lgamma(df / 2) - math.log(math.sqrt(df / 2)) - math.lgamma((df - 1) / 2)))


def d_confidence_interval(d: float, n1: int, n2: int, level: float = 0.95) -> tuple[float, float]:
    """Exact CI for a standardised difference d by inverting the non-central t
    distribution (a reported Hedges g is treated as d; the difference is small)."""
    if n1 < 2 or n2 < 2:
        raise ValueError("each group needs >= 2 participants")
    if not 0 < level < 1:
        raise ValueError("level must be in (0, 1)")
    if not math.isfinite(d):
        raise ValueError("d must be finite")
    df = n1 + n2 - 2
    scale = math.sqrt(n1 * n2 / (n1 + n2))
    t_obs = d * scale
    lo_q, hi_q = (1 + level) / 2, (1 - level) / 2

    def solve(q: float) -> float:
        g = lambda nc: stats.nct.cdf(t_obs, df, nc) - q  # noqa: E731
        w = 10.0 + 2.0 * abs(t_obs)
        for _ in range(8):
            lo, hi = t_obs - w, t_obs + w
            glo, ghi = g(lo), g(hi)
            if math.isfinite(glo) and math.isfinite(ghi) and glo * ghi < 0:
                return optimize.brentq(g, lo, hi)
            w *= 2
        raise ValueError("could not compute the CI (effect or sample too extreme)")

    return float(solve(lo_q) / scale), float(solve(hi_q) / scale)


def sd_from_ci(mean: float, lower: float, upper: float, n: int, dist: str = "t") -> float:
    """Back-calculate a group SD from a reported CI of the mean."""
    if n < 2:
        raise ValueError("n must be >= 2")
    if dist not in ("t", "z"):
        raise ValueError("dist must be 't' or 'z'")
    if not lower <= mean <= upper:
        raise ValueError("mean must lie inside the CI")
    q = stats.t.ppf(0.975, n - 1) if dist == "t" else stats.norm.ppf(0.975)
    return float((upper - lower) / 2 / q * math.sqrt(n))


def welch_from_summary(m1: float, s1: float, n1: int, m2: float, s2: float, n2: int) -> dict[str, float]:
    """Welch t-test and standardised effects from summary statistics."""
    if n1 < 2 or n2 < 2 or s1 <= 0 or s2 <= 0:
        raise ValueError("need n >= 2 and SD > 0 in both groups")
    se2 = s1**2 / n1 + s2**2 / n2
    t = (m1 - m2) / math.sqrt(se2)
    df = se2**2 / ((s1**2 / n1) ** 2 / (n1 - 1) + (s2**2 / n2) ** 2 / (n2 - 1))
    sp = math.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
    d = (m1 - m2) / sp
    return {
        "t": float(t),
        "df": float(df),
        "p_two_sided": float(2 * stats.t.sf(abs(t), df)),
        "pooled_sd": float(sp),
        "cohen_d": float(d),
        "hedges_g": float(d * hedges_correction(n1, n2)),
    }


def assurance(d_hat: float, n1_pilot: int, n2_pilot: int, n_trial: float, alpha: float = 0.05) -> float:
    """Assurance: probability that a trial with ``n_trial`` per group gives a
    significant result in the direction of a positive effect, averaging power
    over d ~ Normal(d_hat, se(d_hat)) from the pilot (O'Hagan, Stevens &
    Campbell 2005). Integrated by Gauss-Hermite."""
    if n1_pilot < 2 or n2_pilot < 2 or n_trial < 2:
        raise ValueError("pilot arms and trial arms need >= 2 participants")
    se = math.sqrt((n1_pilot + n2_pilot) / (n1_pilot * n2_pilot) + d_hat**2 / (2 * (n1_pilot + n2_pilot)))
    x, w = np.polynomial.hermite_e.hermegauss(80)
    ds = d_hat + se * x
    pw = np.array([power_t(float(v), n_trial, alpha, directional=True) for v in ds])
    return float(np.sum(w * pw) / np.sum(w))


def pilot_planning_simulation(
    true_d: float,
    n_pilot: int = 9,
    alpha: float = 0.05,
    power: float = 0.80,
    reps: int = 20000,
    n_cap: int = 1000,
    seed: int = 0,
) -> dict[str, float]:
    """Simulate planning a trial from a pilot's observed Hedges g.

    For each simulated pilot (n_pilot per arm, true effect ``true_d``) the
    planned n per group is ceil(n_per_group_t(g)); pilots with g <= 0 lead to
    no trial. Returns the distribution of planned n and the achieved power
    (under ``true_d``) of the planned trials.
    """
    if not true_d > 0:
        raise ValueError("true_d must be > 0")
    if n_pilot < 2 or reps < 1:
        raise ValueError("n_pilot must be >= 2 and reps >= 1")
    rng = np.random.default_rng(seed)
    x = rng.normal(true_d, 1.0, size=(reps, n_pilot))
    y = rng.normal(0.0, 1.0, size=(reps, n_pilot))
    sp = np.sqrt((x.var(axis=1, ddof=1) + y.var(axis=1, ddof=1)) / 2)
    g = (x.mean(axis=1) - y.mean(axis=1)) / sp * hedges_correction(n_pilot, n_pilot)
    target = n_per_group_t(true_d, alpha, power)
    planned, achieved = [], []
    for gi in g:
        if gi <= 0:
            continue
        n = min(math.ceil(n_per_group_t(gi, alpha, power)), n_cap) if gi > 0.05 else n_cap
        planned.append(n)
        achieved.append(power_t(true_d, n, alpha))
    planned_a = np.array(planned)
    achieved_a = np.array(achieved)
    return {
        "true_d": true_d,
        "n_pilot_per_arm": n_pilot,
        "correct_n_per_group": float(math.ceil(target)),
        "share_pilots_g_le_0": float(np.mean(g <= 0)),
        "planned_n_median": float(np.median(planned_a)),
        "planned_n_q25": float(np.quantile(planned_a, 0.25)),
        "planned_n_q75": float(np.quantile(planned_a, 0.75)),
        "share_underpowered_lt_0_8": float(np.mean(achieved_a < power)),
        "achieved_power_median": float(np.median(achieved_a)),
        "achieved_power_mean": float(np.mean(achieved_a)),
    }
