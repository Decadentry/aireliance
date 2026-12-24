"""Simulation of two-arm reader trials (readers randomised, all read the same cases).

Generative model
----------------
* ``n_cases`` cases; the AI is correct on a fixed fraction ``ai_accuracy``.
* Each reader i has following propensities on the logit scale
  ``logit r_correct_ij = mu_c[arm] + u_i + w_j`` (AI correct on case j) and
  ``logit r_wrong_ij = mu_w[arm] + v_i + w_j`` (AI wrong) with
  ``(u_i, v_i) ~ N(0, sd_reader^2)`` and correlation ``rho``.
* The intercepts mu are solved so that the *population-average* following
  rates equal the requested ``r_correct`` / ``r_wrong`` (control arm) and
  ``r_correct_2`` / ``r_wrong_2`` (second arm). Requested rates are therefore
  directly comparable with reader-level means reported in a paper.
* Each case j has a difficulty effect ``w_j ~ N(0, sd_case^2)`` added to the
  logit of the reader's propensity for that case.
* A reader's decision agrees with the AI with that probability; the decision
  is correct when it agrees with a correct AI or overrides a wrong AI.

Analysis: Welch t-test on reader-level agreement and on reader-level accuracy
(the unit of randomisation is the reader).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, special, stats


@dataclass(frozen=True)
class TrialDesign:
    n_per_arm: int = 31
    n_cases: int = 292
    ai_accuracy: float = 0.78
    r_correct: float = 0.78
    r_wrong: float = 0.68
    r_correct_2: float | None = None
    r_wrong_2: float | None = None
    sd_reader: float = 0.5
    rho: float = 0.5
    sd_case: float = 1.0

    def validate(self) -> None:
        if self.n_per_arm < 2:
            raise ValueError("n_per_arm must be >= 2")
        if self.n_cases < 2:
            raise ValueError("n_cases must be >= 2")
        for name in ("ai_accuracy", "r_correct", "r_wrong", "r_correct_2", "r_wrong_2"):
            v = getattr(self, name)
            if v is None and name.endswith("_2"):
                continue
            if v is None or not 0.0 < v < 1.0:
                raise ValueError(f"{name} must be strictly between 0 and 1")
        if not (np.isfinite(self.sd_reader) and np.isfinite(self.sd_case)) or self.sd_reader < 0 or self.sd_case < 0:
            raise ValueError("standard deviations must be >= 0")
        if self.sd_reader > 10 or self.sd_case > 10:
            raise ValueError("standard deviations above 10 (logit scale) are not supported")
        if not -1.0 <= self.rho <= 1.0:
            raise ValueError("rho must be in [-1, 1]")


_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(60)


def logit_for_marginal(p: float, sd: float) -> float:
    """Intercept mu with E[expit(mu + Z * sd)] = p for Z ~ N(0, 1)."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be strictly between 0 and 1")
    if sd <= 0:
        return float(np.log(p / (1 - p)))
    w = _GH_W / _GH_W.sum()
    f = lambda mu: float(np.sum(w * special.expit(mu + sd * _GH_X))) - p  # noqa: E731
    b = 40.0 + 10.0 * sd
    if f(-b) * f(b) >= 0:
        raise ValueError("could not calibrate the intercept (rate too extreme for this SD)")
    return float(optimize.brentq(f, -b, b))


def simulate_trial(design: TrialDesign, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Return reader-level agreement and accuracy for both arms."""
    design.validate()
    n_ok = int(round(design.ai_accuracy * design.n_cases))
    n_ok = min(max(n_ok, 1), design.n_cases - 1)
    ai_ok = np.zeros(design.n_cases, dtype=bool)
    ai_ok[:n_ok] = True
    w = rng.normal(0.0, design.sd_case, design.n_cases)
    cov = design.sd_reader**2 * np.array([[1.0, design.rho], [design.rho, 1.0]])
    sd_tot = float(np.hypot(design.sd_reader, design.sd_case))
    rates = {
        0: (design.r_correct, design.r_wrong),
        1: (design.r_correct_2 if design.r_correct_2 is not None else design.r_correct,
            design.r_wrong_2 if design.r_wrong_2 is not None else design.r_wrong),
    }
    out: dict[str, np.ndarray] = {}
    for arm in (0, 1):
        uv = rng.multivariate_normal([0.0, 0.0], cov, size=design.n_per_arm)
        lc = logit_for_marginal(rates[arm][0], sd_tot) + uv[:, :1]
        lw = logit_for_marginal(rates[arm][1], sd_tot) + uv[:, 1:]
        logit = np.where(ai_ok[None, :], lc, lw) + w[None, :]
        follow = rng.random(logit.shape) < special.expit(logit)
        correct = np.where(ai_ok[None, :], follow, ~follow)
        out[f"agreement_{arm}"] = follow.mean(axis=1)
        out[f"accuracy_{arm}"] = correct.mean(axis=1)
    return out


def power(design: TrialDesign, reps: int = 1000, alpha: float = 0.05, seed: int = 0) -> dict[str, float]:
    """Monte Carlo power (Welch t-test) for agreement and accuracy."""
    if reps < 1:
        raise ValueError("reps must be >= 1")
    if not 0 < alpha <= 0.5:
        raise ValueError("alpha must be in (0, 0.5]")
    rng = np.random.default_rng(seed)
    rej_ag = rej_ac = 0
    d_ag, d_ac = [], []
    for _ in range(reps):
        r = simulate_trial(design, rng)
        p_ag = stats.ttest_ind(r["agreement_1"], r["agreement_0"], equal_var=False).pvalue
        p_ac = stats.ttest_ind(r["accuracy_1"], r["accuracy_0"], equal_var=False).pvalue
        rej_ag += bool(p_ag < alpha)
        rej_ac += bool(p_ac < alpha)
        d_ag.append(r["agreement_1"].mean() - r["agreement_0"].mean())
        d_ac.append(r["accuracy_1"].mean() - r["accuracy_0"].mean())
    mcse = lambda p: float(np.sqrt(p * (1 - p) / reps))  # noqa: E731
    pa, pc = rej_ag / reps, rej_ac / reps
    return {
        "reps": reps,
        "power_agreement": pa,
        "mcse_agreement": mcse(pa),
        "power_accuracy": pc,
        "mcse_accuracy": mcse(pc),
        "mean_diff_agreement": float(np.mean(d_ag)),
        "mean_diff_accuracy": float(np.mean(d_ac)),
    }
