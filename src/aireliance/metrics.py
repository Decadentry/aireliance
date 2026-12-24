"""Reader-level metrics for human-AI reader studies.

All functions take binary arrays: ``human`` (the reader's final decision),
``ai`` (the AI's decision for the same case) and ``truth`` (the reference
standard). The central quantities are

* agreement with AI: P(human == ai)
* r_correct: P(human == ai | ai correct)   ("following a correct AI")
* r_wrong:   P(human == ai | ai wrong)     ("following a wrong AI")

With AI accuracy ``a`` the two exact identities

    agreement = a * r_correct + (1 - a) * r_wrong
    accuracy  = a * r_correct + (1 - a) * (1 - r_wrong)

hold for every reader. Agreement therefore rises whenever either following
rate rises, while accuracy rises only if a * d(r_correct) > (1 - a) * d(r_wrong):
extra following of a wrong AI subtracts exactly what it adds to agreement.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


def _as_binary(x: object, name: str) -> np.ndarray:
    arr = np.asarray(x)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if arr.size == 0:
        raise ValueError(f"{name} is empty")
    if arr.dtype == bool:
        return arr.astype(int)
    if not np.all(np.isin(arr, [0, 1])):
        raise ValueError(f"{name} must contain only 0/1 values")
    return arr.astype(int)


def _check(human: object, ai: object, truth: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h = _as_binary(human, "human")
    a = _as_binary(ai, "ai")
    t = _as_binary(truth, "truth")
    if not (h.size == a.size == t.size):
        raise ValueError("human, ai and truth must have the same length")
    return h, a, t


def _ratio(num: float, den: float) -> float:
    return float(num / den) if den > 0 else float("nan")


@dataclass(frozen=True)
class RelianceSummary:
    """Reliance metrics for one reader (or one pooled set of reads)."""

    n: int
    ai_accuracy: float
    agreement: float
    accuracy: float
    sensitivity: float
    specificity: float
    f1: float
    r_correct: float
    r_wrong: float
    over_reliance: float
    under_reliance: float
    discrimination: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def reliance_summary(human: object, ai: object, truth: object) -> RelianceSummary:
    """Compute agreement, accuracy and the reliance decomposition.

    ``over_reliance`` is P(follow | AI wrong) = r_wrong, ``under_reliance`` is
    P(override | AI correct) = 1 - r_correct and ``discrimination`` is
    r_correct - r_wrong (0 = following unrelated to whether the AI is right).
    """
    h, a, t = _check(human, ai, truth)
    ai_ok = a == t
    follow = h == a
    tp = int(np.sum((h == 1) & (t == 1)))
    fp = int(np.sum((h == 1) & (t == 0)))
    fn = int(np.sum((h == 0) & (t == 1)))
    tn = int(np.sum((h == 0) & (t == 0)))
    r_c = _ratio(np.sum(follow & ai_ok), np.sum(ai_ok))
    r_w = _ratio(np.sum(follow & ~ai_ok), np.sum(~ai_ok))
    return RelianceSummary(
        n=int(h.size),
        ai_accuracy=float(np.mean(ai_ok)),
        agreement=float(np.mean(follow)),
        accuracy=float(np.mean(h == t)),
        sensitivity=_ratio(tp, tp + fn),
        specificity=_ratio(tn, tn + fp),
        f1=_ratio(2 * tp, 2 * tp + fp + fn),
        r_correct=r_c,
        r_wrong=r_w,
        over_reliance=r_w,
        under_reliance=1.0 - r_c if not np.isnan(r_c) else float("nan"),
        discrimination=r_c - r_w,
    )


def identity_check(summary: RelianceSummary) -> dict[str, float]:
    """Return both sides of the agreement and accuracy identities."""
    a = summary.ai_accuracy
    agree = a * summary.r_correct + (1 - a) * summary.r_wrong
    acc = a * summary.r_correct + (1 - a) * (1 - summary.r_wrong)
    return {
        "agreement_observed": summary.agreement,
        "agreement_identity": float(agree),
        "accuracy_observed": summary.accuracy,
        "accuracy_identity": float(acc),
    }


def change_decomposition(before: RelianceSummary, after: RelianceSummary) -> dict[str, float]:
    """Split a change in agreement/accuracy into following-rate changes.

    Uses the AI accuracy of ``after`` for both. The identities are exact when
    both conditions use the same case set; with different case sets (different
    AI accuracy) the observed changes are also returned and may differ slightly.
    ``d_agreement = a*d_rc + (1-a)*d_rw`` and ``d_accuracy = a*d_rc - (1-a)*d_rw``.
    """
    a = after.ai_accuracy
    d_rc = after.r_correct - before.r_correct
    d_rw = after.r_wrong - before.r_wrong
    return {
        "ai_accuracy": a,
        "d_r_correct": float(d_rc),
        "d_r_wrong": float(d_rw),
        "d_agreement_from_correct": float(a * d_rc),
        "d_agreement_from_wrong": float((1 - a) * d_rw),
        "d_accuracy_from_correct": float(a * d_rc),
        "d_accuracy_from_wrong": float(-(1 - a) * d_rw),
        "d_agreement": float(a * d_rc + (1 - a) * d_rw),
        "d_accuracy": float(a * d_rc - (1 - a) * d_rw),
        "d_agreement_observed": float(after.agreement - before.agreement),
        "d_accuracy_observed": float(after.accuracy - before.accuracy),
    }


def split_from_changes(d_agreement: float, d_accuracy: float) -> dict[str, float]:
    """Assumption-free split of a change in agreement into the parts from
    following a correct AI (a*d_rc) and a wrong AI ((1-a)*d_rw), using only the
    changes in agreement and accuracy (same case set):
    a*d_rc = (d_agreement + d_accuracy)/2, (1-a)*d_rw = (d_agreement - d_accuracy)/2."""
    return {
        "from_following_correct_ai": (d_agreement + d_accuracy) / 2,
        "from_following_wrong_ai": (d_agreement - d_accuracy) / 2,
    }


def switch_table(unaided: object, aided: object, ai: object, truth: object) -> dict[str, float]:
    """Paired reads of the same cases without and with AI.

    Counts how often readers changed their decision after seeing the AI and
    whether the change was towards the AI and towards the truth.
    """
    u = _as_binary(unaided, "unaided")
    h = _as_binary(aided, "aided")
    a = _as_binary(ai, "ai")
    t = _as_binary(truth, "truth")
    if not (u.size == h.size == a.size == t.size):
        raise ValueError("unaided, aided, ai and truth must have the same length")
    disagree_before = u != a
    switched = u != h
    to_ai = switched & (h == a)
    n_dis = int(np.sum(disagree_before))
    return {
        "n": int(u.size),
        "initial_disagreement": float(np.mean(disagree_before)),
        "switch_rate": float(np.mean(switched)),
        "switch_to_ai_given_disagreement": _ratio(np.sum(to_ai), n_dis),
        "beneficial_switches": int(np.sum(switched & (h == t))),
        "harmful_switches": int(np.sum(switched & (h != t))),
        "switch_to_ai_when_ai_correct": _ratio(
            np.sum(to_ai & (a == t)), np.sum(disagree_before & (a == t))
        ),
        "switch_to_ai_when_ai_wrong": _ratio(
            np.sum(to_ai & (a != t)), np.sum(disagree_before & (a != t))
        ),
    }


def oracle_bounds(ai: object, truth: object, human_unaided: object | None = None) -> dict[str, float]:
    """Reference accuracies: always follow AI, and (if unaided reads are given)
    the best achievable by choosing per case between own read and AI."""
    a = _as_binary(ai, "ai")
    t = _as_binary(truth, "truth")
    if a.size != t.size:
        raise ValueError("ai and truth must have the same length")
    out = {"always_follow_ai": float(np.mean(a == t))}
    if human_unaided is not None:
        u = _as_binary(human_unaided, "human_unaided")
        if u.size != a.size:
            raise ValueError("human_unaided must have the same length as ai")
        out["unaided"] = float(np.mean(u == t))
        out["best_of_both"] = float(np.mean((u == t) | (a == t)))
    return out
