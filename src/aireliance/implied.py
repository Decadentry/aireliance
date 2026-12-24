"""Following rates implied by published aggregate numbers.

When a paper reports only mean agreement with AI and mean accuracy per arm,
the two identities in :mod:`aireliance.metrics` can be solved for the
following rates, given the AI accuracy on the same cases:

    r_wrong   = 1/2 + (agreement - accuracy) / (2 (1 - a))
    r_correct = (agreement - (1 - a) r_wrong) / a

This is exact for a single reader (or for pooled reads). Applied to arm
*means* of reader-level values it is exact too, because both identities are
linear in r_correct and r_wrong for a fixed case set. The result depends on
the AI accuracy ``a``, which a paper may only report from cross-validation,
so a sensitivity range over ``a`` should always be shown.
"""

from __future__ import annotations

import numpy as np


def implied_following(agreement: float, accuracy: float, ai_accuracy: float) -> dict[str, float]:
    """Solve the identities for (r_correct, r_wrong). Flags infeasible values."""
    for name, v in {"agreement": agreement, "accuracy": accuracy, "ai_accuracy": ai_accuracy}.items():
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"{name} must be in [0, 1]")
    a = ai_accuracy
    if a in (0.0, 1.0):
        raise ValueError("ai_accuracy must be strictly between 0 and 1")
    r_w = 0.5 + (agreement - accuracy) / (2 * (1 - a))
    r_c = (agreement - (1 - a) * r_w) / a
    feasible = bool(0.0 <= r_w <= 1.0 and 0.0 <= r_c <= 1.0)
    return {
        "ai_accuracy": a,
        "r_correct": float(r_c),
        "r_wrong": float(r_w),
        "discrimination": float(r_c - r_w),
        "feasible": feasible,
    }


def implied_sensitivity(
    arms: dict[str, tuple[float, float]], ai_accuracies: list[float] | np.ndarray
) -> list[dict[str, float | str | bool]]:
    """Implied following rates for several arms over a grid of AI accuracies.

    ``arms`` maps arm name -> (agreement, accuracy).
    """
    rows: list[dict[str, float | str | bool]] = []
    for a in ai_accuracies:
        for arm, (agree, acc) in arms.items():
            r = implied_following(agree, acc, float(a))
            rows.append({"arm": arm, **r})
    return rows
