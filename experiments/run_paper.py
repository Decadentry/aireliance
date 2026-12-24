"""E1-E3: checks on the published numbers of Ramezanzade et al. (Int Endod J 2026).

Only numbers printed in the paper are used (abstract, Table 1, Methods).
Writes results/paper_checks.json.
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np

from aireliance import design
from aireliance.implied import implied_following
from aireliance.metrics import split_from_changes

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"

N = 9  # participants per arm
# Table 1: mean (95% CI)
TABLE1 = {
    "agreement": {"training": (0.83, 0.76, 0.90), "control": (0.76, 0.72, 0.80)},
    "accuracy": {"training": (0.69, 0.65, 0.73), "control": (0.68, 0.66, 0.71)},
}
REPORTED_G = 0.72
REPORTED_N = 31
AI_CV_ACCURACY = 0.78  # model accuracy in 10-fold CV (Ramezanzade, Dascalu et al. 2023), quoted in the paper


def e1_sample_size() -> dict:
    g = REPORTED_G
    ci = design.d_confidence_interval(g, N, N)
    return {
        "reported_g": g,
        "reported_n_per_group": REPORTED_N,
        "n_normal_approx": design.n_per_group_normal(g),
        "n_noncentral_t": design.n_per_group_t(g),
        "power_t_at_31": design.power_t(g, 31),
        "power_t_at_32": design.power_t(g, 32),
        "g_95ci_noncentral_t_n9_9": list(ci),
        "n_for_ci_lower": None if ci[0] <= 0 else design.n_per_group_t(ci[0]),
        "n_for_ci_upper": design.n_per_group_t(ci[1]),
        "assurance_n31_directional": design.assurance(g, N, N, 31),
        "assurance_n32_directional": design.assurance(g, N, N, 32),
        "pilot_planning_true_d_0_72": design.pilot_planning_simulation(0.72, n_pilot=N, reps=20000, seed=1),
        "pilot_planning_true_d_0_40": design.pilot_planning_simulation(0.40, n_pilot=N, reps=20000, seed=2),
    }


def e2_summary_checks() -> dict:
    out: dict = {}
    for metric, arms in TABLE1.items():
        res = {}
        for dist in ("t", "z"):
            m1, l1, u1 = arms["training"]
            m2, l2, u2 = arms["control"]
            s1 = design.sd_from_ci(m1, l1, u1, N, dist)
            s2 = design.sd_from_ci(m2, l2, u2, N, dist)
            res[dist] = {"sd_training": s1, "sd_control": s2, **design.welch_from_summary(m1, s1, N, m2, s2, N)}
        # rounding range: each printed value +/- 0.005, t-based CIs
        gs = []
        m1, l1, u1 = arms["training"]
        m2, l2, u2 = arms["control"]
        for e in itertools.product((-0.005, 0.0, 0.005), repeat=6):
            mm1, ll1, uu1 = m1 + e[0], l1 + e[1], u1 + e[2]
            mm2, ll2, uu2 = m2 + e[3], l2 + e[4], u2 + e[5]
            if not (ll1 <= mm1 <= uu1 and ll2 <= mm2 <= uu2):
                continue
            s1 = design.sd_from_ci(mm1, ll1, uu1, N)
            s2 = design.sd_from_ci(mm2, ll2, uu2, N)
            gs.append(design.welch_from_summary(mm1, s1, N, mm2, s2, N)["hedges_g"])
        res["hedges_g_rounding_range_t"] = [float(min(gs)), float(max(gs))]
        out[metric] = res
    # the paper's Results text gives slightly different agreement CIs than Table 1
    m1, l1, u1, m2, l2, u2 = 0.83, 0.75, 0.90, 0.76, 0.72, 0.81
    s1 = design.sd_from_ci(m1, l1, u1, N)
    s2 = design.sd_from_ci(m2, l2, u2, N)
    out["agreement_text_cis"] = {"ci_training": [l1, u1], "ci_control": [l2, u2], "sd_training": s1, "sd_control": s2,
                                 **design.welch_from_summary(m1, s1, N, m2, s2, N)}
    # internal consistency: accuracy from sensitivity/specificity and prevalence 68/292
    prev = 68 / 292
    out["accuracy_from_sens_spec"] = {
        "prevalence": prev,
        "control": prev * 0.59 + (1 - prev) * 0.71,
        "training": prev * 0.63 + (1 - prev) * 0.71,
        "ai_model_cv": prev * 0.62 + (1 - prev) * 0.83,
        "reported": {"control": 0.68, "training": 0.69, "ai_model_cv": 0.78},
    }
    return out


def e3_implied() -> dict:
    arms = {k: (TABLE1["agreement"][k][0], TABLE1["accuracy"][k][0]) for k in ("control", "training")}
    grid = [round(x, 2) for x in np.arange(0.70, 0.881, 0.02)]
    rows = []
    for a in grid:
        r = {arm: implied_following(ag, ac, a) for arm, (ag, ac) in arms.items()}
        rows.append({
            "ai_accuracy": a,
            "control": r["control"],
            "training": r["training"],
            "d_r_correct": r["training"]["r_correct"] - r["control"]["r_correct"],
            "d_r_wrong": r["training"]["r_wrong"] - r["control"]["r_wrong"],
        })
    main = next(r for r in rows if math.isclose(r["ai_accuracy"], AI_CV_ACCURACY))
    d_ag = arms["training"][0] - arms["control"][0]
    d_ac = arms["training"][1] - arms["control"][1]
    split = split_from_changes(d_ag, d_ac)
    # rounding: each printed mean +/- 0.005
    splits = [split_from_changes(d_ag + e1, d_ac + e2) for e1 in (-0.01, 0, 0.01) for e2 in (-0.01, 0, 0.01)]
    feas = [r["ai_accuracy"] for r in rows if r["control"]["feasible"] and r["training"]["feasible"]]
    return {"assumed_ai_accuracy": AI_CV_ACCURACY, "main": main, "sensitivity": rows,
            "assumption_free_split": {"d_agreement": d_ag, "d_accuracy": d_ac, **split,
                                      "rounding_range_from_correct": [min(x["from_following_correct_ai"] for x in splits),
                                                                      max(x["from_following_correct_ai"] for x in splits)],
                                      "rounding_range_from_wrong": [min(x["from_following_wrong_ai"] for x in splits),
                                                                    max(x["from_following_wrong_ai"] for x in splits)]},
            "feasible_ai_accuracy_max_on_grid": max(feas)}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    res = {"source": "Ramezanzade et al. Int Endod J 2026;59(6):1248-1256, doi:10.1111/iej.70046",
           "E1_sample_size": e1_sample_size(), "E2_summary_checks": e2_summary_checks(), "E3_implied_following": e3_implied()}
    (OUT / "paper_checks.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res["E1_sample_size"], indent=1)[:1500])
    print(json.dumps(res["E2_summary_checks"], indent=1)[:2500])
    print(json.dumps(res["E3_implied_following"]["main"], indent=1))


if __name__ == "__main__":
    main()
