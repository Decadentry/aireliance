"""E8: simulated two-arm reader trials (readers x cases).

Scenario A ("undiscriminating"): following rates moved from the paper-implied
control values (r_correct 0.78, r_wrong 0.68) to the paper-implied training
values (0.83, 0.82) at AI accuracy 0.78 (results/paper_checks.json, E3).
Scenario B ("discriminating"): the same agreement gain (+0.07 at AI accuracy
0.78) reached by following a correct AI more (0.78 -> 0.884) while following a
wrong AI less (0.68 -> 0.63). Rates are population-average reader means.
sd_reader 0.5 gives a reader-level SD of agreement of about 0.075 at 292 cases,
close to the SD back-calculated from the paper's Table 1 (pooled 0.074).
Writes results/simulation.json and docs/figures/sim_power.png.
"""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

from aireliance.simulate import TrialDesign, power

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
FIG = ROOT / "docs" / "figures"

BASE = TrialDesign(n_per_arm=31, n_cases=292, ai_accuracy=0.78, r_correct=0.78, r_wrong=0.68,
                   sd_reader=0.5, rho=0.5, sd_case=1.0)
SCEN = {
    "A_undiscriminating": {"r_correct_2": 0.833, "r_wrong_2": 0.818},
    "B_discriminating": {"r_correct_2": 0.884, "r_wrong_2": 0.63},
    "null": {},
}
READERS = (9, 20, 31, 50, 80)
CASES = (25, 50, 100, 292)
REPS = 400


def main() -> None:
    out = {"base_design": asdict(BASE), "reps": REPS, "scenarios": {}}
    for name, deltas in SCEN.items():
        cells = []
        for i, n in enumerate(READERS):
            for j, c in enumerate(CASES):
                dsg = replace(BASE, n_per_arm=n, n_cases=c, **deltas)
                r = power(dsg, reps=REPS, seed=1000 * i + j + 100000 * list(SCEN).index(name))
                cells.append({"n_per_arm": n, "n_cases": c, **r})
        out["scenarios"][name] = {"second_arm_rates": deltas, "cells": cells}
        print(name, [(c["n_per_arm"], c["n_cases"], round(c["power_agreement"], 3), round(c["power_accuracy"], 3)) for c in cells])
    # reader SD sensitivity at 31 readers, 292 cases
    sens = []
    for sd in (0.25, 0.5, 1.0):
        dsg = replace(BASE, sd_reader=sd, **SCEN["A_undiscriminating"])
        sens.append({"sd_reader": sd, **power(dsg, reps=REPS, seed=7)})
    out["sd_reader_sensitivity_A_31x292"] = sens
    # calibration to the reported g = 0.72: sd_reader 0.8 gives a between-reader
    # standardised agreement difference of about 0.70-0.72 in scenario A
    g072 = []
    for n in READERS:
        dsg = replace(BASE, n_per_arm=n, sd_reader=0.8, **SCEN["A_undiscriminating"])
        g072.append({"n_per_arm": n, "n_cases": 292, **power(dsg, reps=REPS, seed=500 + n)})
    out["A_calibrated_g072_sd_reader_0_8"] = g072
    print("g072", [(c["n_per_arm"], c["power_agreement"], c["power_accuracy"]) for c in g072])
    rho = []
    for r in (0.0, 0.5, 0.9):
        dsg = replace(BASE, rho=r, **SCEN["A_undiscriminating"])
        rho.append({"rho": r, **power(dsg, reps=REPS, seed=11)})
    out["rho_sensitivity_A_31x292"] = rho
    print("rho", [(c["rho"], c["power_agreement"], c["power_accuracy"]) for c in rho])
    OUT.mkdir(exist_ok=True)
    (OUT / "simulation.json").write_text(json.dumps(out, indent=2))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, sc in zip(axes, ("A_undiscriminating", "B_discriminating"), strict=True):
        cells = out["scenarios"][sc]["cells"]
        for c, ls in zip((25, 292), ("--", "-"), strict=True):
            for key, col in (("power_agreement", "#1f6f8b"), ("power_accuracy", "#c2571a")):
                y = [x[key] for x in cells if x["n_cases"] == c]
                ax.plot(READERS, y, ls, color=col, marker="o", ms=3,
                        label=f"{key.split('_')[1]}, {c} cases")
        ax.axhline(0.8, color="grey", lw=0.6)
        ax.set_title(sc.replace("_", " "), fontsize=9)
        ax.set_xlabel("Readers per arm")
    axes[0].set_ylabel("Power (Welch t, alpha 0.05)")
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "sim_power.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
