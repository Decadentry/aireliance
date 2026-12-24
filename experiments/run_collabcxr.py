"""E4-E7: reliance analysis on the public Collab-CXR dataset (CC BY 4.0).

Run scripts/download_collabcxr.py first. Writes results/collabcxr.json and
docs/figures/collabcxr_following.png.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

from aireliance import collabcxr as cx
from aireliance import design
from aireliance.metrics import change_decomposition, oracle_bounds, reliance_summary, split_from_changes, switch_table

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "collabcxr_data_public.txt.gz"
OUT = ROOT / "results"
FIG = ROOT / "docs" / "figures"
METRICS = ("agreement", "accuracy", "r_correct", "r_wrong", "sensitivity", "specificity")


def pooled(d) -> dict:
    out = {}
    for name, g in [("all_four", d)] + [(p, d[d.pathology == p]) for p in cx.DEFAULT_PATHOLOGIES]:
        b = reliance_summary(g.loc[~g.with_ai, "human"], g.loc[~g.with_ai, "ai"], g.loc[~g.with_ai, "truth"])
        a = reliance_summary(g.loc[g.with_ai, "human"], g.loc[g.with_ai, "ai"], g.loc[g.with_ai, "truth"])
        out[name] = {"without_ai": b.as_dict(), "with_ai": a.as_dict(), "change": change_decomposition(b, a)}
    return out


def reader_paired(d, seed: int = 0) -> dict:
    out = {}
    for name, g in [("all_four", d), ("2_airspace_opacity", d[d.pathology == "2_airspace_opacity"])]:
        t = cx.reader_table(g)
        w = t.pivot(index="experiment_id", columns="with_ai")
        res = {"n_readers": int(w.shape[0])}
        for m in METRICS:
            diff = (w[m][True] - w[m][False]).dropna().to_numpy()
            ci = cx.bootstrap_readers(diff, seed=seed)
            res[m] = {
                "mean_without": float(np.nanmean(w[m][False])),
                "mean_with": float(np.nanmean(w[m][True])),
                "mean_diff": float(diff.mean()),
                "ci95_reader_bootstrap": list(ci),
                "sd_diff": float(diff.std(ddof=1)),
                "sd_without": float(np.nanstd(w[m][False], ddof=1)),
                "sd_with": float(np.nanstd(w[m][True], ddof=1)),
                "n_readers_used": int(diff.size),
            }
        out[name] = res
    return out


def paired_switches(d) -> dict:
    p = cx.paired_reads(d)
    out = {"n_reads": int(len(p)), "n_readers": int(p.experiment_id.nunique()),
           "all_four": switch_table(p.unaided, p.aided, p.ai, p.truth),
           "oracle_all_four": oracle_bounds(p.ai, p.truth, p.unaided),
           "aided_accuracy": float(np.mean(p.aided == p.truth))}
    a = p[p.pathology == "2_airspace_opacity"]
    out["2_airspace_opacity"] = switch_table(a.unaided, a.aided, a.ai, a.truth)
    out["oracle_2_airspace_opacity"] = oracle_bounds(a.ai, a.truth, a.unaided)
    out["aided_accuracy_2_airspace_opacity"] = float(np.mean(a.aided == a.truth))
    return out


def ai_profile(path) -> dict:
    """AI positive rate, accuracy and prevalence per candidate pathology (unique cases)."""
    allp = (*cx.DEFAULT_PATHOLOGIES, "106_abnormal")
    d = cx.load(path, pathologies=allp)
    c = d.drop_duplicates(["patient_id", "pathology"])
    return {p: {"prevalence": float(g.truth.mean()), "ai_positive_rate": float(g.ai.mean()),
                "ai_accuracy": float((g.ai == g.truth).mean()), "n_cases": int(len(g))}
            for p, g in c.groupby("pathology")}


def threshold_sensitivity(path) -> dict:
    out = {}
    for thr in (0.3, 0.5, 0.7):
        d = cx.load(path, threshold=thr)
        res = {}
        for name, g in [("all_four", d)] + [(p, d[d.pathology == p]) for p in cx.DEFAULT_PATHOLOGIES]:
            b = reliance_summary(g.loc[~g.with_ai, "human"], g.loc[~g.with_ai, "ai"], g.loc[~g.with_ai, "truth"])
            a = reliance_summary(g.loc[g.with_ai, "human"], g.loc[g.with_ai, "ai"], g.loc[g.with_ai, "truth"])
            res[name] = {"d_agreement": a.agreement - b.agreement, "d_accuracy": a.accuracy - b.accuracy,
                         "d_r_correct": a.r_correct - b.r_correct, "d_r_wrong": a.r_wrong - b.r_wrong,
                         "d_discrimination": a.discrimination - b.discrimination,
                         **split_from_changes(a.agreement - b.agreement, a.accuracy - b.accuracy)}
        out[str(thr)] = res
    return out


def visible_only_atelectasis(path) -> dict:
    out = {}
    for vis in (False, True):
        d = cx.load(path, pathologies=("12_atelectasis",), visible_only=vis)
        b = reliance_summary(d.loc[~d.with_ai, "human"], d.loc[~d.with_ai, "ai"], d.loc[~d.with_ai, "truth"])
        a = reliance_summary(d.loc[d.with_ai, "human"], d.loc[d.with_ai, "ai"], d.loc[d.with_ai, "truth"])
        out["visible_only" if vis else "all_reads"] = {
            "n_reads": int(len(d)), "share_visible_without_ai": float(d.loc[~d.with_ai, "visible"].mean()),
            "share_visible_with_ai": float(d.loc[d.with_ai, "visible"].mean()),
            "d_agreement": a.agreement - b.agreement, "d_accuracy": a.accuracy - b.accuracy}
    return out


def by_design(d) -> dict:
    out = {}
    for des, g in d.groupby("design"):
        t = cx.reader_table(g)
        w = t.pivot(index="experiment_id", columns="with_ai")
        out[str(int(des))] = {"n_readers": int(w.shape[0]), "n_cases": int(g.patient_id.nunique())}
        for m in ("agreement", "accuracy", "r_wrong"):
            diff = (w[m][True] - w[m][False]).dropna().to_numpy()
            out[str(int(des))][m] = {"mean_diff": float(diff.mean()), "ci95_reader_bootstrap": list(cx.bootstrap_readers(diff))}
    return out


def resampled_trial_power(d, ns=(9, 20, 31, 50, 80), reps: int = 2000, seed: int = 0) -> dict:
    """Emulate a between-reader RCT: each sampled reader contributes only the
    reads of one randomly assigned condition (AI vs no AI)."""
    t = cx.reader_table(d)
    w = t.pivot(index="experiment_id", columns="with_ai").dropna(subset=[("agreement", True), ("agreement", False)])
    rng = np.random.default_rng(seed)
    readers = np.arange(w.shape[0])
    out = {"n_readers_pool": int(w.shape[0]), "reps": reps}
    for m in ("agreement", "accuracy"):
        with_ai = w[m][True].to_numpy()
        without = w[m][False].to_numpy()
        res = {}
        for n in ns:
            rej = 0
            for _ in range(reps):
                idx = rng.choice(readers, size=2 * n, replace=True)
                x, y = with_ai[idx[:n]], without[idx[n:]]
                rej += stats.ttest_ind(x, y, equal_var=False).pvalue < 0.05
            p = rej / reps
            res[str(n)] = {"power": p, "mcse": float(np.sqrt(p * (1 - p) / reps))}
        # planning numbers from the observed reader-level effect
        dm = float(np.mean(with_ai) - np.mean(without))
        sp = float(np.sqrt((np.var(with_ai, ddof=1) + np.var(without, ddof=1)) / 2))
        res["between_reader_d"] = dm / sp
        res["n_per_group_t_between"] = design.n_per_group_t(dm / sp)
        diff = with_ai - without
        dz = float(diff.mean() / diff.std(ddof=1))
        res["within_reader_dz"] = dz
        # paired t: n readers for 80% power (normal approximation + 2 for t)
        res["n_readers_paired_approx"] = float((stats.norm.ppf(0.975) + stats.norm.ppf(0.8)) ** 2 / dz**2 + 2)
        out[m] = res
    return out


def figure(res: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    names = ["all_four", *cx.DEFAULT_PATHOLOGIES]
    labels = ["4 pooled", "airspace\nopacity", "atelectasis", "cardiomed.\nabnormality", "support\ndevice"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, key, title in zip(axes, ("r_correct", "r_wrong"), ("Follows AI when AI correct", "Follows AI when AI wrong"), strict=True):
        x = np.arange(len(names))
        b = [res[n]["without_ai"][key] for n in names]
        a = [res[n]["with_ai"][key] for n in names]
        ax.bar(x - 0.18, b, 0.36, label="AI not shown", color="#9aa5b1")
        ax.bar(x + 0.18, a, 0.36, label="AI shown", color="#1f6f8b")
        ax.set_xticks(x, labels, fontsize=7)
        ax.set_title(title, fontsize=9)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Proportion of reads agreeing with AI")
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Collab-CXR (227 radiologists): pooled reads, threshold 0.5", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "collabcxr_following.png", dpi=200)
    plt.close(fig)


def main() -> None:
    d = cx.load(DATA)
    res = {
        "data": {"source": "Moehring et al. Sci Data 2025;12:739, doi:10.1038/s41597-025-05054-0; OSF z7apq (CC BY 4.0)",
                 "n_reads": int(len(d)), "n_readers": int(d.experiment_id.nunique()),
                 "n_cases": int(d.patient_id.nunique()), "pathologies": list(cx.DEFAULT_PATHOLOGIES),
                 "threshold": 0.5, "reference": "gt_binary_simple_us"},
    }
    res["E4_pooled"] = pooled(d)
    res["E5_reader_paired"] = reader_paired(d)
    res["E6_design3_switches"] = paired_switches(d)
    res["E7_resampled_trial_power"] = resampled_trial_power(d)
    res["E4b_two_way_bootstrap_ci"] = {"all_four": cx.two_way_bootstrap(d, reps=1000, seed=1),
                                       "2_airspace_opacity": cx.two_way_bootstrap(d[d.pathology == "2_airspace_opacity"], reps=1000, seed=2)}
    res["E4c_threshold_sensitivity"] = threshold_sensitivity(DATA)
    res["E4d_atelectasis_visible"] = visible_only_atelectasis(DATA)
    res["E4e_ai_profile"] = ai_profile(DATA)
    res["E5b_by_design"] = by_design(d)
    OUT.mkdir(exist_ok=True)
    (OUT / "collabcxr.json").write_text(json.dumps(res, indent=2))
    figure(res["E4_pooled"])
    keys = ("E4b_two_way_bootstrap_ci", "E4c_threshold_sensitivity", "E4d_atelectasis_visible", "E4e_ai_profile", "E5b_by_design")
    print(json.dumps({k: res[k] for k in keys}, indent=1))


if __name__ == "__main__":
    main()
