"""Loader for the public Collab-CXR dataset (Moehring et al., Sci Data 2025).

Data: Open Science Framework https://osf.io/z7apq/ (CC BY 4.0), file
``data_public.txt.gz``. It is downloaded by ``scripts/download_collabcxr.py``
and never redistributed with this package.

Binarisation used here (documented in docs/SPEC.md):
* reader decision  = reported probability >= 0.5
* AI decision      = ``alg_pred`` >= 0.5 (the AI output shown to readers)
* reference        = ``gt_binary_simple_us`` (mean of five US board-certified
  radiologists dichotomised by the dataset authors)
Ground-truth labeller rows and warm-up cases are excluded.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import reliance_summary

COLUMNS = [
    "uid_clean", "experiment_id", "design", "patient_id", "pathology", "treatment",
    "probability", "alg_pred", "with_ai", "with_ch", "group_ground_truth",
    "gt_binary_simple_us", "active_time", "visible",
]

DEFAULT_PATHOLOGIES = (
    "2_airspace_opacity",
    "12_atelectasis",
    "34_cardiomediastinal_abnormality",
    "78_support_device_hardware",
)


def load(path: str | Path, pathologies: tuple[str, ...] = DEFAULT_PATHOLOGIES, threshold: float = 0.5,
         visible_only: bool = False) -> pd.DataFrame:
    """Load and binarise the reads for the chosen pathologies.

    ``visible_only`` drops reads of nested labels that were not displayed to the
    reader (hierarchical form; their probability is recorded as 0)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run scripts/download_collabcxr.py first")
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be in (0, 1)")
    d = pd.read_csv(path, sep="\t", usecols=COLUMNS, low_memory=False)
    d = d[~d["group_ground_truth"].astype(bool)]
    d = d[d["treatment"] != "warmup"]
    d = d[d["pathology"].isin(pathologies)]
    d = d.dropna(subset=["probability", "alg_pred", "gt_binary_simple_us"])
    if visible_only:
        d = d[d["visible"].astype(bool)]
    d = d.assign(
        human=(d["probability"] >= threshold).astype(int),
        ai=(d["alg_pred"] >= threshold).astype(int),
        truth=d["gt_binary_simple_us"].astype(int),
        with_ai=d["with_ai"].astype(bool),
    )
    return d.reset_index(drop=True)


def reader_table(d: pd.DataFrame, by: tuple[str, ...] = ("experiment_id", "with_ai")) -> pd.DataFrame:
    """Reader-level reliance summaries for each group in ``by``."""
    rows = []
    if d[list(by)].isna().any().any():
        raise ValueError("grouping columns contain missing values")
    for key, g in d.groupby(list(by)):
        s = reliance_summary(g["human"].to_numpy(), g["ai"].to_numpy(), g["truth"].to_numpy())
        key_t = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(by, key_t, strict=True)), **s.as_dict()})
    return pd.DataFrame(rows)


def paired_reads(d: pd.DataFrame) -> pd.DataFrame:
    """Design 3: same reader, same case and pathology, without then with AI."""
    d3 = d[d["design"] == 3]
    keys = ["experiment_id", "patient_id", "pathology"]
    u = d3[~d3["with_ai"]][keys + ["human"]].rename(columns={"human": "unaided"})
    a = d3[d3["with_ai"]][keys + ["human", "ai", "truth"]].rename(columns={"human": "aided"})
    if u.duplicated(keys).any() or a.duplicated(keys).any():
        raise ValueError("design 3 has duplicate reads per reader, case and pathology")
    return u.merge(a, on=keys, how="inner", validate="one_to_one")


def bootstrap_readers(values: np.ndarray, reps: int = 2000, seed: int = 0) -> tuple[float, float]:
    """Percentile 95% CI of a mean over readers (resampling readers)."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if v.size < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    m = rng.choice(v, size=(reps, v.size), replace=True).mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def two_way_bootstrap(d: pd.DataFrame, reps: int = 1000, seed: int = 0) -> dict[str, list[float]]:
    """Pooled change (AI shown minus not shown) with readers AND cases resampled
    independently (crossed design). Returns 95% percentile CIs for the change in
    agreement, accuracy, r_correct and r_wrong."""
    rng = np.random.default_rng(seed)
    r_codes, r_idx = np.unique(d["experiment_id"].to_numpy(), return_inverse=True)
    c_codes, c_idx = np.unique(d["patient_id"].to_numpy(), return_inverse=True)
    w_ai = d["with_ai"].to_numpy(bool)
    agree = (d["human"].to_numpy() == d["ai"].to_numpy()).astype(float)
    acc = (d["human"].to_numpy() == d["truth"].to_numpy()).astype(float)
    ai_ok = d["ai"].to_numpy() == d["truth"].to_numpy()
    out: dict[str, list[float]] = {k: [] for k in ("agreement", "accuracy", "r_correct", "r_wrong")}
    for _ in range(reps):
        cr = np.bincount(rng.integers(0, r_codes.size, r_codes.size), minlength=r_codes.size)
        cc = np.bincount(rng.integers(0, c_codes.size, c_codes.size), minlength=c_codes.size)
        w = cr[r_idx] * cc[c_idx]

        def wm(v: np.ndarray, m: np.ndarray, w: np.ndarray = w) -> float:
            ww = w[m]
            return float(np.sum(v[m] * ww) / np.sum(ww)) if ww.sum() > 0 else float("nan")

        out["agreement"].append(wm(agree, w_ai) - wm(agree, ~w_ai))
        out["accuracy"].append(wm(acc, w_ai) - wm(acc, ~w_ai))
        out["r_correct"].append(wm(agree, w_ai & ai_ok) - wm(agree, ~w_ai & ai_ok))
        out["r_wrong"].append(wm(agree, w_ai & ~ai_ok) - wm(agree, ~w_ai & ~ai_ok))
    return {k: [float(np.nanquantile(v, 0.025)), float(np.nanquantile(v, 0.975))] for k, v in out.items()}
