import gzip

import numpy as np
import pandas as pd
import pytest

from aireliance import collabcxr as cx


def _fake(tmp_path):
    rows = []
    rng = np.random.default_rng(0)
    for r in range(4):
        for c in range(6):
            for design, with_ai in ((1, c % 2 == 0), (3, False), (3, True)):
                rows.append({
                    "uid_clean": f"u{r}", "experiment_id": f"r{r}", "design": design, "patient_id": c,
                    "pathology": "2_airspace_opacity", "treatment": "IN_AI" if with_ai else "IN_NAI",
                    "probability": float(rng.random()), "alg_pred": float(rng.random()), "with_ai": with_ai,
                    "with_ch": True, "group_ground_truth": False, "gt_binary_simple_us": int(rng.integers(0, 2)),
                    "active_time": 10.0, "visible": True,
                })
    rows.append({**rows[0], "group_ground_truth": True, "experiment_id": "gt"})
    rows.append({**rows[1], "treatment": "warmup"})
    df = pd.DataFrame(rows)
    f = tmp_path / "d.txt.gz"
    with gzip.open(f, "wt") as fh:
        df.to_csv(fh, sep="\t", index=False)
    return f


def test_load_filters_and_binarises(tmp_path):
    d = cx.load(_fake(tmp_path))
    assert "gt" not in set(d.experiment_id)
    assert set(d.human.unique()) <= {0, 1}
    assert len(d) == 4 * 6 * 3


def test_reader_table_and_paired(tmp_path):
    d = cx.load(_fake(tmp_path))
    t = cx.reader_table(d)
    assert set(t.columns) >= {"experiment_id", "with_ai", "agreement", "r_wrong"}
    p = cx.paired_reads(d)
    assert len(p) == 4 * 6
    assert set(p.columns) >= {"unaided", "aided", "ai", "truth"}
    ci = cx.two_way_bootstrap(d, reps=50)
    assert set(ci) == {"agreement", "accuracy", "r_correct", "r_wrong"}


def test_load_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        cx.load(tmp_path / "none.gz")
    with pytest.raises(ValueError):
        cx.load(_fake(tmp_path), threshold=1.5)
