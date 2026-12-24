import json
import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from aireliance import TrialDesign, design, power, simulate_trial
from aireliance.cli import main
from aireliance.simulate import logit_for_marginal


def test_sample_size_textbook_values():
    # d = 0.5, alpha 0.05, power 0.8: normal approx 62.8, exact t 63.8 per group
    assert math.isclose(design.n_per_group_normal(0.5), 62.79, abs_tol=0.01)
    assert math.isclose(design.n_per_group_t(0.5), 63.77, abs_tol=0.05)


def test_paper_sample_size_reproduced():
    assert math.ceil(design.n_per_group_normal(0.72)) == 31
    assert math.ceil(design.n_per_group_t(0.72)) == 32


def test_power_t_matches_simulation():
    rng = np.random.default_rng(0)
    rej = 0
    for _ in range(4000):
        x, y = rng.normal(0.6, 1, 20), rng.normal(0, 1, 20)
        rej += stats.ttest_ind(x, y).pvalue < 0.05
    assert abs(rej / 4000 - design.power_t(0.6, 20)) < 0.025


def test_power_extreme_and_validation():
    assert design.power_t(10.0, 5000) == pytest.approx(1.0)
    assert design.n_per_group_t(5.0) == 2.0 or design.n_per_group_t(5.0) < 3
    with pytest.raises(ValueError):
        design.n_per_group_t(0.0)
    with pytest.raises(ValueError):
        design.n_per_group_normal(0.5, power=1.5)
    with pytest.raises(ValueError):
        design.power_t(0.5, 1)


def test_d_ci_contains_estimate_and_widens():
    lo, hi = design.d_confidence_interval(0.72, 9, 9)
    assert lo < 0.72 < hi
    lo2, hi2 = design.d_confidence_interval(0.72, 50, 50)
    assert hi2 - lo2 < hi - lo


def test_sd_from_ci_roundtrip():
    sd = 0.1
    se = sd / math.sqrt(9)
    q = stats.t.ppf(0.975, 8)
    assert math.isclose(design.sd_from_ci(0.5, 0.5 - q * se, 0.5 + q * se, 9), sd)
    with pytest.raises(ValueError):
        design.sd_from_ci(0.9, 0.1, 0.5, 9)


def test_welch_matches_scipy():
    rng = np.random.default_rng(1)
    x, y = rng.normal(1, 2, 12), rng.normal(0, 1, 15)
    r = design.welch_from_summary(x.mean(), x.std(ddof=1), 12, y.mean(), y.std(ddof=1), 15)
    ref = stats.ttest_ind(x, y, equal_var=False)
    assert math.isclose(r["t"], ref.statistic, rel_tol=1e-10)
    assert math.isclose(r["p_two_sided"], ref.pvalue, rel_tol=1e-8)


def test_assurance_below_planned_power():
    a = design.assurance(0.72, 9, 9, 32)
    assert 0.5 < a < design.power_t(0.72, 32)


def test_pilot_planning_reproducible():
    a = design.pilot_planning_simulation(0.72, reps=500, seed=3)
    b = design.pilot_planning_simulation(0.72, reps=500, seed=3)
    assert a == b
    assert 0 <= a["share_underpowered_lt_0_8"] <= 1


def test_logit_for_marginal():
    mu = logit_for_marginal(0.8, 1.0)
    z = np.random.default_rng(0).normal(size=400000)
    assert abs(np.mean(1 / (1 + np.exp(-(mu + z)))) - 0.8) < 0.003
    assert math.isclose(logit_for_marginal(0.8, 0.0), math.log(4))


def test_simulation_hits_requested_means():
    d = TrialDesign(n_per_arm=200, n_cases=300, r_correct_2=0.83, r_wrong_2=0.82)
    r = simulate_trial(d, np.random.default_rng(0))
    assert abs(r["agreement_0"].mean() - (0.78 * 0.78 + 0.22 * 0.68)) < 0.03
    assert abs(r["agreement_1"].mean() - (0.78 * 0.83 + 0.22 * 0.82)) < 0.03


def test_null_power_near_alpha():
    r = power(TrialDesign(n_per_arm=15, n_cases=40), reps=600, seed=2)
    assert r["power_agreement"] < 0.09 and r["power_accuracy"] < 0.09


def test_design_validation():
    with pytest.raises(ValueError):
        TrialDesign(n_per_arm=1).validate()
    with pytest.raises(ValueError):
        TrialDesign(r_wrong=1.0).validate()
    with pytest.raises(ValueError):
        TrialDesign(rho=2).validate()
    with pytest.raises(ValueError):
        TrialDesign(r_correct_2=0.0).validate()


def test_cli_score_and_errors(tmp_path, capsys):
    df = pd.DataFrame({"reader": [1, 1, 2, 2], "human": [1, 0, 1, 1], "ai": [1, 1, 0, 1], "truth": [1, 0, 0, 1]})
    f = tmp_path / "reads.csv"
    df.to_csv(f, index=False)
    assert main(["score", str(f), "--by", "reader"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert len(out) == 2 and out[0]["n"] == 2
    assert main(["score", str(f), "--truth", "nope"]) == 2
    assert main(["score", str(tmp_path / "missing.csv")]) == 2


def test_cli_other_commands(capsys):
    assert main(["implied", "--agreement", "0.76", "--accuracy", "0.68", "--ai-accuracy", "0.78"]) == 0
    assert json.loads(capsys.readouterr().out)["feasible"] is True
    assert main(["samplesize", "--d", "0.72", "--pilot-n", "9"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert math.ceil(out["n_per_group_normal"]) == 31
    assert main(["simulate", "--readers", "5", "--cases", "20", "--reps", "20"]) == 0
    with pytest.raises(SystemExit):
        main(["implied", "--agreement", "1.5", "--accuracy", "0.6", "--ai-accuracy", "0.7"])


def test_assurance_directional_and_numpy_scalars():
    assert design.assurance(0.01, 9, 9, 50) < 0.6
    assert design.n_per_group_t(np.float32(0.5)) == pytest.approx(design.n_per_group_t(0.5), rel=1e-5)
    with pytest.raises(ValueError):
        design.pilot_planning_simulation(-1.0, reps=10)
    with pytest.raises(ValueError):
        design.n_per_group_t(0.5, alpha=0.9)


def test_cli_nan_ids_and_json_null(tmp_path, capsys):
    f = tmp_path / "r.csv"
    pd.DataFrame({"reader": [1, None], "human": [1, 0], "ai": [1, 0], "truth": [1, 0]}).to_csv(f, index=False)
    assert main(["score", str(f), "--by", "reader"]) == 2
    capsys.readouterr()
    assert main(["score", str(f)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out[0]["r_wrong"] is None
    assert main(["score", str(tmp_path)]) == 2
    assert main(["simulate", "--sd-reader", "nan", "--reps", "2"]) == 2
