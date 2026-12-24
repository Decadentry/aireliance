import math

import numpy as np
import pytest

from aireliance import change_decomposition, identity_check, implied_following, oracle_bounds, reliance_summary, switch_table


def _random_reads(seed=0, n=500):
    rng = np.random.default_rng(seed)
    truth = rng.integers(0, 2, n)
    ai = np.where(rng.random(n) < 0.8, truth, 1 - truth)
    human = np.where(rng.random(n) < 0.7, ai, rng.integers(0, 2, n))
    return human, ai, truth


def test_identities_hold_exactly():
    for seed in range(5):
        s = reliance_summary(*_random_reads(seed))
        c = identity_check(s)
        assert math.isclose(c["agreement_observed"], c["agreement_identity"], abs_tol=1e-12)
        assert math.isclose(c["accuracy_observed"], c["accuracy_identity"], abs_tol=1e-12)


def test_hand_example():
    truth = [1, 1, 0, 0]
    ai = [1, 0, 0, 1]  # correct, wrong, correct, wrong
    human = [1, 0, 1, 0]  # follow, follow, override, override
    s = reliance_summary(human, ai, truth)
    assert s.ai_accuracy == 0.5
    assert s.agreement == 0.5
    assert s.r_correct == 0.5 and s.r_wrong == 0.5
    assert s.accuracy == 0.5
    assert s.sensitivity == 0.5 and s.specificity == 0.5
    assert s.discrimination == 0.0


def test_always_follow_equals_ai_accuracy():
    h, a, t = _random_reads(3)
    s = reliance_summary(a, a, t)
    assert s.agreement == 1.0
    assert math.isclose(s.accuracy, s.ai_accuracy)
    assert s.r_wrong == 1.0


def test_input_validation():
    with pytest.raises(ValueError):
        reliance_summary([0, 1], [0, 1, 1], [0, 1])
    with pytest.raises(ValueError):
        reliance_summary([0, 2], [0, 1], [0, 1])
    with pytest.raises(ValueError):
        reliance_summary([], [], [])
    with pytest.raises(ValueError):
        reliance_summary(np.zeros((2, 2)), np.zeros((2, 2)), np.zeros((2, 2)))


def test_nan_when_ai_never_wrong():
    s = reliance_summary([1, 0], [1, 0], [1, 0])
    assert math.isnan(s.r_wrong)
    assert s.r_correct == 1.0


def test_change_decomposition_matches_differences():
    h0, a, t = _random_reads(1)
    rng = np.random.default_rng(9)
    h1 = np.where(rng.random(a.size) < 0.85, a, h0)
    b, af = reliance_summary(h0, a, t), reliance_summary(h1, a, t)
    c = change_decomposition(b, af)
    assert math.isclose(c["d_agreement"], af.agreement - b.agreement, abs_tol=1e-12)
    assert math.isclose(c["d_accuracy"], af.accuracy - b.accuracy, abs_tol=1e-12)


def test_implied_inverts_identities():
    h, a, t = _random_reads(4)
    s = reliance_summary(h, a, t)
    r = implied_following(s.agreement, s.accuracy, s.ai_accuracy)
    assert math.isclose(r["r_correct"], s.r_correct, abs_tol=1e-12)
    assert math.isclose(r["r_wrong"], s.r_wrong, abs_tol=1e-12)
    assert r["feasible"]


def test_implied_paper_numbers():
    c = implied_following(0.76, 0.68, 0.78)
    tr = implied_following(0.83, 0.69, 0.78)
    assert round(c["r_wrong"], 3) == 0.682 and round(c["r_correct"], 3) == 0.782
    assert round(tr["r_wrong"], 3) == 0.818 and round(tr["r_correct"], 3) == 0.833


def test_implied_flags_infeasible_and_validates():
    assert not implied_following(0.2, 0.95, 0.6)["feasible"]
    with pytest.raises(ValueError):
        implied_following(1.2, 0.5, 0.7)
    with pytest.raises(ValueError):
        implied_following(0.5, 0.5, 1.0)


def test_switch_table_counts():
    unaided = [0, 0, 1, 1]
    aided = [1, 0, 1, 0]
    ai = [1, 1, 1, 0]
    truth = [1, 0, 1, 1]
    r = switch_table(unaided, aided, ai, truth)
    assert r["switch_rate"] == 0.5
    assert r["beneficial_switches"] == 1 and r["harmful_switches"] == 1
    assert r["initial_disagreement"] == 0.75
    assert math.isclose(r["switch_to_ai_given_disagreement"], 2 / 3)


def test_oracle_bounds():
    o = oracle_bounds([1, 0, 1], [1, 1, 0], [0, 1, 1])
    assert math.isclose(o["always_follow_ai"], 1 / 3)
    assert math.isclose(o["unaided"], 1 / 3)
    assert o["best_of_both"] == 2 / 3


def test_split_from_changes_matches_decomposition():
    from aireliance import split_from_changes

    h0, a, t = _random_reads(5)
    rng = np.random.default_rng(2)
    h1 = np.where(rng.random(a.size) < 0.5, a, h0)
    b, af = reliance_summary(h0, a, t), reliance_summary(h1, a, t)
    c = change_decomposition(b, af)
    s = split_from_changes(af.agreement - b.agreement, af.accuracy - b.accuracy)
    assert math.isclose(s["from_following_correct_ai"], c["d_agreement_from_correct"], abs_tol=1e-12)
    assert math.isclose(s["from_following_wrong_ai"], c["d_agreement_from_wrong"], abs_tol=1e-12)


def test_length_checks_switch_and_oracle():
    with pytest.raises(ValueError):
        oracle_bounds([1, 0], [1])
    with pytest.raises(ValueError):
        oracle_bounds([1, 0], [1, 0], [1])
    with pytest.raises(ValueError, match="aided"):
        switch_table([0, 1], [0], [0, 1], [0, 1])
