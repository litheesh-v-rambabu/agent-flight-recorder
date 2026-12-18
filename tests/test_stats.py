import pytest

from afr.regression.stats import mcnemar, paired_diff_interval, wilson_interval


def test_wilson_known_values():
    # Reference values (Newcombe 1998, Table I): 81/263 -> 0.2553 .. 0.3662
    iv = wilson_interval(81, 263)
    assert iv.low == pytest.approx(0.2553, abs=5e-4)
    assert iv.high == pytest.approx(0.3662, abs=5e-4)
    # Edge cases
    assert wilson_interval(0, 10).low == 0.0
    assert wilson_interval(10, 10).high == pytest.approx(1.0)
    assert wilson_interval(0, 0).high == 1.0


def test_mcnemar_exact_and_chi2():
    r = mcnemar(1, 9)
    assert r.method == "exact-binomial"
    assert r.p_value == pytest.approx(0.021484375)
    r = mcnemar(30, 12)
    assert r.method == "chi2-cc"
    assert r.statistic == pytest.approx((18 - 1) ** 2 / 42)
    assert 0.005 < r.p_value < 0.01
    assert mcnemar(0, 0).p_value == 1.0


def test_paired_diff_interval_contains_diff():
    d, lo, hi = paired_diff_interval(40, 5, 15, 40)
    assert d == pytest.approx(0.10)
    assert lo < d < hi
    assert lo > 0  # clear improvement


def test_paired_diff_matches_newcombe_example():
    # Newcombe (1998b), example with a=36, b=12, c=2, d=0: difference 0.2, 95% CI 0.0569 to 0.3404
    d, lo, hi = paired_diff_interval(36, 2, 12, 0)
    assert (round(d, 4), round(lo, 4), round(hi, 4)) == (0.2, 0.0569, 0.3404)
