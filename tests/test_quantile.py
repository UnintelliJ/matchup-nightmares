"""Quantile predictions and whether their calibration can be trusted.

A miscalibrated distribution is actively dangerous — it reports confidence it
has not earned — so these tests check the arithmetic that calibration is read
from, not just that the code runs.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pandas as pd
import pytest

from matchup_nightmares.backtest.calibration import (
    coverage_table,
    interval_coverage,
    pinball_loss,
    pinball_table,
)
from matchup_nightmares.models import quantile


def _qframe(rows):
    return pd.DataFrame(rows, columns=["q05", "q10", "q25", "q50", "q75", "q90", "q95"])


# --- pinball loss -----------------------------------------------------------

def test_pinball_is_zero_for_perfect_prediction():
    a = np.array([1.0, 2.0, 3.0])
    assert pinball_loss(a, a, 0.5) == pytest.approx(0.0)


def test_pinball_median_is_half_absolute_error():
    actual = np.array([10.0])
    pred = np.array([6.0])
    # q=0.5 -> max(0.5*4, -0.5*4) = 2.0 = |4| / 2
    assert pinball_loss(actual, pred, 0.5) == pytest.approx(2.0)


def test_pinball_penalises_asymmetrically_at_high_quantile():
    """At q90, under-predicting should cost more than over-predicting."""
    actual = np.array([10.0])
    under = pinball_loss(actual, np.array([5.0]), 0.9)   # predicted too low
    over = pinball_loss(actual, np.array([15.0]), 0.9)   # predicted too high
    assert under > over


def test_pinball_table_covers_every_quantile():
    qp = _qframe([[-8, -5, -2, 0, 2, 5, 8]])
    out = pinball_table(np.array([0.0]), qp)
    assert list(out["quantile"]) == [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]


# --- coverage ---------------------------------------------------------------

def test_coverage_is_perfect_on_a_uniform_construction():
    """If actuals are placed exactly at the quantiles, coverage matches nominal."""
    n = 1000
    rng = np.random.default_rng(0)
    actual = rng.normal(size=n)
    qp = pd.DataFrame(
        {f"q{int(q*100):02d}": np.quantile(actual, q) for q in [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]},
        index=range(n),
    )
    cov = coverage_table(actual, qp)
    assert (cov["error"].abs() < 0.02).all()


def test_interval_coverage_reports_nominal_and_width():
    actual = np.array([0.0, 0.0, 0.0, 100.0])
    qp = _qframe([[-1, -1, -1, 0, 1, 1, 1]] * 4)
    out = interval_coverage(actual, qp, "q10", "q90")

    assert out["nominal"] == pytest.approx(0.8)
    assert out["empirical"] == pytest.approx(0.75)  # 3 of 4 inside
    assert out["mean_width"] == pytest.approx(2.0)


def test_overconfident_model_shows_negative_interval_error():
    """A too-narrow interval must surface as under-coverage, not pass quietly."""
    actual = np.array([-5.0, -3.0, 3.0, 5.0])
    qp = _qframe([[-1, -1, -1, 0, 1, 1, 1]] * 4)  # claims 80% within +/-1
    out = interval_coverage(actual, qp, "q10", "q90")
    assert out["empirical"] == 0.0
    assert out["error"] < 0


# --- probability read-off ---------------------------------------------------

def test_prob_below_at_the_median_is_one_half():
    qp = _qframe([[-8, -5, -2, 0, 2, 5, 8]])
    assert quantile.prob_below(qp, 0.0)[0] == pytest.approx(0.50)


def test_prob_over_is_the_complement():
    qp = _qframe([[-8, -5, -2, 0, 2, 5, 8]])
    assert quantile.prob_over(qp, 2.0)[0] == pytest.approx(1.0 - quantile.prob_below(qp, 2.0)[0])


def test_prob_below_interpolates_between_quantiles():
    qp = _qframe([[-8, -5, -2, 0, 2, 5, 8]])
    # Halfway between q50 (0) and q75 (2) -> about 0.625
    assert quantile.prob_below(qp, 1.0)[0] == pytest.approx(0.625, abs=1e-6)


def test_prob_below_clamps_outside_the_fitted_range():
    """Never invent tail mass beyond the outermost fitted quantile."""
    qp = _qframe([[-8, -5, -2, 0, 2, 5, 8]])
    assert quantile.prob_below(qp, -1000.0)[0] == pytest.approx(0.05)
    assert quantile.prob_below(qp, 1000.0)[0] == pytest.approx(0.95)


def test_prob_below_is_monotonic_in_threshold():
    qp = _qframe([[-8, -5, -2, 0, 2, 5, 8]])
    thresholds = np.linspace(-10, 10, 50)
    probs = [quantile.prob_below(qp, t)[0] for t in thresholds]
    assert all(b >= a - 1e-9 for a, b in pairwise(probs))


# --- summary ----------------------------------------------------------------

def test_summarise_places_projection_relative_to_the_line():
    qp = _qframe([[-8, -5, -2, 1, 2, 5, 8]])
    out = quantile.summarise(qp, np.array([10.0]))

    assert out["proj_points"].iloc[0] == pytest.approx(11.0)   # line + q50
    assert out["floor_p10"].iloc[0] == pytest.approx(5.0)      # line + q10
    assert out["ceiling_p90"].iloc[0] == pytest.approx(15.0)   # line + q90
    assert out["spread_p10_p90"].iloc[0] == pytest.approx(10.0)


def test_summarise_separates_same_projection_different_spread():
    """The whole point: equal medians, different risk."""
    safe = _qframe([[-3, -2, -1, 0, 1, 2, 3]])
    swingy = _qframe([[-15, -10, -5, 0, 5, 10, 15]])
    line = np.array([10.0])

    a = quantile.summarise(safe, line)
    b = quantile.summarise(swingy, line)

    assert a["proj_points"].iloc[0] == pytest.approx(b["proj_points"].iloc[0])
    assert b["spread_p10_p90"].iloc[0] > a["spread_p10_p90"].iloc[0]
    assert b["p_boom"].iloc[0] > a["p_boom"].iloc[0]
    assert b["p_bust"].iloc[0] > a["p_bust"].iloc[0]


def test_predict_repairs_quantile_crossing():
    """Independently fitted quantiles can cross; output must still be a valid CDF."""
    class _Stub:
        def __init__(self, v): self.v = v
        def predict(self, X): return np.full(len(X), self.v)

    # Deliberately out of order: q10 predicts higher than q90.
    models = {0.10: _Stub(9.0), 0.50: _Stub(5.0), 0.90: _Stub(1.0)}
    X = pd.DataFrame({"a": [0.0, 0.0]})
    out = quantile.predict(models, X)

    vals = out.to_numpy()
    assert (np.diff(vals, axis=1) >= 0).all(), "quantiles must be non-decreasing"
    assert quantile.crossing_rate(models, X) == pytest.approx(1.0)


# --- expected value vs median -----------------------------------------------

def _curve(values):
    return pd.DataFrame([values], columns=[f"q{int(q * 100):02d}" for q in quantile.QUANTILES])


def test_a_symmetric_distribution_has_mean_equal_to_median():
    ev = quantile.expected_value(_curve([0.0, 2.0, 5.0, 10.0, 15.0, 18.0, 20.0]))
    assert ev[0] == pytest.approx(10.0, abs=0.3)


def test_a_right_tail_pulls_the_mean_above_the_median():
    """Fantasy scoring is right-skewed, which is why a lineup total is not the
    sum of medians."""
    ev = quantile.expected_value(_curve([0.0, 1.0, 3.0, 6.0, 10.0, 25.0, 40.0]))
    assert ev[0] > 6.0


def test_summarise_reports_both_and_keeps_the_house_line_offset():
    q = _curve([-8.0, -6.0, -3.0, 0.0, 4.0, 9.0, 12.0])
    out = quantile.summarise(q, np.array([10.0]))
    assert out["proj_points"].iloc[0] == pytest.approx(10.0)        # line + median
    assert out["expected_points"].iloc[0] > out["proj_points"].iloc[0]
