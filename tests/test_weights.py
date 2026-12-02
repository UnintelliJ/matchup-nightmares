"""Recency weights: measured, not assumed."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from matchup_nightmares.models import weights


def _frame():
    return pd.DataFrame({
        "season": [2023, 2024, 2025, 2026, 2026],
        "week":   [1,    1,    1,    1,    18],
    })


def test_no_half_life_means_no_weighting():
    """The default is honest: every row counts the same until measurement says
    otherwise — and it did not."""
    assert weights.recency(_frame(), None) is None
    assert weights.recency(_frame(), 0) is None


def test_the_newest_row_weighs_one_and_a_half_life_back_weighs_a_half():
    w = weights.recency(_frame(), half_life=1)
    assert w[-1] == pytest.approx(1.0)          # newest row
    assert w[3] == pytest.approx(0.5 ** (17 / 18), rel=1e-6)
    assert w[2] == pytest.approx(0.5 ** (1 + 17 / 18), rel=1e-6)


def test_weights_decay_monotonically_with_age():
    w = weights.recency(_frame(), half_life=3)
    assert np.all(np.diff(w) > 0)               # oldest row first, newest last


def test_a_longer_half_life_discounts_old_rows_less():
    short = weights.recency(_frame(), half_life=1)
    long_ = weights.recency(_frame(), half_life=8)
    assert (long_[:-1] > short[:-1]).all()


def test_season_age_is_measured_from_the_newest_row():
    age = weights.season_age(_frame())
    assert age[-1] == pytest.approx(0.0)
    assert age.min() >= 0.0
