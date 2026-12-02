"""Residual momentum: leak-safety first, then the direction of the effect.

This feature is derived from the target itself, which makes it the easiest
place in the codebase to leak. Every test here exists to prove a value at week
N uses only weeks before N.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from matchup_nightmares.features.base import (
    RESIDUAL_MOMENTUM,
    add_residual_momentum,
)


def _frame(y_by_week, gsis_id="p1", season=2024):
    return pd.DataFrame(
        {
            "gsis_id": [gsis_id] * len(y_by_week),
            "season": [season] * len(y_by_week),
            "week": list(range(1, len(y_by_week) + 1)),
            "y": list(y_by_week),
        }
    )


# --- leak safety -------------------------------------------------------------

def test_first_game_has_no_history():
    out = add_residual_momentum(_frame([5.0, 3.0, 1.0]))
    assert pd.isna(out["resid_last"].iloc[0])
    assert pd.isna(out["trail_resid3"].iloc[0])


def test_value_never_includes_the_current_week():
    """The decisive test: a huge current-week residual must not move the feature."""
    quiet = add_residual_momentum(_frame([1.0, 1.0, 1.0, 1.0]))
    spike = add_residual_momentum(_frame([1.0, 1.0, 1.0, 999.0]))
    # Week 4's own value differs wildly, but its features are built from 1-3.
    assert quiet["trail_resid3"].iloc[3] == pytest.approx(spike["trail_resid3"].iloc[3])
    assert quiet["resid_last"].iloc[3] == pytest.approx(spike["resid_last"].iloc[3])


def test_resid_last_is_exactly_the_previous_week():
    out = add_residual_momentum(_frame([2.0, -4.0, 7.0]))
    assert out["resid_last"].iloc[1] == pytest.approx(2.0)
    assert out["resid_last"].iloc[2] == pytest.approx(-4.0)


def test_trailing_mean_uses_only_prior_weeks():
    out = add_residual_momentum(_frame([3.0, 6.0, 9.0, 100.0]))
    # Week 4 sees weeks 1-3 -> mean 6.0, not anything involving 100.
    assert out["trail_resid3"].iloc[3] == pytest.approx(6.0)


def test_windows_do_not_bleed_across_players():
    a = _frame([10.0, 10.0, 10.0], gsis_id="a")
    b = _frame([-10.0, -10.0, -10.0], gsis_id="b")
    out = add_residual_momentum(pd.concat([a, b], ignore_index=True))
    ao = out[out.gsis_id == "a"]
    bo = out[out.gsis_id == "b"]
    assert ao["trail_resid3"].iloc[2] == pytest.approx(10.0)
    assert bo["trail_resid3"].iloc[2] == pytest.approx(-10.0)


def test_history_carries_across_a_season_boundary():
    """A player's week 1 should see last season, not start from nothing."""
    prev = _frame([8.0, 8.0, 8.0], season=2023)
    cur = _frame([0.0], season=2024)
    out = add_residual_momentum(pd.concat([prev, cur], ignore_index=True))
    assert out["resid_last"].iloc[-1] == pytest.approx(8.0)


def test_rows_are_returned_for_every_input_row():
    df = _frame([1.0, 2.0, 3.0, 4.0, 5.0])
    assert len(add_residual_momentum(df)) == len(df)


def test_all_declared_columns_are_produced():
    out = add_residual_momentum(_frame([1.0, 2.0, 3.0]))
    for col in RESIDUAL_MOMENTUM:
        assert col in out.columns


# --- the direction of the effect --------------------------------------------

def test_feature_is_a_fade_not_a_hot_hand():
    """Guards the intent: booming raises the feature, and the model fades it.

    If someone later 'fixes' this by inverting the sign to reward boomers, the
    measured reversion (corr -0.28; -3.9 points after two straight booms) says
    that would push predictions the wrong way.
    """
    boomer = add_residual_momentum(_frame([12.0, 15.0, 11.0, 0.0]))
    faller = add_residual_momentum(_frame([-9.0, -12.0, -8.0, 0.0]))
    assert boomer["trail_resid3"].iloc[3] > faller["trail_resid3"].iloc[3]


def test_momentum_is_zero_centred_for_a_player_who_matches_his_line():
    out = add_residual_momentum(_frame([0.0, 0.0, 0.0, 0.0]))
    assert out["trail_resid3"].iloc[3] == pytest.approx(0.0)


def test_longer_window_is_smoother_than_the_short_one():
    """A single spike moves the 3-window more than the 5-window."""
    out = add_residual_momentum(_frame([0.0, 0.0, 0.0, 30.0, 0.0, 0.0]))
    row = out.iloc[5]
    assert abs(row["trail_resid3"]) > abs(row["trail_resid5"])


@pytest.mark.parametrize("n", [1, 2, 3, 8])
def test_partial_history_still_produces_a_value(n):
    """min_periods=1: two games of history is better than nothing."""
    out = add_residual_momentum(_frame([1.0] * n))
    if n == 1:
        assert pd.isna(out["trail_resid3"].iloc[-1])
    else:
        assert not np.isnan(out["trail_resid3"].iloc[-1])
