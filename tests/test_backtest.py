"""Split correctness and scorecard arithmetic."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from matchup_nightmares.backtest.splits import (
    METRIC_COLUMNS,
    pivot_for_display,
    season_split,
    weekly_report,
)


def _frame(seasons=(2018, 2019, 2021), weeks=(1, 2)):
    rows = []
    for s in seasons:
        for w in weeks:
            rows.append(
                {"season": s, "week": w, "fantasy_points_ppr": 10.0 + w, "house_line": 10.0}
            )
    return pd.DataFrame(rows)


def test_season_split_partitions_without_overlap():
    df = _frame()
    train, test = season_split(df, [2018, 2019], [2021])

    assert set(train["season"]) == {2018, 2019}
    assert set(test["season"]) == {2021}
    assert len(train) + len(test) == len(df)


def test_season_split_rejects_overlapping_seasons():
    with pytest.raises(ValueError, match="overlap"):
        season_split(_frame(), [2018, 2021], [2021])


def test_season_split_rejects_empty_test_split():
    with pytest.raises(ValueError, match="no rows for test"):
        season_split(_frame(), [2018], [1999])


def test_weekly_report_has_expected_columns():
    test = _frame(seasons=(2021,))
    rep = weekly_report(test, {"naive": np.zeros(len(test))})
    assert list(rep.columns) == METRIC_COLUMNS


def test_weekly_report_emits_a_row_per_week_plus_pooled():
    test = _frame(seasons=(2021,), weeks=(1, 2, 3))
    rep = weekly_report(test, {"naive": np.zeros(len(test)), "linear": np.zeros(len(test))})

    per_model = rep[rep["model"] == "naive"]
    assert len(per_model) == 4  # 3 weeks + ALL
    assert (rep["week"] == "ALL").sum() == 2  # one pooled row per model


def test_naive_metrics_reduce_to_house_line_error():
    """With a zero residual, error is exactly actual - house_line."""
    test = _frame(seasons=(2021,), weeks=(1, 2))  # actuals 11, 12 against line 10
    rep = weekly_report(test, {"naive": np.zeros(len(test))})

    pooled = rep[rep["week"] == "ALL"].iloc[0]
    assert pooled["mae"] == pytest.approx(1.5)      # |10-11|, |10-12| -> 1, 2
    assert pooled["bias"] == pytest.approx(-1.5)    # under-predicting


def test_bias_is_signed_and_direction_is_meaningful():
    test = _frame(seasons=(2021,), weeks=(1,))      # actual 11, line 10
    over = weekly_report(test, {"m": np.array([5.0])})   # predicts 15
    under = weekly_report(test, {"m": np.array([-5.0])})  # predicts 5

    assert over[over["week"] == "ALL"]["bias"].iloc[0] > 0
    assert under[under["week"] == "ALL"]["bias"].iloc[0] < 0


def test_perfect_prediction_scores_zero():
    test = _frame(seasons=(2021,), weeks=(1, 2))
    residual = (test["fantasy_points_ppr"] - test["house_line"]).to_numpy()
    rep = weekly_report(test, {"oracle": residual})

    pooled = rep[rep["week"] == "ALL"].iloc[0]
    assert pooled["mae"] == pytest.approx(0.0)
    assert pooled["rmse"] == pytest.approx(0.0)


def test_pivot_puts_each_model_in_its_own_column():
    test = _frame(seasons=(2021,), weeks=(1, 2))
    rep = weekly_report(test, {"naive": np.zeros(len(test)), "gbm": np.ones(len(test))})
    wide = pivot_for_display(rep, metric="mae")

    assert {"naive", "gbm"}.issubset(wide.columns)
    assert len(wide) == 3  # 2 weeks + pooled
