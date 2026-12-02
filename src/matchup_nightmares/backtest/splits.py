"""Season splits and the week-by-week scorecard.

Metrics are reported in points space, not residual space. The models are fitted
on the residual, but "how far off were we, in fantasy points" is the question
worth answering, and it keeps naive comparable — its prediction reduces exactly
to the house line.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

METRIC_COLUMNS = ["season", "week", "model", "n", "mae", "rmse", "bias"]


def season_split(
    df: pd.DataFrame, train_seasons: list[int], test_seasons: list[int]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by season, refusing any overlap between train and test."""
    overlap = set(train_seasons) & set(test_seasons)
    if overlap:
        raise ValueError(f"train and test seasons overlap: {sorted(overlap)}")

    train = df[df["season"].isin(train_seasons)].copy()
    test = df[df["season"].isin(test_seasons)].copy()
    if train.empty:
        raise ValueError(f"no rows for train seasons {train_seasons}")
    if test.empty:
        raise ValueError(f"no rows for test seasons {test_seasons}")
    return train, test


def _metrics(pred_points: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    err = pred_points - actual
    return {
        "n": len(err),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        # Signed, so systematic over- or under-prediction stays visible instead
        # of being averaged away by MAE.
        "bias": float(np.mean(err)),
    }


def weekly_report(
    test: pd.DataFrame,
    predictions: dict[str, np.ndarray],
    actual_col: str = "fantasy_points_ppr",
    house_line_col: str = "house_line",
) -> pd.DataFrame:
    """Per-week and pooled metrics for every model, in points space."""
    actual = test[actual_col].to_numpy()
    line = test[house_line_col].to_numpy()

    rows = []
    for name, residual in predictions.items():
        pred_points = line + np.asarray(residual)
        frame = test.assign(_pred=pred_points, _actual=actual)

        for (season, week), grp in frame.groupby(["season", "week"], sort=True):
            rows.append(
                {"season": int(season), "week": int(week), "model": name,
                 **_metrics(grp["_pred"].to_numpy(), grp["_actual"].to_numpy())}
            )
        rows.append({"season": "ALL", "week": "ALL", "model": name,
                     **_metrics(pred_points, actual)})

    return pd.DataFrame(rows)[METRIC_COLUMNS]


def pivot_for_display(report: pd.DataFrame, metric: str = "mae") -> pd.DataFrame:
    """One row per week, one column per model, for side-by-side reading."""
    wide = report.pivot_table(
        index=["season", "week"], columns="model", values=metric, sort=False
    )
    return wide.reset_index()
