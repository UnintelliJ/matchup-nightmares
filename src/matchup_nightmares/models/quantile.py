"""Conditional quantiles of the residual — the terminal model.

Boom and bust are questions about the tails of a distribution, and a point
estimate has no tails. Roughly a third of the residual variance here is
touchdown luck, so the honest output is not "11.2 points" but the shape of the
distribution 11.2 sits in the middle of. Two players projected identically can
be a safe flex and a tournament dart, and only the spread tells them apart.

One separate model is fitted per quantile, each minimising pinball loss at its
own level. That means nothing forces q10 <= q50 <= q90 — independently fitted
quantiles can cross, especially in sparse regions. Crossing is repaired after
the fact by sorting each row, which is the standard fix and cannot make
calibration worse: sorting a set of predictions leaves the multiset unchanged
while guaranteeing a valid CDF.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from matchup_nightmares.models import _pipeline

NAME = "quantile"

# Dense in the tails, because that is where boom/bust lives. The median is
# included so this can also be read as a point predictor.
QUANTILES: tuple[float, ...] = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)


def fit(
    X: pd.DataFrame,
    y: pd.Series,
    quantiles: tuple[float, ...] = QUANTILES,
    sample_weight: np.ndarray | None = None,
) -> dict:
    """One LightGBM quantile regressor per level.

    ``sample_weight`` lets the caller discount older rows — see
    ``models.weights.recency``. It is applied identically at every quantile, so
    it shifts where the whole distribution is estimated from rather than
    reshaping it.
    """
    models = {}
    for q in quantiles:
        est = LGBMRegressor(
            objective="quantile",
            alpha=q,
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=40,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=0,
            verbose=-1,
        )
        pipe = _pipeline.build(est, X)
        pipe.fit(X, y, est__sample_weight=sample_weight)
        models[q] = pipe
    return models


def predict(models: dict, X: pd.DataFrame) -> pd.DataFrame:
    """Predicted residual at each quantile, one column per level.

    Rows are sorted across quantiles to repair crossing.
    """
    quantiles = sorted(models)
    raw = np.column_stack([models[q].predict(X) for q in quantiles])
    repaired = np.sort(raw, axis=1)
    return pd.DataFrame(repaired, columns=[f"q{int(q * 100):02d}" for q in quantiles], index=X.index)


def crossing_rate(models: dict, X: pd.DataFrame) -> float:
    """Fraction of rows where the raw quantiles were out of order.

    Reported rather than hidden: a high rate means the quantile fits disagree
    with each other and the distribution should not be trusted.
    """
    quantiles = sorted(models)
    raw = np.column_stack([models[q].predict(X) for q in quantiles])
    return float(np.mean((np.diff(raw, axis=1) < 0).any(axis=1)))


def _quantile_levels(columns) -> np.ndarray:
    return np.array([int(c[1:]) / 100.0 for c in columns])


def prob_below(qpred: pd.DataFrame, threshold: np.ndarray | float) -> np.ndarray:
    """P(residual <= threshold), read off the fitted quantile curve.

    Linear interpolation between adjacent quantiles. Outside the fitted range
    the result is clamped to the outermost level rather than extrapolated —
    claiming to know P(x) beyond q05/q95 would be inventing tail mass we never
    estimated.
    """
    levels = _quantile_levels(qpred.columns)
    values = qpred.to_numpy()
    thresh = np.broadcast_to(np.asarray(threshold, dtype=float), (len(qpred),))

    out = np.empty(len(qpred), dtype=float)
    for i in range(len(qpred)):
        out[i] = float(np.interp(thresh[i], values[i], levels))
    return out


def prob_over(qpred: pd.DataFrame, threshold: np.ndarray | float = 0.0) -> np.ndarray:
    """P(residual > threshold) — i.e. P(beats the house line) when threshold=0."""
    return 1.0 - prob_below(qpred, threshold)


def expected_value(qpred: pd.DataFrame) -> np.ndarray:
    """Mean of the fitted distribution, by integrating its quantile curve.

    The mean of a distribution is the integral of its quantile function over
    [0, 1]. Only levels q05..q95 are estimated, so the tails beyond them are
    held flat at the end quantiles rather than extrapolated — the same clamp
    the simulator uses, and conservative for exactly the skew being measured.
    """
    levels = np.array([int(c[1:]) / 100.0 for c in qpred.columns], dtype=float)
    curve = qpred.to_numpy(dtype=float)
    grid = np.concatenate(([0.0], levels, [1.0]))
    values = np.column_stack([curve[:, 0], curve, curve[:, -1]])
    return np.trapezoid(values, grid, axis=1)


def summarise(
    qpred: pd.DataFrame,
    house_line: np.ndarray,
    boom: float = 5.0,
    bust: float = -5.0,
    ceiling_points: float = 20.0,
    dud_points: float = 5.0,
) -> pd.DataFrame:
    """Turn quantile predictions into the numbers a lineup decision needs.

    Two kinds of probability, and conflating them makes the output unreadable:

    ``p_boom``/``p_bust`` are *relative to the house line* — did the player beat
    his own recent form by ``boom`` points. Useful for judging the model against
    a baseline, confusing on screen, because a player can project 10.9 and still
    carry a 58% bust probability when his trailing average is 16.

    ``p_ceiling``/``p_dud`` are *absolute* — will he score 20+, or under 5. This
    is the question a manager actually asks when choosing a flex, and it needs
    no reference to a line the reader cannot see.
    """
    median = qpred["q50"].to_numpy()
    expected = expected_value(qpred) + house_line
    lo, hi = qpred["q10"].to_numpy(), qpred["q90"].to_numpy()
    return pd.DataFrame(
        {
            "proj_points": house_line + median,
            # The median is what a projection means; the expected value is what
            # a lineup TOTAL is made of. They differ because fantasy scoring is
            # right-skewed — a player with a long tail is worth more to a sum
            # than his median suggests — so both are reported and the caller
            # picks the one that matches the question.
            "expected_points": expected,
            "floor_p10": house_line + lo,
            "ceiling_p90": house_line + hi,
            "spread_p10_p90": hi - lo,
            "p_over_line": prob_over(qpred, 0.0),
            "p_boom": prob_over(qpred, boom),
            "p_bust": prob_below(qpred, bust),
            # Absolute thresholds: convert points into a residual cut-off first.
            "p_ceiling": prob_over(qpred, ceiling_points - house_line),
            "p_dud": prob_below(qpred, dud_points - house_line),
        },
        index=qpred.index,
    )
