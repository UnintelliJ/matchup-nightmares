"""Is the predicted distribution honest?

A quantile model that is sharp but miscalibrated is worse than useless for
lineup decisions: it will tell you a player is a safe floor play right up until
he busts, with confidence. Two checks, and they answer different questions.

**Pinball loss** — the proper scoring rule for quantiles. Rewards being both
calibrated and sharp; a model that hedges by predicting a very wide interval
scores badly even though its coverage looks perfect.

**Empirical coverage** — of the rows where the model claimed an 80% interval,
did 80% of the outcomes actually land inside it? This is the one that catches
overconfidence, and it is the number to look at before trusting a P(boom).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def pinball_loss(actual: np.ndarray, predicted: np.ndarray, q: float) -> float:
    """Mean pinball (quantile) loss at level q. Lower is better."""
    diff = actual - predicted
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))


def pinball_table(actual: np.ndarray, qpred: pd.DataFrame) -> pd.DataFrame:
    """Pinball loss at every fitted quantile."""
    rows = []
    for col in qpred.columns:
        q = int(col[1:]) / 100.0
        rows.append({"quantile": q, "pinball": pinball_loss(actual, qpred[col].to_numpy(), q)})
    return pd.DataFrame(rows)


def coverage_table(actual: np.ndarray, qpred: pd.DataFrame) -> pd.DataFrame:
    """Marginal coverage: how often the outcome fell at or below each quantile.

    A well-calibrated q10 column should sit above 10% of outcomes.
    """
    rows = []
    for col in qpred.columns:
        q = int(col[1:]) / 100.0
        empirical = float(np.mean(actual <= qpred[col].to_numpy()))
        rows.append(
            {"quantile": q, "empirical": empirical, "error": empirical - q}
        )
    return pd.DataFrame(rows)


def interval_coverage(actual: np.ndarray, qpred: pd.DataFrame, lo: str, hi: str) -> dict:
    """Did the central interval between two quantiles contain what it claimed?"""
    q_lo, q_hi = int(lo[1:]) / 100.0, int(hi[1:]) / 100.0
    nominal = q_hi - q_lo
    inside = (actual >= qpred[lo].to_numpy()) & (actual <= qpred[hi].to_numpy())
    empirical = float(np.mean(inside))
    return {
        "interval": f"{lo}-{hi}",
        "nominal": nominal,
        "empirical": empirical,
        "error": empirical - nominal,
        "mean_width": float(np.mean(qpred[hi].to_numpy() - qpred[lo].to_numpy())),
    }


def calibration_report(actual: np.ndarray, qpred: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Everything needed to decide whether the distribution can be trusted."""
    intervals = []
    cols = list(qpred.columns)
    for lo, hi in zip(cols, reversed(cols)):
        if int(lo[1:]) < int(hi[1:]):
            intervals.append(interval_coverage(actual, qpred, lo, hi))

    return {
        "pinball": pinball_table(actual, qpred),
        "coverage": coverage_table(actual, qpred),
        "intervals": pd.DataFrame(intervals),
    }
