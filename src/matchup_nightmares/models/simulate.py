"""Monte Carlo over the fitted quantile curves.

The quantile model already gives each player a calibrated *marginal*
distribution. What it cannot give is a **lineup total**, because a sum of
random variables depends on how they move together — and two of your starters
being the same team's quarterback and receiver is not the same bet as two
unrelated players with identical projections.

Sampling works by inverse-CDF: draw a uniform, read the player's fitted
quantile curve at that point. That inherits the model's calibration rather than
assuming a shape — the 80% interval was measured at 78.9% coverage, so 80% of
draws land inside it by construction.

Correlation is imposed with a Gaussian copula: draw correlated normals, push
them through the normal CDF to get correlated uniforms, then invert each
player's own curve. The marginals are preserved exactly; only the dependence
between them changes.

The correlation values are measured, not assumed (2018-2025 residuals):

    same team, QB + WR       +0.202     <- the only one that matters
    same team, any position  +0.041
    same team, WR + WR       +0.001     competing for targets cancels the
    same team, RB + RB       -0.024     shared-offence boost
    opposing, same game      +0.021

So stacking is the one structural effect worth modelling. Everything else is
close enough to independent that a diagonal covariance would do.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

# Measured on 2018-2025 residuals. See the module docstring.
CORR_QB_PASS_CATCHER = 0.20
CORR_SAME_TEAM = 0.04
CORR_SAME_GAME = 0.02

PASS_CATCHERS = ("WR", "TE")


def build_correlation(players: pd.DataFrame) -> np.ndarray:
    """Correlation matrix for one slate of players.

    ``players`` needs position, team and opponent_team. The matrix is built
    from the measured pair correlations above and then nudged to the nearest
    positive-semidefinite matrix, because a hand-assembled correlation matrix
    is not guaranteed to be one and Cholesky will refuse it.
    """
    n = len(players)
    pos = players["position"].to_numpy()
    team = players["team"].to_numpy()
    opp = players["opponent_team"].to_numpy()

    corr = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            if team[i] == team[j]:
                stack = (pos[i] == "QB" and pos[j] in PASS_CATCHERS) or (
                    pos[j] == "QB" and pos[i] in PASS_CATCHERS
                )
                rho = CORR_QB_PASS_CATCHER if stack else CORR_SAME_TEAM
            elif team[i] == opp[j]:
                rho = CORR_SAME_GAME
            else:
                rho = 0.0
            corr[i, j] = corr[j, i] = rho

    return _nearest_psd(corr)


def _nearest_psd(a: np.ndarray) -> np.ndarray:
    """Clip negative eigenvalues away, then restore a unit diagonal."""
    vals, vecs = np.linalg.eigh((a + a.T) / 2.0)
    vals = np.clip(vals, 1e-8, None)
    out = vecs @ np.diag(vals) @ vecs.T
    d = np.sqrt(np.diag(out))
    return out / np.outer(d, d)


def sample_players(
    qpred: pd.DataFrame,
    house_line: np.ndarray,
    players: pd.DataFrame | None = None,
    n_sims: int = 10_000,
    seed: int = 0,
    correlated: bool = True,
) -> np.ndarray:
    """Simulated fantasy points, shape (n_sims, n_players).

    ``qpred`` is the quantile frame from ``models.quantile.predict``; the row
    order must match ``house_line`` and ``players``.
    """
    levels = np.array([int(c[1:]) / 100.0 for c in qpred.columns])
    curves = qpred.to_numpy()
    n = len(qpred)
    rng = np.random.default_rng(seed)

    if correlated and players is not None and n > 1:
        chol = np.linalg.cholesky(build_correlation(players))
        z = rng.standard_normal((n_sims, n)) @ chol.T
        u = norm.cdf(z)
    else:
        u = rng.random((n_sims, n))

    out = np.empty((n_sims, n))
    for i in range(n):
        # Interpolating the fitted curve clamps outside q05/q95 rather than
        # extrapolating a tail the model never estimated.
        out[:, i] = np.interp(u[:, i], levels, curves[i]) + house_line[i]
    return out


def simulate_lineup(
    qpred: pd.DataFrame,
    house_line: np.ndarray,
    players: pd.DataFrame,
    chosen: list[str],
    n_sims: int = 10_000,
    seed: int = 0,
    correlated: bool = True,
) -> np.ndarray:
    """Distribution of one lineup's weekly total."""
    mask = players["gsis_id"].isin(chosen).to_numpy()
    draws = sample_players(
        qpred[mask], house_line[mask], players[mask], n_sims=n_sims, seed=seed,
        correlated=correlated,
    )
    return draws.sum(axis=1)


def summarise_total(totals: np.ndarray, opponent_mean: float | None = None) -> dict:
    """Readable summary of a simulated lineup total."""
    out = {
        "mean": float(totals.mean()),
        "median": float(np.median(totals)),
        "p10": float(np.percentile(totals, 10)),
        "p90": float(np.percentile(totals, 90)),
        "std": float(totals.std()),
    }
    if opponent_mean is not None:
        out["p_beat_opponent"] = float((totals > opponent_mean).mean())
    return out


def simulate_season(
    weekly_totals: np.ndarray,
    opponent_totals: np.ndarray,
    n_sims: int | None = None,
) -> dict:
    """Season record from per-week simulated totals.

    ``weekly_totals`` and ``opponent_totals`` are (n_sims, n_weeks). Weeks are
    treated as independent, which is right for the scoring itself — the
    week-to-week correlation of a player's residual is *negative* (-0.28,
    mean reversion), so assuming independence is if anything conservative
    about a hot streak persisting.
    """
    if weekly_totals.shape != opponent_totals.shape:
        raise ValueError(
            f"shape mismatch: {weekly_totals.shape} vs {opponent_totals.shape}"
        )
    wins = (weekly_totals > opponent_totals).sum(axis=1)
    n_weeks = weekly_totals.shape[1]
    return {
        "weeks": n_weeks,
        "mean_wins": float(wins.mean()),
        "p10_wins": float(np.percentile(wins, 10)),
        "p90_wins": float(np.percentile(wins, 90)),
        "p_winning_record": float((wins > n_weeks / 2).mean()),
        "win_distribution": np.bincount(wins, minlength=n_weeks + 1) / len(wins),
    }
