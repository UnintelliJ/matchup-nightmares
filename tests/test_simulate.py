"""Monte Carlo sampling: marginals preserved, correlation imposed correctly."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from matchup_nightmares.models import simulate


def _q(rows):
    return pd.DataFrame(rows, columns=["q05", "q10", "q25", "q50", "q75", "q90", "q95"])


def _players(specs):
    return pd.DataFrame(
        [{"gsis_id": g, "position": p, "team": t, "opponent_team": o} for g, p, t, o in specs]
    )


# --- correlation matrix ------------------------------------------------------

def test_qb_and_own_pass_catcher_are_the_correlated_pair():
    p = _players([("qb", "QB", "CIN", "CLE"), ("wr", "WR", "CIN", "CLE")])
    c = simulate.build_correlation(p)
    assert c[0, 1] == pytest.approx(simulate.CORR_QB_PASS_CATCHER, abs=1e-6)


def test_two_receivers_on_a_team_are_only_weakly_correlated():
    """Measured at +0.001 — competing for targets cancels the shared offence."""
    p = _players([("w1", "WR", "CIN", "CLE"), ("w2", "WR", "CIN", "CLE")])
    c = simulate.build_correlation(p)
    assert c[0, 1] == pytest.approx(simulate.CORR_SAME_TEAM, abs=1e-6)
    assert c[0, 1] < simulate.CORR_QB_PASS_CATCHER


def test_opposing_players_get_the_same_game_correlation():
    p = _players([("a", "WR", "CIN", "CLE"), ("b", "WR", "CLE", "CIN")])
    assert simulate.build_correlation(p)[0, 1] == pytest.approx(simulate.CORR_SAME_GAME, abs=1e-6)


def test_unrelated_players_are_independent():
    p = _players([("a", "WR", "CIN", "CLE"), ("b", "WR", "SEA", "SF")])
    assert simulate.build_correlation(p)[0, 1] == 0.0


def test_correlation_matrix_is_valid():
    p = _players([
        ("qb", "QB", "CIN", "CLE"), ("wr", "WR", "CIN", "CLE"),
        ("op", "WR", "CLE", "CIN"), ("x", "RB", "SEA", "SF"),
    ])
    c = simulate.build_correlation(p)
    assert np.allclose(c, c.T)
    assert np.allclose(np.diag(c), 1.0)
    assert np.linalg.eigvalsh(c).min() > -1e-8  # PSD, so Cholesky will work


# --- sampling ----------------------------------------------------------------

def test_samples_reproduce_the_fitted_quantiles():
    """Inverse-CDF must preserve the marginal the model actually fitted."""
    q = _q([[-8.0, -5.0, -2.0, 0.0, 2.0, 5.0, 8.0]])
    draws = simulate.sample_players(q, np.array([10.0]), n_sims=40000, correlated=False)
    got = np.percentile(draws[:, 0], [10, 50, 90])
    assert got[0] == pytest.approx(5.0, abs=0.4)    # line + q10
    assert got[1] == pytest.approx(10.0, abs=0.3)   # line + q50
    assert got[2] == pytest.approx(15.0, abs=0.4)   # line + q90


def test_house_line_shifts_the_distribution():
    q = _q([[-8.0, -5.0, -2.0, 0.0, 2.0, 5.0, 8.0]])
    lo = simulate.sample_players(q, np.array([5.0]), n_sims=8000, correlated=False)
    hi = simulate.sample_players(q, np.array([25.0]), n_sims=8000, correlated=False)
    assert hi.mean() - lo.mean() == pytest.approx(20.0, abs=0.5)


def test_sampling_clamps_rather_than_inventing_tails():
    """Nothing beyond q05/q95 was ever estimated, so nothing is drawn there."""
    q = _q([[-8.0, -5.0, -2.0, 0.0, 2.0, 5.0, 8.0]])
    d = simulate.sample_players(q, np.array([10.0]), n_sims=20000, correlated=False)
    assert d.min() >= 2.0 - 1e-9    # line + q05
    assert d.max() <= 18.0 + 1e-9   # line + q95


def test_correlation_shows_up_in_the_draws():
    q = _q([[-8.0, -5.0, -2.0, 0.0, 2.0, 5.0, 8.0]] * 2)
    p = _players([("qb", "QB", "CIN", "CLE"), ("wr", "WR", "CIN", "CLE")])
    d = simulate.sample_players(q, np.array([10.0, 10.0]), p, n_sims=40000)
    observed = np.corrcoef(d[:, 0], d[:, 1])[0, 1]
    assert observed > 0.1   # imposed 0.20; the copula attenuates it slightly


def test_correlation_widens_a_sum_but_not_its_mean():
    q = _q([[-8.0, -5.0, -2.0, 0.0, 2.0, 5.0, 8.0]] * 2)
    p = _players([("qb", "QB", "CIN", "CLE"), ("wr", "WR", "CIN", "CLE")])
    ind = simulate.sample_players(q, np.array([10.0, 10.0]), p, n_sims=40000,
                                  correlated=False).sum(axis=1)
    cor = simulate.sample_players(q, np.array([10.0, 10.0]), p, n_sims=40000).sum(axis=1)
    assert cor.std() > ind.std()
    assert cor.mean() == pytest.approx(ind.mean(), abs=0.4)


def test_sampling_is_reproducible():
    q = _q([[-8.0, -5.0, -2.0, 0.0, 2.0, 5.0, 8.0]])
    a = simulate.sample_players(q, np.array([10.0]), n_sims=500, seed=7, correlated=False)
    b = simulate.sample_players(q, np.array([10.0]), n_sims=500, seed=7, correlated=False)
    assert np.array_equal(a, b)


# --- summaries ---------------------------------------------------------------

def test_summarise_reports_win_probability():
    totals = np.arange(0.0, 100.0)
    s = simulate.summarise_total(totals, opponent_mean=49.5)
    assert s["p_beat_opponent"] == pytest.approx(0.5, abs=0.02)
    assert s["median"] == pytest.approx(49.5, abs=0.6)


def test_season_counts_wins_per_simulation():
    weekly = np.array([[10.0, 20.0, 30.0], [5.0, 5.0, 5.0]])
    opp = np.full_like(weekly, 15.0)
    rec = simulate.simulate_season(weekly, opp)
    assert rec["weeks"] == 3
    assert rec["mean_wins"] == pytest.approx(1.0)   # 2 wins, then 0


def test_season_win_distribution_sums_to_one():
    rng = np.random.default_rng(0)
    weekly = rng.normal(110, 20, (2000, 14))
    opp = np.full_like(weekly, 108.0)
    rec = simulate.simulate_season(weekly, opp)
    assert rec["win_distribution"].sum() == pytest.approx(1.0)
    assert len(rec["win_distribution"]) == 15


def test_season_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="shape mismatch"):
        simulate.simulate_season(np.zeros((10, 3)), np.zeros((10, 4)))
