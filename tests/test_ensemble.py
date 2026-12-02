"""Putting point models and the quantile model on comparable footing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from matchup_nightmares.backtest.lineup import SlotSpec
from matchup_nightmares.models import ensemble

SPEC = SlotSpec(counts={"WR": 2}, flex=0)


def _players(n=3):
    return pd.DataFrame(
        {
            "gsis_id": [f"p{i}" for i in range(n)],
            "player_display_name": [f"P {i}" for i in range(n)],
            "position": ["WR"] * n,
            "team": ["A"] * n,
            "opponent_team": ["B"] * n,
        }
    )


class _FakePoint:
    """Stands in for a fitted sklearn/lightgbm pipeline."""

    def __init__(self, value): self.value = value


def _point_model(name, resid, value=0.0):
    return ensemble.FittedModel(name, "point", _FakePoint(value), residuals=np.asarray(resid))


# --- what each kind of model can do -----------------------------------------

def test_only_the_quantile_model_has_a_native_distribution():
    pt = _point_model("linear", [1.0, -1.0])
    q = ensemble.FittedModel("quantile", "quantile", object())
    assert not pt.gives_native_distribution
    assert q.gives_native_distribution


def test_point_model_without_residuals_cannot_be_simulated(monkeypatch):
    model = ensemble.FittedModel("linear", "point", _FakePoint(0.0), residuals=None)
    monkeypatch.setitem(
        ensemble.POINT_MODELS, "linear",
        type("M", (), {"predict": staticmethod(lambda f, X: np.zeros(len(X)))})(),
    )
    with pytest.raises(ValueError, match="no residuals"):
        ensemble.simulate_players(model, pd.DataFrame({"a": [1.0]}), np.array([10.0]), _players(1))


# --- bootstrapping -----------------------------------------------------------

def _stub_point(monkeypatch, name="linear", pred=0.0):
    monkeypatch.setitem(
        ensemble.POINT_MODELS, name,
        type("M", (), {"predict": staticmethod(lambda f, X: np.full(len(X), pred))})(),
    )


def test_bootstrap_recentres_on_the_prediction(monkeypatch):
    _stub_point(monkeypatch, pred=2.0)
    model = _point_model("linear", [0.0, 0.0, 0.0])   # no residual spread
    feats = pd.DataFrame({"a": [1.0]})
    draws = ensemble.simulate_players(model, feats, np.array([10.0]), _players(1), n_sims=500)
    assert draws.mean() == pytest.approx(12.0)   # house_line + prediction
    assert draws.std() == pytest.approx(0.0)


def test_bootstrap_inherits_the_models_own_error_spread(monkeypatch):
    _stub_point(monkeypatch, pred=0.0)
    tight = _point_model("linear", np.random.default_rng(0).normal(0, 1, 5000))
    wide = _point_model("linear", np.random.default_rng(0).normal(0, 8, 5000))
    feats = pd.DataFrame({"a": [1.0]})
    a = ensemble.simulate_players(tight, feats, np.array([10.0]), _players(1), n_sims=8000)
    b = ensemble.simulate_players(wide, feats, np.array([10.0]), _players(1), n_sims=8000)
    assert b.std() > 4 * a.std()


def test_bootstrap_gives_every_player_the_same_spread(monkeypatch):
    """The limitation the GUI exists to show: one spread for a star and a scrub."""
    _stub_point(monkeypatch, pred=0.0)
    model = _point_model("linear", np.random.default_rng(1).normal(0, 5, 5000))
    feats = pd.DataFrame({"a": [1.0, 1.0]})
    draws = ensemble.simulate_players(
        model, feats, np.array([5.0, 25.0]), _players(2), n_sims=20000
    )
    lo, hi = draws[:, 0].std(), draws[:, 1].std()
    assert lo == pytest.approx(hi, rel=0.08)   # identical spread despite 5x the mean


def test_bootstrap_is_reproducible(monkeypatch):
    _stub_point(monkeypatch, pred=0.0)
    model = _point_model("linear", [1.0, -2.0, 3.0])
    feats = pd.DataFrame({"a": [1.0]})
    kw = {"n_sims": 200, "seed": 4}
    a = ensemble.simulate_players(model, feats, np.array([10.0]), _players(1), **kw)
    b = ensemble.simulate_players(model, feats, np.array([10.0]), _players(1), **kw)
    assert np.array_equal(a, b)


# --- comparison table --------------------------------------------------------

def test_compare_labels_how_each_distribution_was_obtained(monkeypatch):
    _stub_point(monkeypatch, pred=0.0)
    models = {"linear": _point_model("linear", [0.5, -0.5])}
    players = _players(2)
    comp = ensemble.compare_models(
        models, pd.DataFrame({"a": [1.0, 1.0]}), np.array([10.0, 10.0]),
        players, list(players.gsis_id), n_sims=500,
    )
    assert comp.iloc[0]["kind"] == "bootstrapped residuals"
    assert {"mean", "floor_p10", "ceiling_p90", "std"} <= set(comp.columns)


def test_compare_adds_win_probability_only_with_an_opponent(monkeypatch):
    _stub_point(monkeypatch, pred=0.0)
    models = {"linear": _point_model("linear", [0.0])}
    players = _players(1)
    args = (models, pd.DataFrame({"a": [1.0]}), np.array([10.0]), players, ["p0"])
    assert "p_win" not in ensemble.compare_models(*args, n_sims=200).columns
    with_opp = ensemble.compare_models(*args, opponent_totals=np.zeros(200), n_sims=200)
    assert with_opp.iloc[0]["p_win"] == 1.0


# --- lineup disagreement -----------------------------------------------------

def test_unanimous_picks_are_flagged_as_such(monkeypatch):
    _stub_point(monkeypatch, "linear", pred=0.0)
    _stub_point(monkeypatch, "gbm", pred=0.0)
    players = _players(2)
    models = {
        "linear": _point_model("linear", [0.0]),
        "gbm": _point_model("gbm", [0.0]),
    }
    picks = ensemble.model_lineups(
        models, pd.DataFrame({"a": [1.0, 1.0]}), np.array([10.0, 20.0]), players, SPEC
    )
    assert picks["unanimous"].all()   # both slots filled, no choice to make


def test_disagreement_is_surfaced(monkeypatch):
    """Models that rank players oppositely must show as contested."""
    monkeypatch.setitem(
        ensemble.POINT_MODELS, "linear",
        type("M", (), {"predict": staticmethod(lambda f, X: np.array([10.0, 0.0, 0.0]))})(),
    )
    monkeypatch.setitem(
        ensemble.POINT_MODELS, "gbm",
        type("M", (), {"predict": staticmethod(lambda f, X: np.array([0.0, 0.0, 10.0]))})(),
    )
    players = _players(3)
    models = {
        "linear": _point_model("linear", [0.0]),
        "gbm": _point_model("gbm", [0.0]),
    }
    picks = ensemble.model_lineups(
        models, pd.DataFrame({"a": [1.0] * 3}), np.zeros(3), players, SPEC
    )
    assert not picks["unanimous"].all()
