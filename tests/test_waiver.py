"""Waiver value is marginal, not absolute."""

from __future__ import annotations

import pandas as pd
import pytest

from matchup_nightmares.backtest.lineup import SlotSpec
from matchup_nightmares.models import waiver

SPEC = SlotSpec(counts={"QB": 1, "WR": 2}, flex=0)


def _players(specs):
    return pd.DataFrame(
        [
            {"gsis_id": g, "player_display_name": n, "position": p,
             "team": "X", "proj_points": v, "floor_p10": v - 5, "ceiling_p90": v + 5,
             "percent_owned": own, "injury_status": inj}
            for g, n, p, v, own, inj in specs
        ]
    )


def _roster():
    return _players([
        ("qb", "My QB", "QB", 18.0, 100, "ACTIVE"),
        ("w1", "My WR1", "WR", 16.0, 100, "ACTIVE"),
        ("w2", "My WR2", "WR", 8.0, 100, "ACTIVE"),
        ("b1", "My Bench", "WR", 3.0, 100, "ACTIVE"),
    ])


# --- the central idea --------------------------------------------------------

def test_a_free_agent_who_does_not_start_is_worth_nothing():
    """A 17-point QB behind an 18-point QB adds zero. Only one starts."""
    fa = _players([("fa", "Backup QB", "QB", 17.0, 5, "ACTIVE")])
    t = waiver.rank_waivers(_roster(), fa, SPEC)[0]
    assert t.proj_points == 17.0        # high projection
    assert t.lineup_gain == pytest.approx(0.0)   # zero value
    assert not t.would_start
    assert not t.worth_a_claim


def test_value_is_the_improvement_to_the_starting_lineup():
    """Replacing an 8-point starter with a 14-point player gains 6."""
    fa = _players([("fa", "Good WR", "WR", 14.0, 20, "ACTIVE")])
    t = waiver.rank_waivers(_roster(), fa, SPEC)[0]
    assert t.lineup_gain == pytest.approx(6.0)
    assert t.would_start
    assert t.worth_a_claim


def test_gain_is_net_of_the_player_you_must_drop():
    """Adding costs a roster spot; the drop is priced in, not ignored."""
    fa = _players([("fa", "Good WR", "WR", 14.0, 20, "ACTIVE")])
    t = waiver.rank_waivers(_roster(), fa, SPEC)[0]
    assert t.drop_candidate == "My Bench"   # the worst non-starter


def test_ranking_is_by_gain_not_by_projection():
    """A high projection at a deep position loses to a modest one at a hole."""
    fa = _players([
        ("big", "Elite QB", "QB", 19.0, 50, "ACTIVE"),   # +1 over my QB
        ("fill", "Decent WR", "WR", 14.0, 10, "ACTIVE"),  # +6 over my WR2
    ])
    ranked = waiver.rank_waivers(_roster(), fa, SPEC)
    assert ranked[0].name == "Decent WR"
    assert ranked[0].proj_points < ranked[1].proj_points


def test_positions_the_league_never_starts_are_excluded():
    fa = _players([("k", "A Kicker", "K", 40.0, 90, "ACTIVE")])
    assert waiver.rank_waivers(_roster(), fa, SPEC) == []


def test_marginal_gain_is_never_negative():
    """Adding a bad player cannot make the optimal lineup worse."""
    fa = _players([("bad", "Bad WR", "WR", 0.5, 0, "ACTIVE")])
    assert waiver.rank_waivers(_roster(), fa, SPEC)[0].lineup_gain >= -1e-9


def test_tiny_gains_are_not_worth_a_claim():
    fa = _players([("edge", "Marginal", "WR", 8.2, 5, "ACTIVE")])
    t = waiver.rank_waivers(_roster(), fa, SPEC)[0]
    assert 0 < t.lineup_gain < 0.5
    assert not t.worth_a_claim


def test_injury_status_is_carried_to_the_recommendation():
    fa = _players([("fa", "Hurt WR", "WR", 14.0, 20, "QUESTIONABLE")])
    assert waiver.rank_waivers(_roster(), fa, SPEC)[0].injury_status == "QUESTIONABLE"


def test_limit_caps_the_list():
    fa = _players([(f"f{i}", f"P {i}", "WR", 10.0 - i * 0.1, 1, "ACTIVE") for i in range(30)])
    assert len(waiver.rank_waivers(_roster(), fa, SPEC, limit=5)) == 5


# --- positional need ---------------------------------------------------------

def test_positional_need_finds_the_weakest_started_slot():
    need = waiver.positional_need(_roster(), SPEC)
    weakest = need.iloc[0]
    assert weakest["position"] == "WR"
    assert weakest["weakest"] == pytest.approx(8.0)
    assert weakest["weakest_player"] == "My WR2"


def test_positional_need_ignores_the_bench():
    """The 3-point bench receiver is not the hole; the 8-point starter is."""
    need = waiver.positional_need(_roster(), SPEC)
    assert need["weakest"].min() == pytest.approx(8.0)


def test_worst_droppable_never_picks_a_starter():
    assert waiver.worst_droppable(_roster(), SPEC) == "My Bench"


def test_worst_droppable_with_no_bench_returns_none():
    tight = _players([
        ("qb", "QB", "QB", 18.0, 100, "ACTIVE"),
        ("w1", "W1", "WR", 16.0, 100, "ACTIVE"),
        ("w2", "W2", "WR", 8.0, 100, "ACTIVE"),
    ])
    assert waiver.worst_droppable(tight, SPEC) is None


def test_zero_gain_ties_are_ordered_by_projection():
    """Most of the pool gains nothing; ESPN's own order is not a ranking."""
    spec = SlotSpec(counts={"QB": 1}, flex=0, flex_positions=())
    roster = pd.DataFrame([
        {"gsis_id": "a", "player_display_name": "Your QB", "position": "QB", "proj_points": 25.0},
        {"gsis_id": "b", "player_display_name": "Bench", "position": "QB", "proj_points": 1.0},
    ])
    available = pd.DataFrame([
        {"gsis_id": "x", "player_display_name": "Worse QB", "position": "QB", "proj_points": 8.0},
        {"gsis_id": "y", "player_display_name": "Better QB", "position": "QB", "proj_points": 20.0},
    ])
    ranked = waiver.rank_waivers(roster, available, spec)
    assert all(t.lineup_gain == 0.0 for t in ranked)   # neither beats a 25-point starter
    assert [t.name for t in ranked] == ["Better QB", "Worse QB"]


def test_ties_surface_the_position_you_are_weakest_at():
    """QBs outscore everyone; a raw-projection tie-break hides a WR who is close."""
    spec = SlotSpec(counts={"QB": 1, "WR": 1}, flex=0, flex_positions=())
    roster = pd.DataFrame([
        {"gsis_id": "a", "player_display_name": "Elite QB", "position": "QB", "proj_points": 24.0},
        {"gsis_id": "b", "player_display_name": "Weak WR", "position": "WR", "proj_points": 11.0},
    ])
    available = pd.DataFrame([
        {"gsis_id": "x", "player_display_name": "Backup QB", "position": "QB", "proj_points": 18.0},
        {"gsis_id": "y", "player_display_name": "Near WR", "position": "WR", "proj_points": 10.5},
    ])
    ranked = waiver.rank_waivers(roster, available, spec)
    assert all(t.lineup_gain == 0.0 for t in ranked)
    # The WR is 0.5 off a starting spot; the QB is 6 off. The WR ranks first.
    assert ranked[0].name == "Near WR"
