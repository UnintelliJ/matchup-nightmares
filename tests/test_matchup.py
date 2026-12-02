"""Head-to-head simulation and lineup-option comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from matchup_nightmares.backtest.lineup import SlotSpec
from matchup_nightmares.models import matchup as mu

SPEC = SlotSpec(counts={"QB": 1, "WR": 2}, flex=1, flex_positions=("WR",))


def _pool(specs):
    return pd.DataFrame(
        [
            {"gsis_id": g, "player_display_name": n, "position": p,
             "team": t, "opponent_team": o, "proj_points": v}
            for g, n, p, t, o, v in specs
        ]
    )


# --- head to head ------------------------------------------------------------

def test_win_probability_from_two_distributions():
    mine = np.full(1000, 110.0)
    theirs = np.full(1000, 100.0)
    assert mu.head_to_head(mine, theirs)["p_win"] == 1.0


def test_margin_spread_exceeds_either_side():
    """Both totals move, which is why comparing to their mean overstates things."""
    rng = np.random.default_rng(0)
    mine = rng.normal(115, 20, 40000)
    theirs = rng.normal(110, 20, 40000)
    h = mu.head_to_head(mine, theirs)
    assert h["margin_std"] > h["my_std"]
    assert h["margin_std"] > h["their_std"]
    # sqrt(2) * 20 for independent equal variances
    assert h["margin_std"] == pytest.approx(28.3, abs=1.0)


def test_comparing_to_a_fixed_number_overstates_certainty():
    """The bug this guards against: treating the opponent as a constant."""
    rng = np.random.default_rng(1)
    mine = rng.normal(120, 20, 40000)
    theirs = rng.normal(105, 20, 40000)
    vs_dist = mu.head_to_head(mine, theirs)["p_win"]
    vs_mean = float((mine > theirs.mean()).mean())
    assert vs_mean > vs_dist   # a constant opponent looks more beatable


def test_head_to_head_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="sim counts differ"):
        mu.head_to_head(np.zeros(10), np.zeros(11))


# --- candidate lineups -------------------------------------------------------

def test_candidates_start_from_the_projection_optimum():
    pool = _pool([
        ("q", "Q Back", "QB", "A", "B", 20.0),
        ("w1", "W One", "WR", "A", "B", 18.0),
        ("w2", "W Two", "WR", "C", "D", 15.0),
        ("w3", "W Three", "WR", "E", "F", 12.0),
        ("w4", "W Four", "WR", "G", "H", 3.0),
    ])
    opts = mu.candidate_lineups(pool, SPEC)
    assert opts[0][0].startswith("optimal")
    assert set(opts[0][1]) == {"q", "w1", "w2", "w3"}


def test_cheapest_sacrifices_are_offered_first():
    """A live decision is a small projection give-up, not an obvious downgrade."""
    pool = _pool([
        ("q", "Q Back", "QB", "A", "B", 20.0),
        ("w1", "W One", "WR", "A", "B", 18.0),
        ("w2", "W Two", "WR", "C", "D", 15.0),
        ("w3", "W Three", "WR", "E", "F", 12.0),
        ("close", "Close Call", "WR", "G", "H", 11.5),
        ("bad", "Bad Option", "WR", "I", "J", 1.0),
    ])
    opts = mu.candidate_lineups(pool, SPEC)
    labels = [o[0] for o in opts]
    assert "Call" in labels[1]    # label uses the surname; the 0.5-pt swap is first
    assert "Option" not in labels[1]


def test_candidates_are_all_legal():
    pool = _pool([
        ("q", "Q Back", "QB", "A", "B", 20.0),
        ("q2", "Q Two", "QB", "C", "D", 19.0),
        ("w1", "W One", "WR", "A", "B", 18.0),
        ("w2", "W Two", "WR", "C", "D", 15.0),
        ("w3", "W Three", "WR", "E", "F", 12.0),
    ])
    for _label, ids in mu.candidate_lineups(pool, SPEC):
        chosen = pool[pool.gsis_id.isin(ids)]
        assert (chosen.position == "QB").sum() == 1   # never two QBs


def test_candidate_limit_is_respected():
    pool = _pool([("q", "Q", "QB", "A", "B", 20.0)] + [
        (f"w{i}", f"W {i}", "WR", "X", "Y", 20.0 - i) for i in range(10)
    ])
    assert len(mu.candidate_lineups(pool, SPEC, limit=5)) <= 5


# --- comparison and recommendation -------------------------------------------

def _qframe(n):
    return pd.DataFrame(
        [[-8.0, -5.0, -2.0, 0.0, 2.0, 5.0, 8.0]] * n,
        columns=["q05", "q10", "q25", "q50", "q75", "q90", "q95"],
    )


def test_compare_reports_floor_and_ceiling_per_option():
    pool = _pool([
        ("q", "Q Back", "QB", "A", "B", 20.0),
        ("w1", "W One", "WR", "A", "B", 18.0),
        ("w2", "W Two", "WR", "C", "D", 15.0),
        ("w3", "W Three", "WR", "E", "F", 12.0),
    ])
    q = _qframe(len(pool))
    res = mu.compare_lineups(q, pool.proj_points.to_numpy(), pool,
                             [("all", list(pool.gsis_id))], n_sims=4000)
    o = res[0]
    assert o.floor_p10 < o.mean < o.ceiling_p90


def test_recommend_surfaces_the_tradeoff():
    opts = [
        mu.LineupOption("safe", ("a",), mean=100, floor_p10=90, ceiling_p90=110, std=6, p_win=0.4),
        mu.LineupOption("swingy", ("b",), mean=100, floor_p10=70, ceiling_p90=140, std=20, p_win=0.6),
    ]
    picks = mu.recommend(opts)
    assert picks["highest floor"].label == "safe"
    assert picks["highest ceiling"].label == "swingy"
    assert picks["best win chance"].label == "swingy"


def test_recommend_omits_win_chance_without_an_opponent():
    opts = [mu.LineupOption("a", ("a",), 100, 90, 110, 6, None)]
    assert "best win chance" not in mu.recommend(opts)


def test_recommend_handles_no_options():
    assert mu.recommend([]) == {}


@pytest.mark.parametrize("full, short", [
    ("Kenneth Walker III", "K. Walker"),
    ("Mike Washington Jr.", "M. Washington"),
    ("Jameson Williams", "J. Williams"),
    ("Odell Beckham Jr.", "O. Beckham"),
    ("Cher", "Cher"),
])
def test_short_name_never_reduces_to_a_suffix(full, short):
    assert mu.short_name(full) == short
