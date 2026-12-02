"""Lineup selection and the fairness of the baseline it is judged against."""

from __future__ import annotations

import pandas as pd
import pytest

from matchup_nightmares.backtest.lineup import (
    SlotSpec,
    best_lineup,
    run_lineup_backtest,
    summarise_lineup_backtest,
)

SPEC = SlotSpec(counts={"WR": 2, "TE": 1}, flex=1, flex_positions=("WR", "TE"))


def _pool(rows):
    return pd.DataFrame(rows, columns=["gsis_id", "position", "proj", "actual"])


def test_slot_spec_total_counts_flex():
    assert SPEC.total == 4


def test_best_lineup_takes_the_top_of_each_position():
    pool = _pool([
        ("a", "WR", 20, 0), ("b", "WR", 15, 0), ("c", "WR", 5, 0),
        ("d", "TE", 10, 0), ("e", "TE", 2, 0),
    ])
    chosen, val = best_lineup(pool, SPEC, "proj")
    # 2 WR (a,b) + 1 TE (d) + flex: best remaining WR/TE is TE e (5) vs WR c (5)
    assert {"a", "b", "d"}.issubset(set(chosen))
    assert len(chosen) == 4
    assert val == pytest.approx(50.0)


def test_flex_can_take_a_second_te_when_it_scores_more():
    pool = _pool([
        ("w1", "WR", 10, 0), ("w2", "WR", 9, 0), ("w3", "WR", 1, 0),
        ("t1", "TE", 8, 0), ("t2", "TE", 7, 0),
    ])
    chosen, _ = best_lineup(pool, SPEC, "proj")
    assert "t2" in chosen and "w3" not in chosen


def test_best_lineup_handles_a_short_pool():
    pool = _pool([("a", "WR", 10, 0), ("b", "TE", 5, 0)])
    chosen, val = best_lineup(pool, SPEC, "proj")
    assert len(chosen) == 2
    assert val == pytest.approx(15.0)


def test_best_lineup_on_empty_pool():
    chosen, val = best_lineup(_pool([]), SPEC, "proj")
    assert chosen == [] and val == 0.0


# --- the baseline-fairness property ----------------------------------------

def _preds(rows):
    return pd.DataFrame(
        rows,
        columns=["gsis_id", "season", "week", "position",
                 "proj_points", "house_line", "fantasy_points_ppr"],
    )


def test_naive_fills_slots_that_the_literal_starters_cannot():
    """The bug this guards: literal under-fills on a bye, inflating the model.

    Only two named starters play, but four roster players are available. The
    naive lineup must still field four, so the model is not silently compared
    against a two-man lineup.
    """
    rows = [
        ("s1", 2025, 1, "WR", 10, 10, 12),
        ("s2", 2025, 1, "TE", 8, 8, 9),
        ("b1", 2025, 1, "WR", 7, 7, 20),
        ("b2", 2025, 1, "WR", 6, 6, 15),
    ]
    roster = {"s1": "S1", "s2": "S2", "b1": "B1", "b2": "B2"}
    # s3/s4 are named starters but did not play at all.
    rep = run_lineup_backtest(_preds(rows), roster, ["s1", "s2", "s3", "s4"], SPEC, 2025)

    row = rep.iloc[0]
    assert row["starters_up"] == 2
    assert row["literal_pts"] == pytest.approx(21.0)   # only s1 + s2
    assert row["naive_pts"] == pytest.approx(56.0)     # all four filled
    assert row["naive_pts"] > row["literal_pts"]


def test_model_and_naive_field_the_same_number_of_players():
    rows = [
        ("a", 2025, 1, "WR", 10, 1, 5),
        ("b", 2025, 1, "WR", 9, 2, 5),
        ("c", 2025, 1, "WR", 8, 3, 5),
        ("d", 2025, 1, "TE", 7, 4, 5),
        ("e", 2025, 1, "TE", 6, 5, 5),
    ]
    roster = {k: k for k, *_ in rows}
    rep = run_lineup_backtest(_preds(rows), roster, ["a"], SPEC, 2025)
    # Every player scores 5, so identical slot counts must give identical totals
    # even though proj and house_line rank them in opposite orders.
    assert rep.iloc[0]["naive_pts"] == pytest.approx(rep.iloc[0]["model_pts"])


def test_hindsight_is_an_upper_bound():
    rows = [
        ("a", 2025, 1, "WR", 10, 10, 1),
        ("b", 2025, 1, "WR", 9, 9, 2),
        ("c", 2025, 1, "WR", 1, 1, 30),
        ("d", 2025, 1, "TE", 5, 5, 4),
    ]
    roster = {k: k for k, *_ in rows}
    rep = run_lineup_backtest(_preds(rows), roster, ["a", "b", "d"], SPEC, 2025)
    r = rep.iloc[0]
    assert r["hindsight_pts"] >= r["model_pts"]
    assert r["hindsight_pts"] >= r["naive_pts"]
    assert r["hindsight_pts"] >= r["literal_pts"]


def test_summary_measures_gain_against_naive_not_literal():
    rep = pd.DataFrame(
        {
            "literal_pts": [10.0, 10.0],
            "naive_pts": [20.0, 20.0],
            "model_pts": [25.0, 15.0],
            "hindsight_pts": [30.0, 30.0],
            "model_vs_naive": [5.0, -5.0],
        }
    )
    s = summarise_lineup_backtest(rep)
    assert s["model_gain"] == pytest.approx(0.0)       # +5 and -5 cancel
    assert s["winnable_gain"] == pytest.approx(20.0)   # 60 - 40
    assert s["weeks_model_better"] == 1
    assert s["weeks_model_worse"] == 1


# --- slot labelling ---------------------------------------------------------

def test_assign_slots_labels_by_position_not_by_score():
    """The bug: labels were dealt out by projection rank, so a RB showed as QB."""
    from matchup_nightmares.backtest.lineup import assign_slots

    pool = pd.DataFrame(
        {
            "gsis_id": ["rb", "qb", "wr"],
            "position": ["RB", "QB", "WR"],
            "proj": [30.0, 10.0, 20.0],   # RB outscores the QB
        }
    )
    spec = SlotSpec(counts={"QB": 1, "RB": 1, "WR": 1}, flex=0)
    slots = assign_slots(pool, spec, ["rb", "qb", "wr"])

    assert slots["qb"] == "QB"
    assert slots["rb"] == "RB"
    assert slots["wr"] == "WR"


def test_assign_slots_puts_the_leftover_in_flex():
    from matchup_nightmares.backtest.lineup import assign_slots

    pool = pd.DataFrame(
        {
            "gsis_id": ["r1", "r2", "w1"],
            "position": ["RB", "RB", "WR"],
            "proj": [20.0, 15.0, 12.0],
        }
    )
    spec = SlotSpec(counts={"RB": 1, "WR": 1}, flex=1, flex_positions=("RB", "WR"))
    slots = assign_slots(pool, spec, ["r1", "r2", "w1"])

    assert slots["w1"] == "WR"
    assert sorted([slots["r1"], slots["r2"]]) == ["FLEX", "RB"]


def test_assign_slots_handles_an_unfilled_position():
    """No TE on the roster means no TE label, not a mislabelled WR."""
    from matchup_nightmares.backtest.lineup import assign_slots

    pool = pd.DataFrame(
        {"gsis_id": ["w1"], "position": ["WR"], "proj": [10.0]}
    )
    spec = SlotSpec(counts={"WR": 1, "TE": 1}, flex=0)
    slots = assign_slots(pool, spec, ["w1"])
    assert slots == {"w1": "WR"}
