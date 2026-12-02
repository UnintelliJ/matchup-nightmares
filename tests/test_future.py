"""Placeholder rows for an unplayed week.

The risk here is the inverse of leakage: a future row must carry *no* outcome,
and must still pick up history from the player's last real games.
"""

from __future__ import annotations

import pandas as pd
import pytest

from matchup_nightmares.features.future import (
    ACTIVE_STATUSES,
    FutureDataError,
    _add_players_missing_from_roster,
    _roster_is_stale,
    build_future_rows,
    week_fixtures,
)


def _history():
    return pd.DataFrame(
        {
            "gsis_id": ["a", "b"],
            "player_display_name": ["A", "B"],
            "position": ["WR", "RB"],
            "team": ["SEA", "SF"],
            "opponent_team": ["LA", "SEA"],
            "season": [2025, 2025],
            "week": [18, 18],
            "fantasy_points_ppr": [12.0, 8.0],
            "targets": [7, 3],
        }
    )


def _roster():
    return pd.DataFrame(
        {
            "gsis_id": ["a", "b", "c"],
            "full_name": ["A", "B", "C"],
            "position": ["WR", "RB", "K"],
            "team": ["NE", "SF", "SEA"],  # A changed teams SEA -> NE
        }
    )


def _schedule():
    return pd.DataFrame(
        {
            "season": [2026, 2026],
            "week": [1, 1],
            "home_team": ["SEA", "LA"],
            "away_team": ["NE", "SF"],
            "game_type": ["REG", "REG"],
        }
    )


# --- fixtures ---------------------------------------------------------------

def test_week_fixtures_returns_both_sides_of_each_game():
    f = week_fixtures(_schedule(), 2026, 1)
    assert len(f) == 4
    assert set(f["team"]) == {"SEA", "NE", "LA", "SF"}
    assert f.loc[f.team == "NE", "opponent_team"].iloc[0] == "SEA"


def test_week_fixtures_raises_for_an_unscheduled_week():
    with pytest.raises(FutureDataError, match="no scheduled games"):
        week_fixtures(_schedule(), 2026, 9)


# --- placeholder rows -------------------------------------------------------

def test_future_rows_carry_no_outcome():
    """The defining property: a projection has no result in it."""
    out = build_future_rows(_history(), 2026, 1, _roster(), week_fixtures(_schedule(), 2026, 1),
                            ("WR", "RB"))
    assert out["fantasy_points_ppr"].isna().all()
    assert out["targets"].isna().all()


def test_future_rows_use_the_new_seasons_team_not_last_years():
    """A quarter of skill players move each year; stale teams give wrong fixtures."""
    out = build_future_rows(_history(), 2026, 1, _roster(), week_fixtures(_schedule(), 2026, 1),
                            ("WR", "RB"))
    a = out[out.gsis_id == "a"].iloc[0]
    assert a["team"] == "NE"            # roster, not the SEA in history
    assert a["opponent_team"] == "SEA"  # and so the opponent follows


def test_future_rows_respect_the_position_filter():
    out = build_future_rows(_history(), 2026, 1, _roster(), week_fixtures(_schedule(), 2026, 1),
                            ("WR", "RB"))
    assert set(out["position"]) == {"WR", "RB"}  # the K is dropped


def test_future_rows_match_the_history_schema():
    """They are concatenated onto the results frame, so columns must line up."""
    hist = _history()
    out = build_future_rows(hist, 2026, 1, _roster(), week_fixtures(_schedule(), 2026, 1),
                            ("WR", "RB"))
    assert list(out.columns) == list(hist.columns)


def test_future_rows_stamp_the_target_season_and_week():
    out = build_future_rows(_history(), 2026, 1, _roster(), week_fixtures(_schedule(), 2026, 1),
                            ("WR", "RB"))
    assert (out["season"] == 2026).all()
    assert (out["week"] == 1).all()


def test_a_player_on_a_bye_gets_no_row():
    """No fixture means no row — a bye is the absence of a game, not a zero.

    SF plays in week 2, so it is a real team on a bye rather than an unknown
    code, and must be tolerated silently.
    """
    sched = pd.DataFrame(
        {
            "season": [2026, 2026],
            "week": [1, 2],
            "home_team": ["SEA", "SF"],
            "away_team": ["NE", "LA"],
            "game_type": ["REG", "REG"],
        }
    )
    out = build_future_rows(_history(), 2026, 1, _roster(), week_fixtures(sched, 2026, 1),
                            ("WR", "RB"))
    assert "b" not in set(out["gsis_id"])  # B is on SF, bye in week 1
    assert "a" in set(out["gsis_id"])


def test_raises_when_nobody_has_a_fixture():
    """Every roster team is real but idle this week — not a code problem."""
    sched = pd.DataFrame(
        {
            "season": [2026] * 3,
            "week": [1, 2, 2],
            "home_team": ["DAL", "SEA", "SF"],
            "away_team": ["NYG", "NE", "LA"],
            "game_type": ["REG"] * 3,
        }
    )
    with pytest.raises(FutureDataError, match="no rostered"):
        build_future_rows(_history(), 2026, 1, _roster(), week_fixtures(sched, 2026, 1),
                          ("WR", "RB"))


def test_retired_and_cut_players_are_not_active():
    assert "RET" not in ACTIVE_STATUSES
    assert "CUT" not in ACTIVE_STATUSES
    assert "ACT" in ACTIVE_STATUSES


# --- team-code aliasing -----------------------------------------------------

def test_arizona_code_is_normalised():
    """Rosters say AZ, schedules say ARI — unmapped, every Cardinal vanishes."""
    from matchup_nightmares.features.future import ROSTER_TEAM_ALIASES

    assert ROSTER_TEAM_ALIASES["AZ"] == "ARI"


def test_unknown_team_code_raises_instead_of_dropping_players():
    """A code absent from the whole schedule is a bug, not a bye."""
    roster = pd.DataFrame(
        {
            "gsis_id": ["x"],
            "full_name": ["X"],
            "position": ["RB"],
            "team": ["ZZZ"],  # exists nowhere
        }
    )
    with pytest.raises(FutureDataError, match="team-code mismatch"):
        build_future_rows(_history(), 2026, 1, roster, week_fixtures(_schedule(), 2026, 1),
                          ("RB",))


# --- roster overrides -------------------------------------------------------

def _known_history():
    return pd.DataFrame(
        {
            "gsis_id": ["n1", "b1"],
            "player_display_name": ["Najee Harris", "Benched Guy"],
            "position": ["RB", "WR"],
        }
    )


def test_override_adds_a_player_absent_from_the_published_roster():
    from matchup_nightmares.features.future import apply_roster_overrides

    roster = pd.DataFrame(
        {"gsis_id": ["b1"], "full_name": ["Benched Guy"], "position": ["WR"], "team": ["SF"]}
    )
    out, log = apply_roster_overrides(roster, _known_history(), {"Najee Harris": "NYG"})

    row = out[out.gsis_id == "n1"].iloc[0]
    assert row["team"] == "NYG"
    assert row["position"] == "RB"       # taken from history, not asserted
    assert any("added to NYG" in line for line in log)


def test_override_changes_the_team_of_a_listed_player():
    from matchup_nightmares.features.future import apply_roster_overrides

    roster = pd.DataFrame(
        {"gsis_id": ["n1"], "full_name": ["Najee Harris"], "position": ["RB"], "team": ["PIT"]}
    )
    out, log = apply_roster_overrides(roster, _known_history(), {"Najee Harris": "NYG"})
    assert out[out.gsis_id == "n1"].iloc[0]["team"] == "NYG"
    assert any("PIT -> NYG" in line for line in log)


def test_override_reports_itself_as_redundant_once_the_feed_catches_up():
    from matchup_nightmares.features.future import apply_roster_overrides

    roster = pd.DataFrame(
        {"gsis_id": ["n1"], "full_name": ["Najee Harris"], "position": ["RB"], "team": ["NYG"]}
    )
    _out, log = apply_roster_overrides(roster, _known_history(), {"Najee Harris": "NYG"})
    assert any("redundant" in line for line in log)


def test_override_cannot_invent_a_player():
    """It sets a team; it must not conjure someone who never played."""
    from matchup_nightmares.features.future import apply_roster_overrides

    roster = pd.DataFrame(columns=["gsis_id", "full_name", "position", "team"])
    with pytest.raises(FutureDataError, match="cannot invent a player"):
        apply_roster_overrides(roster, _known_history(), {"Made Up Person": "NYG"})


def test_no_overrides_is_a_no_op():
    from matchup_nightmares.features.future import apply_roster_overrides

    roster = pd.DataFrame(
        {"gsis_id": ["b1"], "full_name": ["Benched Guy"], "position": ["WR"], "team": ["SF"]}
    )
    out, log = apply_roster_overrides(roster, _known_history(), {})
    assert log == []
    assert len(out) == 1


# --- players the roster feed does not list ----------------------------------

def _feed_roster(ids):
    return pd.DataFrame({"gsis_id": ids, "full_name": [f"P{i}" for i in ids],
                         "position": ["WR"] * len(ids), "team": ["SF"] * len(ids)})


def _played_rows(ids, season=2026, weeks=(1, 2, 3)):
    rows = [{"gsis_id": i, "player_display_name": f"Name {i}", "position": "WR",
             "team": "BUF", "season": season, "week": w} for i in ids for w in weeks]
    return pd.DataFrame(rows)


def test_a_player_who_has_played_is_added_even_if_the_roster_feed_omits_him():
    """Deebo Samuel played every week of 2026 and was absent from the roster
    file, so he was never projected at all."""
    roster, log = _add_players_missing_from_roster(
        _feed_roster(["a"]), _played_rows(["a", "b"]), 2026, ("WR",)
    )
    assert set(roster.gsis_id) == {"a", "b"}
    assert roster.loc[roster.gsis_id == "b", "team"].iloc[0] == "BUF"   # from his game log
    assert len(log) == 1 and "Name b" in log[0]


def test_nothing_is_added_when_the_roster_feed_is_complete():
    roster, log = _add_players_missing_from_roster(
        _feed_roster(["a", "b"]), _played_rows(["a", "b"]), 2026, ("WR",)
    )
    assert len(roster) == 2 and log == []


def test_a_stale_roster_file_is_refetched(tmp_path):
    import os
    import time
    dest = tmp_path / "roster_2026.csv"
    dest.write_text("x")
    old = time.time() - 10 * 86_400
    os.utime(dest, (old, old))
    assert _roster_is_stale(dest, max_age_days=3)
    assert not _roster_is_stale(dest, max_age_days=30)


def test_a_missing_roster_file_counts_as_stale(tmp_path):
    assert _roster_is_stale(tmp_path / "nope.csv", max_age_days=3)
