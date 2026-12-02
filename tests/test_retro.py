"""Weekly retrospective: the half of history that cannot be recovered."""

from __future__ import annotations

import pandas as pd
import pytest

from matchup_nightmares.report import retro


def _snap(players, week=1, season=2026, team_id=10):
    return retro.Snapshot(
        season=season, week=week, league_id=1, team_id=team_id,
        team_name="Test", taken_at="2026-09-01T00:00:00+00:00", players=players,
    )


def _p(gid, name, proj, floor, ceil, espn=True, model=True, inj=None):
    return {"gsis_id": gid, "name": name, "position": "WR", "espn_started": espn,
            "model_started": model, "injury_status": inj,
            "proj_points": proj, "floor_p10": floor, "ceiling_p90": ceil}


# --- boom / bust classification ---------------------------------------------

def test_outcome_above_the_ceiling_is_a_boom():
    snap = _snap([_p("a", "A", 12.0, 5.0, 20.0)])
    act = pd.DataFrame({"gsis_id": ["a"], "fantasy_points_ppr": [28.0]})
    assert retro.compare_to_actual(snap, act).iloc[0]["verdict"] == "BOOM"


def test_outcome_below_the_floor_is_a_bust():
    snap = _snap([_p("a", "A", 12.0, 5.0, 20.0)])
    act = pd.DataFrame({"gsis_id": ["a"], "fantasy_points_ppr": [1.0]})
    assert retro.compare_to_actual(snap, act).iloc[0]["verdict"] == "BUST"


def test_outcome_inside_the_band_is_as_expected():
    snap = _snap([_p("a", "A", 12.0, 5.0, 20.0)])
    act = pd.DataFrame({"gsis_id": ["a"], "fantasy_points_ppr": [11.0]})
    row = retro.compare_to_actual(snap, act).iloc[0]
    assert row["verdict"] == "as expected"
    assert row["inside_band"]


def test_a_player_who_did_not_play_is_not_a_zero():
    """Inactive and 'played and scored nothing' need different responses."""
    snap = _snap([_p("a", "A", 12.0, 5.0, 20.0)])
    act = pd.DataFrame({"gsis_id": ["other"], "fantasy_points_ppr": [9.0]})
    row = retro.compare_to_actual(snap, act).iloc[0]
    assert row["verdict"] == "DID NOT PLAY"
    assert not row["played"]
    assert not row["inside_band"]


# --- lineup verdict ----------------------------------------------------------

def test_model_gain_compares_the_two_lineups_actually_fielded():
    snap = _snap([
        _p("a", "A", 10.0, 2.0, 20.0, espn=True, model=False),
        _p("b", "B", 9.0, 2.0, 18.0, espn=False, model=True),
    ])
    act = pd.DataFrame({"gsis_id": ["a", "b"], "fantasy_points_ppr": [5.0, 25.0]})
    v = retro.lineup_verdict(retro.compare_to_actual(snap, act))
    assert v["espn_lineup"] == pytest.approx(5.0)
    assert v["model_lineup"] == pytest.approx(25.0)
    assert v["model_gain"] == pytest.approx(20.0)


def test_verdict_counts_booms_busts_and_coverage():
    snap = _snap([
        _p("a", "A", 10.0, 5.0, 15.0),
        _p("b", "B", 10.0, 5.0, 15.0),
        _p("c", "C", 10.0, 5.0, 15.0),
    ])
    act = pd.DataFrame({"gsis_id": ["a", "b", "c"], "fantasy_points_ppr": [30.0, 1.0, 10.0]})
    v = retro.lineup_verdict(retro.compare_to_actual(snap, act))
    assert v["booms"] == 1 and v["busts"] == 1
    assert v["coverage"] == pytest.approx(1 / 3)


def test_players_who_did_not_play_are_excluded_from_accuracy():
    snap = _snap([_p("a", "A", 10.0, 5.0, 15.0), _p("b", "B", 10.0, 5.0, 15.0)])
    act = pd.DataFrame({"gsis_id": ["a"], "fantasy_points_ppr": [10.0]})
    v = retro.lineup_verdict(retro.compare_to_actual(snap, act))
    assert v["n_played"] == 1
    assert v["coverage"] == pytest.approx(1.0)


# --- the diff that cannot be reconstructed later -----------------------------

def test_diff_detects_adds_and_drops():
    before = _snap([_p("a", "Keeper", 10, 5, 15), _p("b", "Dropped", 8, 3, 13)])
    after = _snap([_p("a", "Keeper", 10, 5, 15), _p("c", "Added", 9, 4, 14)], week=2)
    d = retro.diff_snapshots(before, after)
    assert d["added"] == ["Added"]
    assert d["dropped"] == ["Dropped"]


def test_diff_detects_injury_designations():
    before = _snap([_p("a", "Star", 15, 8, 22, inj="ACTIVE")])
    after = _snap([_p("a", "Star", 15, 8, 22, inj="QUESTIONABLE")], week=2)
    d = retro.diff_snapshots(before, after)
    assert d["injury_changes"] == ["Star: ACTIVE -> QUESTIONABLE"]


def test_diff_detects_role_changes():
    before = _snap([_p("a", "Guy", 10, 5, 15, espn=False)])
    after = _snap([_p("a", "Guy", 10, 5, 15, espn=True)], week=2)
    assert retro.diff_snapshots(before, after)["role_changes"] == [
        "Guy: promoted to starter"
    ]


def test_diff_of_identical_weeks_is_empty():
    s = [_p("a", "Guy", 10, 5, 15)]
    d = retro.diff_snapshots(_snap(s), _snap(s, week=2))
    assert all(v == [] for v in d.values())


# --- persistence -------------------------------------------------------------

def test_snapshot_round_trips(tmp_path):
    snap = _snap([_p("a", "A", 12.0, 5.0, 20.0)])
    snap.save(tmp_path)
    back = retro.load_snapshot(2026, 1, 10, root=tmp_path)
    assert back.team_name == snap.team_name
    assert back.players[0]["name"] == "A"


def test_missing_snapshot_explains_how_to_get_one(tmp_path):
    with pytest.raises(FileNotFoundError, match="BEFORE kickoff"):
        retro.load_snapshot(2026, 9, 10, root=tmp_path)


def test_same_team_id_in_two_leagues_does_not_collide(tmp_path):
    """ESPN team ids are per league; team 7 exists in several of them."""
    a = _snap([_p("a", "League A guy", 10, 5, 15)], team_id=7)
    a.league_id = 111
    b = _snap([_p("b", "League B guy", 10, 5, 15)], team_id=7)
    b.league_id = 222
    a.save(tmp_path)
    b.save(tmp_path)
    assert retro.load_snapshot(2026, 1, 7, 111, root=tmp_path).players[0]["name"] == "League A guy"
    assert retro.load_snapshot(2026, 1, 7, 222, root=tmp_path).players[0]["name"] == "League B guy"


def test_legacy_snapshot_is_only_returned_for_its_own_league(tmp_path):
    import json
    from dataclasses import asdict

    legacy = _snap([_p("a", "A", 10, 5, 15)], team_id=7)  # league_id=1
    (tmp_path / "2026_wk01_team7.json").write_text(json.dumps(asdict(legacy)))
    assert retro.load_snapshot(2026, 1, 7, 1, root=tmp_path).players[0]["name"] == "A"
    with pytest.raises(FileNotFoundError):
        retro.load_snapshot(2026, 1, 7, 999, root=tmp_path)


def test_without_a_league_id_an_ambiguous_team_id_is_refused(tmp_path):
    for league in (111, 222):
        s = _snap([_p("a", "A", 10, 5, 15)], team_id=7)
        s.league_id = league
        s.save(tmp_path)
    with pytest.raises(ValueError, match="several leagues"):
        retro.load_snapshot(2026, 1, 7, root=tmp_path)
