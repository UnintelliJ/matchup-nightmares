"""ESPN league parsing, against recorded payload shapes.

No test here touches the network. The point is the translation layer: ESPN's
numeric ids into positions, its lineup slots into started/benched, and its
scoring settings into a verdict on whether the model's PPR target even applies.
"""

from __future__ import annotations

import pandas as pd
import pytest

from matchup_nightmares.ingest import espn


def _league():
    return {
        "teams": [
            {
                "id": 1,
                "location": "Sample",
                "nickname": "Squad",
                "roster": {
                    "entries": [
                        {
                            "lineupSlotId": 0,  # QB, started
                            "playerPoolEntry": {
                                "player": {
                                    "id": 4038941,
                                    "fullName": "Justin Herbert",
                                    "defaultPositionId": 1,
                                    "injuryStatus": "ACTIVE",
                                }
                            },
                        },
                        {
                            "lineupSlotId": 20,  # bench
                            "playerPoolEntry": {
                                "player": {
                                    "id": 3117251,
                                    "fullName": "Christian McCaffrey",
                                    "defaultPositionId": 2,
                                    "injuryStatus": "QUESTIONABLE",
                                }
                            },
                        },
                        {
                            "lineupSlotId": 17,  # kicker, started
                            "playerPoolEntry": {
                                "player": {
                                    "id": 15683,
                                    "fullName": "Brandon Aubrey",
                                    "defaultPositionId": 5,
                                }
                            },
                        },
                    ]
                },
            },
            {"id": 2, "location": "Other", "nickname": "Guy", "roster": {"entries": []}},
        ],
        "settings": {
            "scoringSettings": {
                "scoringItems": [
                    {"statId": 53, "points": 1.0},
                    {"statId": 42, "points": 0.1},
                    {"statId": 4, "points": 4.0},
                ]
            },
            "rosterSettings": {
                "lineupSlotCounts": {"0": 1, "2": 2, "4": 2, "6": 1, "23": 1, "20": 7}
            },
        },
    }


# --- teams and rosters -------------------------------------------------------

def test_list_teams_builds_readable_names():
    t = espn.list_teams(_league())
    assert list(t["team_id"]) == [1, 2]
    assert t.iloc[0]["team_name"] == "Sample Squad"


def test_list_teams_raises_on_an_empty_payload():
    with pytest.raises(espn.ESPNError, match="no teams"):
        espn.list_teams({"teams": []})


def test_roster_maps_position_ids_to_names():
    r = espn.roster_frame(_league(), 1)
    assert set(r["position"]) == {"QB", "RB", "K"}


def test_bench_and_ir_slots_are_not_started():
    r = espn.roster_frame(_league(), 1)
    assert r.loc[r.name == "Justin Herbert", "started"].iloc[0]
    assert not r.loc[r.name == "Christian McCaffrey", "started"].iloc[0]


def test_injury_status_is_carried_through():
    r = espn.roster_frame(_league(), 1)
    assert r.loc[r.name == "Christian McCaffrey", "injury_status"].iloc[0] == "QUESTIONABLE"


def test_unknown_team_raises():
    with pytest.raises(espn.ESPNError, match="not in this league"):
        espn.roster_frame(_league(), 99)


def test_empty_roster_raises():
    with pytest.raises(espn.ESPNError, match="empty roster"):
        espn.roster_frame(_league(), 2)


# --- scoring -----------------------------------------------------------------

def test_full_ppr_league_matches_the_model():
    verdict, diffs = espn.describe_scoring(_league())
    assert "matches" in verdict
    assert diffs == []


def test_half_ppr_is_flagged_loudly():
    """The projection is silently mis-scaled otherwise."""
    league = _league()
    league["settings"]["scoringSettings"]["scoringItems"][0]["points"] = 0.5
    verdict, diffs = espn.describe_scoring(league)
    assert "NOT full PPR" in verdict
    assert any("reception" in d for d in diffs)


def test_six_point_passing_td_is_reported():
    league = _league()
    league["settings"]["scoringSettings"]["scoringItems"][2]["points"] = 6.0
    verdict, diffs = espn.describe_scoring(league)
    assert "diverges" in verdict or "NOT full PPR" in verdict
    assert any("passing TD" in d for d in diffs)


def test_missing_scoring_settings_says_so_rather_than_assuming():
    verdict, diffs = espn.describe_scoring({"settings": {}})
    assert "unavailable" in verdict
    assert diffs == []


# --- lineup shape ------------------------------------------------------------

def test_slot_counts_read_the_leagues_real_shape():
    assert espn.slot_counts(_league()) == {"QB": 1, "RB": 2, "WR": 2, "TE": 1, "FLEX": 1}


def test_slot_counts_ignores_bench_slots():
    assert "20" not in espn.slot_counts(_league())


# --- credentials -------------------------------------------------------------

def test_credentials_absent_yields_no_cookies(monkeypatch):
    monkeypatch.delenv("ESPN_S2", raising=False)
    monkeypatch.delenv("ESPN_SWID", raising=False)
    c = espn.credentials_from_env(env_file="does-not-exist")
    assert not c.present
    assert c.cookies == {}


def test_credentials_present_produce_both_cookies(monkeypatch):
    monkeypatch.setenv("ESPN_S2", "s2value")
    monkeypatch.setenv("ESPN_SWID", "{swid}")
    c = espn.credentials_from_env(env_file="does-not-exist")
    assert c.present
    assert c.cookies == {"espn_s2": "s2value", "SWID": "{swid}"}


def test_half_set_credentials_are_treated_as_absent(monkeypatch):
    """One cookie without the other authenticates nothing."""
    monkeypatch.setenv("ESPN_S2", "s2value")
    monkeypatch.delenv("ESPN_SWID", raising=False)
    c = espn.credentials_from_env(env_file="does-not-exist")
    assert not c.present


# --- id crosswalk ------------------------------------------------------------

def test_attach_gsis_joins_on_espn_id_not_name(monkeypatch):
    """Names differ in punctuation between sources; the numeric id does not."""
    roster = pd.DataFrame(
        {"espn_id": [111, 222], "name": ["A.J. Brown", "Nobody"], "position": ["WR", "WR"]}
    )
    fake = pd.DataFrame({"espn_id": [111.0], "gsis_id": ["00-0035676"]})
    monkeypatch.setattr(espn.ids, "load_crosswalk", lambda refresh=False: fake)

    out, unmatched = espn.attach_gsis(roster)
    assert out.loc[out.name == "A.J. Brown", "gsis_id"].iloc[0] == "00-0035676"
    assert unmatched == ["Nobody"]


# --- multi-league -----------------------------------------------------------

def test_slugify_makes_a_filename_from_a_team_name():
    assert espn.slugify("We can't find Waldo") == "we_can_t_find_waldo"
    assert espn.slugify("Example's Army") == "example_s_army"


def test_slugify_collapses_runs_and_trims():
    assert espn.slugify("  A -- B  ") == "a_b"


def test_slugify_never_returns_empty():
    assert espn.slugify("!!!") == "team"


def test_my_teams_maps_espns_inverted_id_names(monkeypatch):
    """ESPN calls the TEAM id `entryId` and the LEAGUE id `groupId`."""
    payload = {
        "preferences": [
            {
                "metaData": {
                    "entry": {
                        "entryId": 10,
                        "seasonId": 2026,
                        "entryMetadata": {"teamName": "My Team"},
                        "groups": [{"groupId": 123456789}],
                    }
                }
            }
        ]
    }

    class _Resp:
        status_code = 200

        def json(self):
            return payload

        def raise_for_status(self):
            return None

    monkeypatch.setattr(espn.httpx, "get", lambda *a, **k: _Resp())
    out = espn.my_teams(2026, creds=espn.Credentials("s2", "{swid}"))

    row = out.iloc[0]
    assert row["team_id"] == 10
    assert row["league_id"] == 123456789
    assert row["team_name"] == "My Team"


def test_my_teams_filters_to_the_requested_season(monkeypatch):
    payload = {
        "preferences": [
            {"metaData": {"entry": {"entryId": 1, "seasonId": 2025,
                                    "entryMetadata": {"teamName": "Old"},
                                    "groups": [{"groupId": 111}]}}},
            {"metaData": {"entry": {"entryId": 2, "seasonId": 2026,
                                    "entryMetadata": {"teamName": "New"},
                                    "groups": [{"groupId": 222}]}}},
        ]
    }

    class _Resp:
        status_code = 200
        def json(self): return payload
        def raise_for_status(self): return None

    monkeypatch.setattr(espn.httpx, "get", lambda *a, **k: _Resp())
    out = espn.my_teams(2026, creds=espn.Credentials("s2", "{swid}"))
    assert list(out["team_name"]) == ["New"]


def test_my_teams_requires_a_swid():
    with pytest.raises(espn.ESPNError, match="ESPN_SWID"):
        espn.my_teams(2026, creds=espn.Credentials("s2", None))


def test_one_credential_set_serves_every_league():
    """A second league needs no second cookie — same account, same cookies."""
    c = espn.Credentials("s2", "{swid}")
    assert c.cookies == {"espn_s2": "s2", "SWID": "{swid}"}


# --- a played week -----------------------------------------------------------

def _entry(pid, name, pos_id, slot, pts):
    return {"lineupSlotId": slot, "playerId": pid,
            "playerPoolEntry": {"appliedStatTotal": pts,
                                "player": {"id": pid, "fullName": name, "defaultPositionId": pos_id}}}


def _week_payload(winner="AWAY"):
    return {"schedule": [
        {"matchupPeriodId": 1, "winner": winner,
         "home": {"teamId": 3, "totalPoints": 101.5,
                  "rosterForCurrentScoringPeriod": {"entries": [_entry(1, "Home QB", 1, 0, 20.0)]}},
         "away": {"teamId": 7, "totalPoints": 110.0,
                  "rosterForCurrentScoringPeriod": {"entries": [
                      _entry(2, "Starter", 3, 4, 18.0),
                      _entry(3, "Benched", 3, 20, 25.0),
                      _entry(4, "Hurt", 2, 21, 0.0)]}}},
        {"matchupPeriodId": 2, "winner": "UNDECIDED",
         "home": {"teamId": 7, "totalPoints": 0.0}, "away": {"teamId": 3, "totalPoints": 0.0}},
    ]}


def test_week_result_reads_the_away_side_correctly():
    r = espn.week_result(_week_payload(), 7, 1)
    assert r["won"] is True
    assert r["points"] == 110.0 and r["opponent_points"] == 101.5 and r["opponent_id"] == 3


def test_week_result_for_the_losing_home_team():
    assert espn.week_result(_week_payload(), 3, 1)["won"] is False


def test_undecided_week_is_not_a_loss():
    assert espn.week_result(_week_payload(), 7, 2)["won"] is None


def test_week_lineup_keeps_slot_and_points():
    lu = espn.week_lineup(_week_payload(), 7, 1).set_index("name")
    assert lu.loc["Starter", "slot"] == "WR" and lu.loc["Starter", "started"]
    assert not lu.loc["Benched", "started"] and lu.loc["Benched", "espn_points"] == 25.0
    assert lu.loc["Hurt", "slot"] == "IR" and not lu.loc["Hurt", "started"]


def test_week_lineup_without_roster_data_says_how_to_fetch_it():
    with pytest.raises(espn.ESPNError, match="fetch_week"):
        espn.week_lineup(_week_payload(), 7, 2)


def test_injured_reserve_and_out_players_cannot_be_started():
    roster = pd.DataFrame({
        "gsis_id": ["a", "b", "c", "d", None],
        "injury_status": ["ACTIVE", "INJURY_RESERVE", "QUESTIONABLE", "OUT", "ACTIVE"],
    })
    # Questionable players usually play; an unmatched player has no projection.
    assert espn.startable_ids(roster) == {"a", "c"}
