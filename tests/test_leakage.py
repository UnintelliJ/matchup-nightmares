"""The file that decides whether any result is real.

Every test here works the same way: plant a value in the future that could not
possibly be known at prediction time, then assert it never appears in a past
row's features. A model can look excellent for a long time on leaked data, and
nothing else in the suite would notice.

Fixtures are synthetic. Nothing here touches real PFF or nflverse data.
"""

from __future__ import annotations

import pandas as pd
import pytest

from matchup_nightmares.features.base import (
    DataContext,
    add_house_line,
    add_trailing_features,
)

POISON = 99_999.0


def _player_weeks(gsis_id="00-0000001", season=2021, weeks=range(1, 7), points=None, position="WR"):
    """A tidy run of player-weeks for one player."""
    weeks = list(weeks)
    points = points if points is not None else [10.0] * len(weeks)
    return pd.DataFrame(
        {
            "gsis_id": gsis_id,
            "season": season,
            "week": weeks,
            "position": position,
            "fantasy_points_ppr": points,
        }
    )


# --- DataContext ------------------------------------------------------------

def test_as_of_excludes_the_current_week():
    """Same-week rows are the subtlest leak: the game has not happened yet."""
    df = _player_weeks(weeks=range(1, 6))
    ctx = DataContext(df)

    got = ctx.as_of(2021, 3)
    assert sorted(got["week"]) == [1, 2]
    assert 3 not in got["week"].values


def test_as_of_excludes_future_weeks():
    df = _player_weeks(weeks=range(1, 6))
    got = DataContext(df).as_of(2021, 3)
    assert got["week"].max() < 3


def test_as_of_orders_across_season_boundary():
    """2018 wk17 must sort before 2019 wk1, or carryover silently breaks."""
    df = pd.concat(
        [_player_weeks(season=2018, weeks=[16, 17]), _player_weeks(season=2019, weeks=[1, 2])]
    )
    got = DataContext(df).as_of(2019, 1)

    assert len(got) == 2
    assert set(zip(got["season"], got["week"])) == {(2018, 16), (2018, 17)}


def test_as_of_on_the_earliest_period_is_empty():
    df = _player_weeks(weeks=range(1, 4))
    assert DataContext(df).as_of(2021, 1).empty


# --- Trailing features ------------------------------------------------------

def test_poisoned_future_week_never_reaches_earlier_trailing_features():
    """The canonical test: an absurd week-6 score must not touch weeks 1-5."""
    pts = [10.0, 11.0, 12.0, 13.0, 14.0, POISON]
    df = add_trailing_features(_player_weeks(weeks=range(1, 7), points=pts),
                               {"fantasy_points_ppr": "trail"}, window=3)

    earlier = df.loc[df["week"] < 6, "trail"].dropna()
    assert not earlier.empty, "sanity: some trailing values should exist"
    assert (earlier < 1_000).all(), f"future value leaked backwards: {earlier.tolist()}"


def test_a_row_never_sees_its_own_game():
    """shift(1) is what guarantees this; assert it rather than trust it."""
    pts = [10.0, 20.0, 30.0, 40.0]
    df = add_trailing_features(_player_weeks(weeks=range(1, 5), points=pts),
                               {"fantasy_points_ppr": "trail"}, window=3)

    # Week 1 has no history at all.
    assert pd.isna(df.loc[df["week"] == 1, "trail"].iloc[0])
    # Week 2 sees only week 1.
    assert df.loc[df["week"] == 2, "trail"].iloc[0] == pytest.approx(10.0)
    # Week 4 sees weeks 1-3, not week 4 itself.
    assert df.loc[df["week"] == 4, "trail"].iloc[0] == pytest.approx(20.0)


def test_poison_in_next_season_does_not_leak_backwards():
    """Guards an off-by-one in the season*100+week ordering."""
    df = pd.concat(
        [
            _player_weeks(season=2020, weeks=[15, 16, 17], points=[10.0, 11.0, 12.0]),
            _player_weeks(season=2021, weeks=[1], points=[POISON]),
        ]
    )
    out = add_trailing_features(df, {"fantasy_points_ppr": "trail"}, window=3)

    prior = out.loc[out["season"] == 2020, "trail"]
    assert (prior.dropna() < 1_000).all()


def test_one_players_poison_does_not_reach_another_player():
    df = pd.concat(
        [
            _player_weeks(gsis_id="00-0000001", weeks=range(1, 5), points=[POISON] * 4),
            _player_weeks(gsis_id="00-0000002", weeks=range(1, 5), points=[10.0] * 4),
        ]
    )
    out = add_trailing_features(df, {"fantasy_points_ppr": "trail"}, window=3)

    clean = out.loc[out["gsis_id"] == "00-0000002", "trail"].dropna()
    assert (clean < 1_000).all()


def test_scrambled_input_order_still_yields_correct_trailing_values():
    """add_trailing_features sorts internally; a caller must not have to."""
    pts = [10.0, 20.0, 30.0, 40.0]
    tidy = _player_weeks(weeks=range(1, 5), points=pts)
    scrambled = tidy.iloc[[3, 0, 2, 1]].reset_index(drop=True)

    a = add_trailing_features(tidy, {"fantasy_points_ppr": "trail"}, window=3)
    b = add_trailing_features(scrambled, {"fantasy_points_ppr": "trail"}, window=3)

    key = ["gsis_id", "season", "week"]
    pd.testing.assert_frame_equal(
        a.sort_values(key)[key + ["trail"]].reset_index(drop=True),
        b.sort_values(key)[key + ["trail"]].reset_index(drop=True),
    )


# --- House line / rookie fallback ------------------------------------------

def test_rookie_fallback_median_ignores_the_future():
    """A debut player's fallback must not price in how the season ends."""
    veterans = pd.concat(
        [
            _player_weeks(gsis_id="00-0000001", weeks=[1, 2], points=[10.0, 10.0]),
            # Same position, enormous score, but later than the rookie's debut.
            _player_weeks(gsis_id="00-0000002", weeks=[3, 4], points=[POISON, POISON]),
        ]
    )
    rookie = _player_weeks(gsis_id="00-0000009", weeks=[3], points=[5.0])
    out = add_house_line(pd.concat([veterans, rookie], ignore_index=True), window=3)

    row = out[(out["gsis_id"] == "00-0000009") & (out["week"] == 3)].iloc[0]
    assert bool(row["used_position_fallback"])
    # Only weeks 1-2 (both 10.0) are visible as of week 3.
    assert row["house_line"] == pytest.approx(10.0)


def test_house_line_never_uses_the_current_week():
    pts = [10.0, 20.0, 30.0, POISON]
    out = add_house_line(_player_weeks(weeks=range(1, 5), points=pts), window=3)

    row = out[out["week"] == 4].iloc[0]
    assert row["house_line"] == pytest.approx(20.0)  # mean of 10, 20, 30
    assert row["y"] == pytest.approx(POISON - 20.0)


def test_target_is_actual_minus_line():
    out = add_house_line(_player_weeks(weeks=[1, 2], points=[10.0, 25.0]), window=3)
    row = out[out["week"] == 2].iloc[0]
    assert row["y"] == pytest.approx(row["fantasy_points_ppr"] - row["house_line"])


def test_feature_columns_contain_no_current_week_box_score():
    """A structural guard: no raw outcome column may be a feature.

    If someone later adds `targets` (this week's) to FEATURE_COLUMNS, that is a
    post-kickoff quantity and this test should stop them.
    """
    from matchup_nightmares.features.base import FEATURE_COLUMNS

    forbidden = {
        "fantasy_points_ppr", "fantasy_points", "targets", "receptions",
        "receiving_yards", "receiving_tds", "y", "routes", "yprr",
    }
    assert not (set(FEATURE_COLUMNS) & forbidden), (
        f"post-kickoff columns present in FEATURE_COLUMNS: "
        f"{sorted(set(FEATURE_COLUMNS) & forbidden)}"
    )


# --- as-of projection of a week that has already been played ----------------

def _fake_pff(monkeypatch, weeks):
    """Two players' receiving exports for 2026 ``weeks``, served from memory."""
    from matchup_nightmares.features import base
    from matchup_nightmares.ingest.pff import PFFFile

    def available(report, season):
        return [PFFFile(report, season, w, None) for w in weeks] if season == 2026 else []

    def load_week(report, season, week):
        return pd.DataFrame({
            "player_id": ["p1", "p2"], "position": ["WR", "WR"],
            "season": season, "week": week,
            "routes": [30.0 + week, 20.0], "route_rate": 0.9, "yprr": [2.0 * week, 1.0],
            "tprr": 0.2, "slot_rate": 0.3, "wide_rate": 0.6, "inline_rate": 0.1,
            "grades_pass_route": 70.0,
        })

    def attach(df, pff_id_col):
        return df.assign(gsis_id=df[pff_id_col].map({"p1": "G1", "p2": "G2"})), []

    monkeypatch.setattr(base.pff_ingest, "available", available)
    monkeypatch.setattr(base.pff_ingest, "load_pff_week", load_week)
    monkeypatch.setattr(base.ids, "attach_gsis", attach)
    return base


def _stats(rows):
    return pd.DataFrame(rows, columns=["gsis_id", "season", "week"])


def _pff_features(base, project_week=None):
    return base._load_pff_trailing(
        [2026], report="receiving_summary", positions=("WR",), window=3,
        trailing=base.PFF_TRAILING, dedup_col="routes", project_week=project_week,
    )


def test_a_week_sees_only_earlier_pff_games(monkeypatch):
    base = _fake_pff(monkeypatch, weeks=[1, 2, 3])
    post = _pff_features(base)
    out = base._join_pff_asof(_stats([("G1", 2026, 2), ("G1", 2026, 3)]), post, "t")
    # yprr is 2*week for G1: week 2 sees week 1 only; week 3 sees weeks 1-2.
    assert out["trail_yprr"].tolist() == pytest.approx([2.0, 3.0])


def test_no_pff_row_this_week_still_gets_trailing_numbers(monkeypatch):
    """THE leak this guards against. An exact-week join only attached trailing
    PFF numbers when the player ALSO had a PFF row that week — so their absence
    announced 'no carries this week', a post-kickoff fact the model learned."""
    base = _fake_pff(monkeypatch, weeks=[1, 2])
    post = _pff_features(base)
    # A week-4 row for a player with no PFF export in week 4 (or week 3).
    out = base._join_pff_asof(_stats([("G1", 2026, 4)]), post, "t")
    assert out["trail_yprr"].iloc[0] == pytest.approx(3.0)   # mean of weeks 1-2


def test_player_with_no_pff_history_stays_null(monkeypatch):
    base = _fake_pff(monkeypatch, weeks=[1, 2])
    out = base._join_pff_asof(_stats([("G9", 2026, 3)]), _pff_features(base), "t")
    assert out["trail_yprr"].isna().all()


def test_as_of_projection_is_unchanged_by_later_exports(monkeypatch):
    """A review must say exactly what Thursday's snapshot said, whatever has
    been downloaded since — and must not fan the join out when the reviewed
    week's own export is on disk."""
    rows = _stats([("G1", 2026, 2), ("G2", 2026, 2)])
    base = _fake_pff(monkeypatch, weeks=[1])
    before = base._join_pff_asof(rows, _pff_features(base, (2026, 2)), "t")
    base = _fake_pff(monkeypatch, weeks=[1, 2, 3])
    after = base._join_pff_asof(rows, _pff_features(base, (2026, 2)), "t")
    assert len(after) == len(rows)
    pd.testing.assert_frame_equal(before, after)
