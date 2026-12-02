"""House-line and trailing-window arithmetic.

test_leakage.py proves features cannot see the future. This file proves they
compute the right thing from the past.
"""

from __future__ import annotations

import pandas as pd
import pytest

from matchup_nightmares.features.base import add_house_line, add_trailing_features


def _weeks(points, gsis_id="00-0000001", season=2021, position="WR", start=1):
    return pd.DataFrame(
        {
            "gsis_id": gsis_id,
            "season": season,
            "week": range(start, start + len(points)),
            "position": position,
            "fantasy_points_ppr": points,
        }
    )


def test_trailing_mean_matches_hand_computed_window():
    out = add_trailing_features(_weeks([10.0, 20.0, 30.0, 40.0, 50.0]),
                                {"fantasy_points_ppr": "trail"}, window=3)
    # Week 5 sees weeks 2,3,4 -> (20+30+40)/3
    assert out.loc[out["week"] == 5, "trail"].iloc[0] == pytest.approx(30.0)


def test_window_slides_and_drops_the_oldest_game():
    out = add_trailing_features(_weeks([0.0, 0.0, 0.0, 60.0, 0.0]),
                                {"fantasy_points_ppr": "trail"}, window=3)
    # Week 5 sees 2,3,4 -> (0+0+60)/3 = 20; the week-1 zero has fallen out.
    assert out.loc[out["week"] == 5, "trail"].iloc[0] == pytest.approx(20.0)


def test_fewer_than_window_games_is_not_zero_padded():
    """A second-career-game line is the first game, not first/3."""
    out = add_house_line(_weeks([12.0, 99.0]), window=3)
    assert out.loc[out["week"] == 2, "house_line"].iloc[0] == pytest.approx(12.0)


def test_house_line_carries_across_the_season_boundary():
    df = pd.concat(
        [
            _weeks([10.0, 20.0, 30.0], season=2020, start=15),  # wk 15,16,17
            _weeks([99.0], season=2021, start=1),               # wk 1 next year
        ],
        ignore_index=True,
    )
    out = add_house_line(df, window=3)
    row = out[(out["season"] == 2021) & (out["week"] == 1)].iloc[0]

    assert not bool(row["used_position_fallback"])
    assert row["house_line"] == pytest.approx(20.0)  # mean of 10,20,30


def test_n_prior_games_counts_games_played():
    out = add_house_line(_weeks([1.0, 2.0, 3.0, 4.0]), window=3)
    assert out.sort_values("week")["n_prior_games"].tolist() == [0, 1, 2, 3]


def test_n_prior_games_ignores_calendar_gaps():
    """A bye produces no row, so the count must follow games, not weeks."""
    df = _weeks([1.0, 2.0]).assign(week=[1, 9])  # week 9 after a long absence
    out = add_house_line(df, window=3)
    assert out.sort_values("week")["n_prior_games"].tolist() == [0, 1]


def test_rookie_gets_position_fallback_and_flag():
    veteran = _weeks([10.0, 10.0], gsis_id="00-0000001")
    rookie = _weeks([5.0], gsis_id="00-0000002", start=3)
    out = add_house_line(pd.concat([veteran, rookie], ignore_index=True), window=3)

    row = out[out["gsis_id"] == "00-0000002"].iloc[0]
    assert bool(row["used_position_fallback"])
    assert row["n_prior_games"] == 0
    assert row["house_line"] == pytest.approx(10.0)


def test_fallback_is_position_specific():
    wr = _weeks([20.0, 20.0], gsis_id="00-0000001", position="WR")
    te = _weeks([4.0, 4.0], gsis_id="00-0000002", position="TE")
    rookie_te = _weeks([1.0], gsis_id="00-0000003", position="TE", start=3)

    out = add_house_line(pd.concat([wr, te, rookie_te], ignore_index=True), window=3)
    row = out[out["gsis_id"] == "00-0000003"].iloc[0]
    assert row["house_line"] == pytest.approx(4.0)  # TE median, not WR's 20


def test_established_player_does_not_use_fallback():
    out = add_house_line(_weeks([10.0, 12.0, 14.0, 16.0]), window=3)
    later = out[out["week"] > 1]
    assert not later["used_position_fallback"].any()


def test_trailing_mean_skips_nulls_rather_than_poisoning_the_window():
    """yprr is legitimately null when routes == 0; one null must not void it."""
    df = _weeks([0.0] * 4).assign(yprr=[1.0, None, 3.0, 0.0])
    out = add_trailing_features(df, {"yprr": "trail_yprr"}, window=3)
    # Week 4 sees yprr from weeks 1,2,3 = [1.0, NaN, 3.0] -> mean of the two.
    assert out.loc[out["week"] == 4, "trail_yprr"].iloc[0] == pytest.approx(2.0)


def test_multiple_players_are_kept_independent():
    a = _weeks([10.0, 10.0, 10.0], gsis_id="00-0000001")
    b = _weeks([50.0, 50.0, 50.0], gsis_id="00-0000002")
    out = add_trailing_features(pd.concat([a, b], ignore_index=True),
                                {"fantasy_points_ppr": "trail"}, window=3)

    assert out[(out["gsis_id"] == "00-0000001") & (out["week"] == 3)]["trail"].iloc[0] == pytest.approx(10.0)
    assert out[(out["gsis_id"] == "00-0000002") & (out["week"] == 3)]["trail"].iloc[0] == pytest.approx(50.0)
