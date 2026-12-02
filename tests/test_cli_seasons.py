"""The contiguous-span helper that stops a season gap silently degrading features."""

from __future__ import annotations

from matchup_nightmares.cli import _contiguous_span, _parse_seasons


def test_span_fills_the_gap_between_train_and_target():
    """The bug: train 2018-2023 projecting 2025 skipped 2024 entirely."""
    assert _contiguous_span([2018, 2019, 2020, 2021, 2022, 2023], [2025]) == list(range(2018, 2026))


def test_span_of_adjacent_ranges_is_unchanged():
    assert _contiguous_span([2018, 2019], [2020, 2021]) == [2018, 2019, 2020, 2021]


def test_span_handles_a_single_season():
    assert _contiguous_span([2024], [2024]) == [2024]


def test_span_ignores_ordering():
    assert _contiguous_span([2025], [2018]) == list(range(2018, 2026))


def test_parse_seasons_range_and_list():
    assert _parse_seasons("2018-2021") == [2018, 2019, 2020, 2021]
    assert _parse_seasons("2021,2023") == [2021, 2023]


def test_parsed_discontiguous_list_is_made_contiguous_by_the_span():
    """`--train 2018,2023` must still load the years in between for history."""
    assert _contiguous_span(_parse_seasons("2018,2023"), [2025]) == list(range(2018, 2026))


# --- a week in progress is not a week in the past ---------------------------

def test_a_week_with_one_thursday_game_is_not_complete(monkeypatch):
    """TB@DAL on Thursday publishes stats for two teams while thirteen games
    are still to come. Calling that week "played" builds no placeholder rows,
    so everyone outside that game loses their projection on Sunday morning."""
    import pandas as pd

    from matchup_nightmares import cli

    games = pd.DataFrame([
        {"week": 1, "home_team": "DAL", "away_team": "TB"},
        {"week": 1, "home_team": "GB", "away_team": "CHI"},
        {"week": 2, "home_team": "DAL", "away_team": "GB"},
    ])
    stats = pd.DataFrame([
        {"week": 1, "team": "DAL"}, {"week": 1, "team": "TB"},
        {"week": 1, "team": "GB"}, {"week": 1, "team": "CHI"},
        {"week": 2, "team": "DAL"},            # week 2 half-reported
    ])
    monkeypatch.setattr(cli_nflverse(), "load_stats_player_week", lambda s, refresh=False: stats)
    monkeypatch.setattr(cli_schedules(), "load_schedule_frame", lambda s, refresh=False: games)
    assert cli._played_weeks(2026) == {1}


def cli_nflverse():
    from matchup_nightmares.ingest import nflverse
    return nflverse


def cli_schedules():
    from matchup_nightmares.ingest import schedules
    return schedules
