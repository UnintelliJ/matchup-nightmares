"""Game context: the betting market, the venue, and the rest situation.

The implied team total is the highest-value thing in here. A betting line is a
consensus forecast of how many points an offense will score, priced by people
with money at stake — it encodes injuries, matchup, pace and game script in one
number that no trailing average can reconstruct.

    home implied = total / 2 + spread / 2
    away implied = total / 2 - spread / 2

``spread_line`` is from the home team's perspective (positive = home favoured),
verified against 2023 results: corr(spread_line, home_margin) = +0.43, and the
formula reproduces mean home/away scoring to within a point.

⚠️ ``temp`` and ``wind`` here are *recorded* conditions, populated after the
game. Using them to train is fine — they were knowable at kickoff — but a live
game-day prediction has to use a forecast instead, which is a small train/serve
skew. They are excluded from the default feature set for that reason; weather
gets its own forecast-based ingest.
"""

from __future__ import annotations

import httpx
import pandas as pd

from matchup_nightmares import paths

SCHEDULES_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv"
)

REQUIRED_COLUMNS = {
    "season", "week", "game_type", "home_team", "away_team",
    "spread_line", "total_line", "roof", "home_rest", "away_rest", "div_game",
}

# Roofs where weather cannot matter.
INDOOR_ROOFS = {"dome", "closed"}

# stats_player_week applies the *current* franchise code retroactively; the
# schedule keeps the historical one. Only the Raiders differ across 2018-2025
# (verified: LA/LAR and LAC/SD already agree in both sources), but an unmapped
# code silently drops every game for that team, so it is normalised here rather
# than discovered later as a null column.
TEAM_ALIASES = {"OAK": "LV", "SD": "LAC", "STL": "LA"}


class SchedulesSchemaError(Exception):
    """Raised when the schedules export loses a column we depend on."""


def _fetch(refresh: bool = False) -> pd.DataFrame:
    dest = paths.NFLVERSE / "games.csv"
    if refresh or not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        resp = httpx.get(SCHEDULES_URL, timeout=120, follow_redirects=True)
        resp.raise_for_status()
        dest.write_bytes(resp.content)
    return pd.read_csv(dest, low_memory=False)


def load_schedule_frame(seasons: list[int], refresh: bool = False) -> pd.DataFrame:
    """Raw regular-season fixtures, team codes normalised.

    Exposed separately from ``load_game_context`` because projecting an unplayed
    week needs the fixture list itself — who plays whom — before any per-team
    context can be derived. Future seasons appear here well before kickoff:
    the 2026 schedule and its betting lines were published in August 2026.
    """
    df = _fetch(refresh=refresh)
    df = df[df["season"].isin(seasons) & (df["game_type"] == "REG")].copy()
    df["home_team"] = df["home_team"].replace(TEAM_ALIASES)
    df["away_team"] = df["away_team"].replace(TEAM_ALIASES)
    return df


def load_game_context(seasons: list[int], refresh: bool = False) -> pd.DataFrame:
    """One row per team-game: market expectation and venue context.

    Returned long (team, season, week) so it joins straight onto player-weeks.
    """
    df = _fetch(refresh=refresh)

    missing = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing:
        raise SchedulesSchemaError(f"schedules is missing {missing}")

    df = df[df["season"].isin(seasons) & (df["game_type"] == "REG")].copy()
    if df.empty:
        raise SchedulesSchemaError(f"no REG games for seasons {seasons}")

    df["home_team"] = df["home_team"].replace(TEAM_ALIASES)
    df["away_team"] = df["away_team"].replace(TEAM_ALIASES)

    df["is_indoor"] = df["roof"].isin(INDOOR_ROOFS).astype(int)
    half_total = df["total_line"] / 2.0
    half_spread = df["spread_line"] / 2.0

    home = pd.DataFrame(
        {
            "team": df["home_team"],
            "season": df["season"],
            "week": df["week"],
            "implied_team_total": half_total + half_spread,
            "implied_opp_total": half_total - half_spread,
            # Signed from this team's perspective: negative = favoured.
            "team_spread": -df["spread_line"],
            "game_total": df["total_line"],
            "is_home": 1,
            "rest_days": df["home_rest"],
            "is_indoor": df["is_indoor"],
            "div_game": df["div_game"],
        }
    )
    away = pd.DataFrame(
        {
            "team": df["away_team"],
            "season": df["season"],
            "week": df["week"],
            "implied_team_total": half_total - half_spread,
            "implied_opp_total": half_total + half_spread,
            "team_spread": df["spread_line"],
            "game_total": df["total_line"],
            "is_home": 0,
            "rest_days": df["away_rest"],
            "is_indoor": df["is_indoor"],
            "div_game": df["div_game"],
        }
    )

    out = pd.concat([home, away], ignore_index=True)

    # How lopsided the game is expected to be. A blowout in either direction
    # suppresses passing volume, so the absolute value carries the signal that
    # the signed spread does not.
    out["abs_spread"] = out["team_spread"].abs()

    dupes = out.duplicated(subset=["team", "season", "week"]).sum()
    if dupes:
        raise SchedulesSchemaError(f"{dupes} duplicate (team, season, week) rows")
    return out


GAME_CONTEXT_FEATURES = [
    "implied_team_total",
    "implied_opp_total",
    "team_spread",
    "abs_spread",
    "game_total",
    "is_home",
    "rest_days",
    "is_indoor",
    "div_game",
]
