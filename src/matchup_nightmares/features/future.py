"""Rows for a week that has not been played yet.

Everything else in this package is built *from* results: a player-week exists
because a game happened. Projecting week 1 of a new season inverts that — the
players and the fixture are known, the outcome is not.

The approach is to synthesise a placeholder row per player, with identity and
opponent filled in and every outcome column left NaN, and to insert it into the
frame *before* the trailing machinery runs. Then nothing special happens: the
same ``shift(1).rolling(...)`` that keeps a backtest honest computes this row's
trailing window from the player's last real games, which for a season opener
means the end of the previous season. Carrying features forward by hand would
mean reimplementing that logic with a different set of bugs.

Two facts make an opener projectable at all:

* ``season * 100 + week`` orders 202518 before 202601, so a trailing window
  rolls across the offseason without a special case.
* The 2026 schedule and betting lines are published weeks ahead, so game
  context is real rather than imputed.

What it cannot know: rookies have no history and fall back to the position
median, and a player who changed teams carries usage earned in a different
offence. Roughly a quarter of skill players move each year, so the team column
is taken from the new season's roster, never from last year's stats.
"""

from __future__ import annotations

import time
from pathlib import Path

import httpx
import pandas as pd

from matchup_nightmares import paths

ROSTER_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/rosters/roster_{season}.csv"
)

# Statuses that mean the player is on the active roster. RET/CUT players should
# not be projected at all.
ACTIVE_STATUSES = {"ACT", "RES", "E14"}

# Roster-feed codes that differ from the schedule feed's. Verified by diffing
# the two team sets for 2026 — AZ/ARI is the only divergence, but the check is
# cheap and a new one would otherwise drop a whole team silently.
ROSTER_TEAM_ALIASES = {"AZ": "ARI", "OAK": "LV", "SD": "LAC", "STL": "LA"}


class FutureDataError(Exception):
    """Raised when the inputs a future week needs are not published yet."""


# A roster file for a season in progress goes stale within days: players sign,
# get cut, and change teams every week. Re-fetched when it is older than this.
ROSTER_MAX_AGE_DAYS = 3


def _roster_is_stale(dest: Path, max_age_days: float) -> bool:
    if not dest.exists():
        return True
    age = time.time() - dest.stat().st_mtime
    return age > max_age_days * 86_400


def load_roster(
    season: int, refresh: bool = False, max_age_days: float = ROSTER_MAX_AGE_DAYS
) -> pd.DataFrame:
    """Team assignments for a season, including free-agent moves.

    **Re-fetched once it is a few days old.** Cached indefinitely, this file is
    a preseason snapshot for the rest of the year: a player signed in September
    is absent, gets no placeholder row, and therefore no projection at all —
    silently, because a missing player looks identical to a player who is not
    rostered. That is how Deebo Samuel, Stefon Diggs and Keenan Allen went
    unprojected through week 3 of 2026 while playing every game.
    """
    dest = paths.NFLVERSE / f"roster_{season}.csv"
    if refresh or _roster_is_stale(dest, max_age_days):
        dest.parent.mkdir(parents=True, exist_ok=True)
        resp = httpx.get(ROSTER_URL.format(season=season), timeout=120, follow_redirects=True)
        if resp.status_code == 404:
            raise FutureDataError(
                f"nflverse has no roster for {season} yet — team assignments are "
                f"required, since a quarter of skill players change teams."
            )
        resp.raise_for_status()
        dest.write_bytes(resp.content)

    df = pd.read_csv(dest, low_memory=False)
    needed = {"season", "team", "position", "gsis_id", "full_name", "status"}
    missing = sorted(needed - set(df.columns))
    if missing:
        raise FutureDataError(f"roster_{season} is missing {missing}")

    df = df[df["status"].isin(ACTIVE_STATUSES) & df["gsis_id"].notna()].copy()

    # The roster feed and the schedule feed disagree on Arizona: rosters say
    # AZ, schedules say ARI. Unmapped, the fixture join finds nothing and every
    # Arizona player vanishes from the projection with no error — the same
    # silent-drop shape as the OAK/LV mismatch in ingest/schedules.py.
    df["team"] = df["team"].replace(ROSTER_TEAM_ALIASES)

    return df[["gsis_id", "full_name", "position", "team"]].drop_duplicates("gsis_id")


def apply_roster_overrides(
    roster: pd.DataFrame,
    history: pd.DataFrame,
    overrides: dict[str, str],
) -> tuple[pd.DataFrame, list[str]]:
    """Hand-assert a player's team when the published roster is behind.

    nflverse rebuilds rosters on a schedule, so a signing is invisible for a
    few days — Najee Harris signed with the Giants on 2026-08-19 and was still
    absent from ``roster_2026`` the next day, even after a forced refresh.
    During the season the same lag applies to trades and elevations.

    An override supplies only the team. Identity and position come from the
    player's own history, so a typo cannot invent a player, and a name that
    never played is rejected rather than silently ignored.

    Returns the amended roster and a human-readable log, because an override is
    an unverified claim and should never change a projection quietly.
    """
    if not overrides:
        return roster, []

    known = (
        history[["gsis_id", "player_display_name", "position"]]
        .dropna(subset=["gsis_id"])
        .drop_duplicates("gsis_id")
    )
    lookup = {n.lower(): n for n in known["player_display_name"]}

    roster = roster.copy()
    log: list[str] = []

    for name, team in overrides.items():
        canonical = lookup.get(name.lower())
        if canonical is None:
            raise FutureDataError(
                f"override for {name!r} rejected: no player by that name has ever "
                f"played. An override sets a team, it cannot invent a player."
            )
        row = known[known["player_display_name"] == canonical].iloc[0]
        gid = row["gsis_id"]

        existing = roster["gsis_id"] == gid
        if existing.any():
            was = roster.loc[existing, "team"].iloc[0]
            if was == team:
                log.append(f"{canonical}: already on {team}, override redundant")
                continue
            roster.loc[existing, "team"] = team
            log.append(f"{canonical}: {was} -> {team} (overridden)")
        else:
            roster = pd.concat(
                [
                    roster,
                    pd.DataFrame(
                        [{
                            "gsis_id": gid,
                            "full_name": canonical,
                            "position": row["position"],
                            "team": team,
                        }]
                    ),
                ],
                ignore_index=True,
            )
            log.append(f"{canonical}: added to {team} (absent from the published roster)")

    return roster, log


def week_fixtures(schedule: pd.DataFrame, season: int, week: int) -> pd.DataFrame:
    """Per-team opponent for one week, long."""
    games = schedule[(schedule["season"] == season) & (schedule["week"] == week)]
    if games.empty:
        raise FutureDataError(f"no scheduled games for {season} week {week}")

    home = games[["home_team", "away_team"]].rename(
        columns={"home_team": "team", "away_team": "opponent_team"}
    )
    away = games[["away_team", "home_team"]].rename(
        columns={"away_team": "team", "home_team": "opponent_team"}
    )
    out = pd.concat([home, away], ignore_index=True)

    # Every team with a game anywhere in the season, so a caller can tell a bye
    # (team exists, no game this week) from a bad code (team exists nowhere).
    season_games = schedule[schedule["season"] == season]
    out.attrs["all_teams"] = set(season_games["home_team"]) | set(season_games["away_team"])
    return out


def build_future_rows(
    history: pd.DataFrame,
    season: int,
    week: int,
    roster: pd.DataFrame,
    fixtures: pd.DataFrame,
    positions: tuple[str, ...],
) -> pd.DataFrame:
    """One placeholder row per rostered player with a game that week.

    Columns match ``history`` so the two can be concatenated; every outcome
    column is NaN, which is what makes the row a projection rather than a
    result.
    """
    roster = roster[roster["position"].isin(positions)]

    # A team on the roster with no fixture row is either on a bye or a code the
    # alias map has missed. Byes are normal; an unmapped code drops 50+ players
    # without a word, so the two cases are separated here.
    unmatched = set(roster["team"]) - set(fixtures["team"])
    bye_teams = unmatched & set(fixtures.attrs.get("all_teams", unmatched))
    unknown = unmatched - bye_teams
    if unknown:
        raise FutureDataError(
            f"roster teams absent from the {season} schedule entirely: "
            f"{sorted(unknown)} — likely a team-code mismatch, not a bye. "
            f"Add them to ROSTER_TEAM_ALIASES."
        )

    rows = roster.merge(fixtures, on="team", how="inner")
    if rows.empty:
        raise FutureDataError(
            f"no rostered {positions} players have a {season} week {week} fixture"
        )

    out = pd.DataFrame(index=range(len(rows)), columns=history.columns, dtype="float64")
    out["gsis_id"] = rows["gsis_id"].to_numpy()
    out["player_display_name"] = rows["full_name"].to_numpy()
    out["position"] = rows["position"].to_numpy()
    out["team"] = rows["team"].to_numpy()
    out["opponent_team"] = rows["opponent_team"].to_numpy()
    out["season"] = season
    out["week"] = week

    # A bye is the absence of a fixture, so every row here is a real game.
    if "season_type" in out.columns:
        out["season_type"] = "REG"

    return out


def _add_players_missing_from_roster(
    roster: pd.DataFrame, stats: pd.DataFrame, season: int, positions: tuple[str, ...]
) -> tuple[pd.DataFrame, list[str]]:
    """Recover players who have played this season but are not on the roster file.

    The roster feed is a snapshot of who is *currently* rostered, so a player on
    a practice squad, or one the feed simply has not caught up with, can be
    absent while playing every week. His own game log is proof of both his
    existence and his team, and it is a better source than a file that omits
    him — so he is added from it rather than dropped.
    """
    played = stats[(stats["season"] == season) & stats["position"].isin(positions)]
    missing = played[~played["gsis_id"].isin(set(roster["gsis_id"]))]
    if missing.empty:
        return roster, []

    latest = (
        missing.sort_values(["season", "week"])
        .groupby("gsis_id", as_index=False)
        .last()[["gsis_id", "player_display_name", "position", "team"]]
        .rename(columns={"player_display_name": "full_name"})
    )
    log = [
        f"not on the {season} roster file; team taken from his week "
        f"{int(played[played.gsis_id == r.gsis_id].week.max())} game: {r.full_name} ({r.team})"
        for r in latest.itertuples()
    ]
    return pd.concat([roster, latest], ignore_index=True), log


def attach_future_week(
    stats: pd.DataFrame,
    season: int,
    week: int,
    schedule: pd.DataFrame,
    positions: tuple[str, ...],
    refresh: bool = False,
    overrides: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Append placeholder rows for an unplayed week to the results frame."""
    if ((stats["season"] == season) & (stats["week"] == week)).any():
        raise FutureDataError(
            f"{season} week {week} already has results — project a future week, "
            f"or use `mn review` to look back at a played one."
        )

    roster = load_roster(season, refresh=refresh)
    roster, recovered = _add_players_missing_from_roster(roster, stats, season, positions)
    roster, log = apply_roster_overrides(roster, stats, overrides or {})
    log = recovered + log
    fixtures = week_fixtures(schedule, season, week)
    future = build_future_rows(stats, season, week, roster, fixtures, positions)
    return pd.concat([stats, future], ignore_index=True), log
