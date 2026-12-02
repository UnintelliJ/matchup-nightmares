"""Data loading for the GUI, cached so the app stays responsive.

Fitting the models takes tens of seconds and assembling the feature frame takes
longer. Streamlit re-runs the whole script on every widget interaction, so
without caching a dropdown change would rebuild eight seasons of features.

Everything here is a pure function of its arguments, which is what makes the
caching safe. The Streamlit decorators are applied in the app rather than here,
so this module stays importable and testable without Streamlit installed.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from matchup_nightmares.backtest.lineup import SlotSpec
from matchup_nightmares.features.base import FEATURE_COLUMNS, assemble_player_week
from matchup_nightmares.ingest import espn
from matchup_nightmares.models import ensemble


@dataclass
class LeagueContext:
    """Everything the app needs about one league-week."""

    league_id: int
    team_id: int
    season: int
    week: int
    team_name: str
    opponent_id: int | None
    opponent_name: str | None
    spec: SlotSpec
    scoring_verdict: str
    scoring_diffs: list[str]
    raw: dict


def load_league_context(
    league_id: int, team_id: int, season: int, week: int
) -> LeagueContext:
    """League settings, matchup and lineup shape."""
    creds = espn.credentials_from_env()
    league = espn.fetch_league(
        league_id, season, views=("mRoster", "mTeam", "mSettings", "mMatchup"), creds=creds
    )
    teams = espn.list_teams(league).set_index("team_id")["team_name"]

    try:
        opp_id = espn.opponent_for(league, team_id, week)
    except espn.ESPNError:
        opp_id = None

    counts = espn.slot_counts(league)
    flex = counts.pop("FLEX", 0)
    verdict, diffs = espn.describe_scoring(league)

    return LeagueContext(
        league_id=league_id,
        team_id=team_id,
        season=season,
        week=week,
        team_name=str(teams.get(team_id, f"Team {team_id}")),
        opponent_id=opp_id,
        opponent_name=str(teams.get(opp_id)) if opp_id else None,
        spec=SlotSpec(counts=counts, flex=flex, flex_positions=("RB", "WR", "TE")),
        scoring_verdict=verdict,
        scoring_diffs=diffs,
        raw=league,
    )


def played_weeks(season: int) -> set[int]:
    """Weeks of ``season`` that are COMPLETE.

    Not "has any results": a Thursday night game publishes stats for two teams
    while thirteen games are still to come, and treating that week as history
    builds no placeholder rows, so every player outside the Thursday game
    silently loses his projection — on Sunday morning, which is the one moment
    the projection is needed.

    A week is history only once every team scheduled in it has a stat line.
    Refreshed every call, because this is the check that decides whether a week
    is a result or a forecast.
    """
    from matchup_nightmares.ingest import nflverse, schedules

    try:
        stats = nflverse.load_stats_player_week([season], refresh=True)
        games = schedules.load_schedule_frame([season])
    except Exception:  # noqa: BLE001 - the season may not be published at all
        return set()

    done: set[int] = set()
    for week, fixtures in games.groupby("week"):
        scheduled = set(fixtures["home_team"]) | set(fixtures["away_team"])
        reported = set(stats.loc[stats["week"] == week, "team"])
        if scheduled and scheduled <= reported:
            done.add(int(week))
    return done


def load_frame(season: int, week: int, train_seasons: tuple[int, ...]):
    """Feature frame plus every fitted model.

    Returns (history, week_rows, models). The week is projected as a future one
    whenever it has not been played, which is what lets the app run before
    kickoff.
    """
    train = list(train_seasons)
    played = played_weeks(season)
    # The current season is loaded even though training stops before it: a
    # week-6 projection is built from weeks 1-5, and omitting them projects
    # from last December without any visible sign that it did.
    last = season if played else max(train)
    df = assemble_player_week(
        list(range(min(train), last + 1)),
        project_week=None if week in played else (season, week),
    )
    hist = df[df["season"].isin(train)]
    wk = df[(df["season"] == season) & (df["week"] == week)]
    models = ensemble.fit_all(hist, FEATURE_COLUMNS)
    return hist, wk, models


def project_roster(
    league: dict, team_id: int, week_rows: pd.DataFrame, models: dict
) -> pd.DataFrame:
    """One team's rostered players, projected by the quantile model."""
    roster, _unmatched = espn.attach_gsis(espn.roster_frame(league, team_id))
    ids = set(roster.loc[roster["gsis_id"].notna(), "gsis_id"])
    pool = week_rows[week_rows["gsis_id"].isin(ids)].drop_duplicates("gsis_id").copy()
    # Injured players stay in the frame so the app can say who is out, but are
    # marked; the app removes them before choosing or simulating a lineup.
    if pool.empty:
        return pool

    extra = roster[["gsis_id", "injury_status", "started"]].rename(
        columns={"started": "espn_started"}
    )
    pool = pool.merge(extra, on="gsis_id", how="left")
    pool["unavailable"] = ~pool["gsis_id"].isin(espn.startable_ids(roster))
    pool["proj_points"] = ensemble.predict_points(
        models["quantile"], pool[FEATURE_COLUMNS], pool["house_line"].to_numpy()
    )
    return pool


def project_free_agents(
    league_id: int, season: int, week_rows: pd.DataFrame, models: dict, limit: int = 300
) -> pd.DataFrame:
    """Available players, projected the same way as the roster."""
    creds = espn.credentials_from_env()
    avail = espn.free_agents(league_id, season, creds=creds, limit=limit)
    avail, _unmatched = espn.attach_gsis(avail)

    ids = set(avail.loc[avail["gsis_id"].notna(), "gsis_id"])
    pool = week_rows[week_rows["gsis_id"].isin(ids)].drop_duplicates("gsis_id").copy()
    if pool.empty:
        return pool

    pool = pool.merge(
        avail[["gsis_id", "percent_owned", "injury_status"]], on="gsis_id", how="left"
    )
    pool["proj_points"] = ensemble.predict_points(
        models["quantile"], pool[FEATURE_COLUMNS], pool["house_line"].to_numpy()
    )
    return pool


def kickoffs(season: int, week: int) -> dict[str, str]:
    """Each team's kickoff that week, as "Thu 8:15 PM".

    Lineups lock player by player at kickoff, so a Thursday starter has to be
    decided days before the rest of the lineup — the one ordering fact a
    lineup screen cannot leave out.
    """
    from matchup_nightmares.ingest import schedules

    games = schedules.load_schedule_frame([season])
    games = games[games["week"] == week]
    out: dict[str, str] = {}
    for _, g in games.iterrows():
        t = pd.to_datetime(f"{g['gameday']} {g['gametime']}")
        label = f"{t:%a} {t:%-I:%M %p}"
        out[g["home_team"]] = out[g["away_team"]] = label
    return out
