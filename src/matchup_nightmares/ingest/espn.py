"""Read a real ESPN fantasy league: roster, waiver wire, and scoring rules.

ESPN's fantasy API is undocumented but stable, and read-only for our purposes.
A private league requires two cookies, ``espn_s2`` and ``SWID``, which are
account credentials — they are read from the environment and never printed,
logged, or written to a file by this module. Put them in a gitignored ``.env``:

    ESPN_S2=AEB...
    ESPN_SWID={XXXXXXXX-XXXX-...}

The league id is not a secret; it is in the URL of your league page.

Players are joined to nflverse by ``espn_id`` through the DynastyProcess
crosswalk that ``clean/ids.py`` already uses — an exact key, not a name match,
which matters because ESPN writes "Kenneth Walker III" and "A.J. Brown" with
their own punctuation conventions.

⚠️ Scoring: this model's target is nflverse ``fantasy_points_ppr``. A league
that is half-PPR, or awards 6 points for passing touchdowns, scores differently
and every projection is quietly mis-scaled. ``describe_scoring`` reads the
league's real settings so that mismatch is reported rather than assumed away.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import httpx
import pandas as pd

from matchup_nightmares import paths
from matchup_nightmares.clean import ids

BASE_URL = (
    "https://lm-api-reads.fantasy.espn.com/apis/v3/games/ffl/seasons/{season}"
    "/segments/0/leagues/{league_id}"
)

# ESPN's numeric position ids.
POSITION_BY_ID = {1: "QB", 2: "RB", 3: "WR", 4: "TE", 5: "K", 16: "DST"}

# Lineup slots that mean "not started".
BENCH_SLOTS = {20, 21}  # 20 = bench, 21 = injured reserve

# Designations that mean the player will not play this week. QUESTIONABLE is
# deliberately absent — most questionable players suit up — but it is shown
# wherever a lineup is. DOUBTFUL is included: doubtful players almost never play,
# and the week review already treats them as ruled out.
UNAVAILABLE = frozenset({"OUT", "INJURY_RESERVE", "SUSPENSION", "DOUBTFUL"})


def startable_ids(roster: pd.DataFrame) -> set[str]:
    """gsis_ids a lineup may actually use.

    The projection knows nothing about injuries — it is built from the games a
    player did play — so an injured-reserve receiver still projects 14 points
    and the optimiser starts him over a healthy one. This is the filter that
    stops that, and every lineup decision has to go through it.
    """
    status = roster.get("injury_status", pd.Series(index=roster.index, dtype=object))
    ok = roster["gsis_id"].notna() & ~status.isin(UNAVAILABLE)
    return set(roster.loc[ok, "gsis_id"])


# Scoring stat ids we care about, and what PPR expects them to be.
PPR_EXPECTED = {
    53: ("reception", 1.0),
    42: ("receiving yard", 0.1),
    43: ("receiving TD", 6.0),
    24: ("rushing yard", 0.1),
    25: ("rushing TD", 6.0),
    3: ("passing yard", 0.04),
    4: ("passing TD", 4.0),
    20: ("interception thrown", -2.0),
}


class ESPNError(Exception):
    """Raised when the league cannot be read."""


@dataclass(frozen=True)
class Credentials:
    espn_s2: str | None
    swid: str | None

    @property
    def cookies(self) -> dict[str, str]:
        if not self.espn_s2 or not self.swid:
            return {}
        return {"espn_s2": self.espn_s2, "SWID": self.swid}

    @property
    def present(self) -> bool:
        return bool(self.espn_s2 and self.swid)


def credentials_from_env(env_file: str | None = None) -> Credentials:
    """Cookies from the environment, loading the gitignored .env if present.

    The default path is anchored to the repo root, not the working directory —
    a relative ".env" would silently find nothing when the command is run from
    a subdirectory, and the failure would look identical to "no credentials".

    Values are never echoed, logged, or written anywhere by this module; only
    their presence is ever reported. Real environment variables win over the
    file, so a one-off `ESPN_S2=... mn espn-sync` still works.
    """
    path = Path(env_file) if env_file is not None else paths.ROOT / ".env"
    try:
        from dotenv import load_dotenv

        load_dotenv(path, override=False)
    except ImportError:  # pragma: no cover - dotenv is a declared dependency
        pass

    return Credentials(os.environ.get("ESPN_S2"), os.environ.get("ESPN_SWID"))


def fetch_league(
    league_id: int,
    season: int,
    views: tuple[str, ...] = ("mRoster", "mTeam", "mSettings"),
    creds: Credentials | None = None,
    timeout: float = 60.0,
    scoring_period: int | None = None,
) -> dict:
    """One league payload with the requested views.

    ``scoring_period`` asks for rosters as they stood in that NFL week rather
    than as they stand now — which is what makes a past week reviewable.
    """
    creds = creds or credentials_from_env()
    url = BASE_URL.format(season=season, league_id=league_id)
    params = [("view", v) for v in views]
    if scoring_period is not None:
        params.append(("scoringPeriodId", str(scoring_period)))

    resp = httpx.get(url, params=params, cookies=creds.cookies, timeout=timeout,
                     follow_redirects=True)

    if resp.status_code == 401:
        hint = (
            "the league is private and ESPN_S2 / ESPN_SWID are not set"
            if not creds.present
            else "the cookies are set but were rejected — they may have expired"
        )
        raise ESPNError(f"ESPN returned 401 for league {league_id}: {hint}")
    if resp.status_code == 404:
        raise ESPNError(f"no league {league_id} in season {season}")
    resp.raise_for_status()
    return resp.json()


FAN_URL = "https://fan.api.espn.com/apis/v2/fans/{swid}"


def my_teams(season: int, creds: Credentials | None = None, timeout: float = 60.0) -> pd.DataFrame:
    """Every fantasy team this account owns, across all leagues.

    One ESPN account is one set of cookies, and those cookies reach every
    league the account is in — a second league needs no second credential.
    This endpoint is how the league ids are found without hunting through URLs.

    ESPN's naming is inverted from what you would expect: ``entryId`` is the
    TEAM id and ``groupId`` is the LEAGUE id.
    """
    creds = creds or credentials_from_env()
    if not creds.swid:
        raise ESPNError("ESPN_SWID is required to list your leagues")

    resp = httpx.get(
        FAN_URL.format(swid=creds.swid),
        params={"featureFlags": "expandAthlete", "displayEvents": "true",
                "displayNow": "true", "recentDays": "30"},
        cookies=creds.cookies,
        timeout=timeout,
        follow_redirects=True,
    )
    if resp.status_code == 401:
        raise ESPNError("ESPN rejected the cookies when listing leagues")
    resp.raise_for_status()

    rows = []
    for pref in resp.json().get("preferences", []) or []:
        entry = pref.get("metaData", {}).get("entry", {})
        if not entry:
            continue
        groups = entry.get("groups") or []
        if not groups:
            continue
        rows.append(
            {
                "team_name": entry.get("entryMetadata", {}).get("teamName")
                or entry.get("name")
                or f"Team {entry.get('entryId')}",
                "league_id": groups[0].get("groupId"),
                "team_id": entry.get("entryId"),
                "season": entry.get("seasonId"),
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        raise ESPNError("the fan endpoint returned no fantasy teams")
    out = out[out["season"] == season] if "season" in out else out
    if out.empty:
        raise ESPNError(f"no fantasy teams found for season {season}")
    return out.reset_index(drop=True)


def slugify(name: str) -> str:
    """A filename-safe stub from a team name, for per-league roster files."""
    keep = [c.lower() if c.isalnum() else "_" for c in name]
    slug = "".join(keep).strip("_")
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug or "team"


def list_teams(league: dict) -> pd.DataFrame:
    """Team ids and names, so a user can find their own."""
    rows = []
    for t in league.get("teams", []):
        name = t.get("name") or " ".join(
            filter(None, [t.get("location"), t.get("nickname")])
        )
        rows.append({"team_id": t.get("id"), "team_name": name.strip() or f"Team {t.get('id')}"})
    if not rows:
        raise ESPNError("league payload contained no teams")
    return pd.DataFrame(rows).sort_values("team_id")


def _entries(team: dict) -> list[dict]:
    return team.get("roster", {}).get("entries", []) or []


def roster_frame(league: dict, team_id: int) -> pd.DataFrame:
    """One row per rostered player, with ESPN's own ids and slot."""
    team = next((t for t in league.get("teams", []) if t.get("id") == team_id), None)
    if team is None:
        raise ESPNError(f"team {team_id} is not in this league")

    rows = []
    for entry in _entries(team):
        player = entry.get("playerPoolEntry", {}).get("player", {}) or {}
        pos_id = player.get("defaultPositionId")
        rows.append(
            {
                "espn_id": player.get("id"),
                "name": player.get("fullName"),
                "position": POSITION_BY_ID.get(pos_id, f"POS{pos_id}"),
                "slot_id": entry.get("lineupSlotId"),
                "started": entry.get("lineupSlotId") not in BENCH_SLOTS,
                "injury_status": player.get("injuryStatus"),
            }
        )
    if not rows:
        raise ESPNError(f"team {team_id} has an empty roster")
    return pd.DataFrame(rows)


def attach_gsis(roster: pd.DataFrame, refresh: bool = False) -> tuple[pd.DataFrame, list[str]]:
    """Join ESPN ids to nflverse gsis_ids via the DynastyProcess crosswalk.

    Returns the joined frame and the names that could not be resolved. An
    unmatched player is usually a kicker, a defence, or a rookie the crosswalk
    has not picked up yet — all worth reporting rather than dropping quietly.
    """
    walk = ids.load_crosswalk(refresh=refresh)
    if "espn_id" not in walk.columns:
        raise ESPNError("crosswalk has no espn_id column")

    walk = walk[walk["espn_id"].notna() & walk["gsis_id"].notna()][["espn_id", "gsis_id"]]
    walk = walk.assign(espn_id=walk["espn_id"].astype(float).astype("Int64"))

    out = roster.assign(espn_id=roster["espn_id"].astype("Int64")).merge(
        walk, on="espn_id", how="left"
    )
    unmatched = out.loc[out["gsis_id"].isna(), "name"].dropna().tolist()
    return out, unmatched


def free_agents(
    league_id: int,
    season: int,
    creds: Credentials | None = None,
    limit: int = 300,
    timeout: float = 90.0,
) -> pd.DataFrame:
    """Everyone available: free agents and players on waivers.

    ESPN drives this endpoint through an ``x-fantasy-filter`` header rather
    than query parameters, and returns nothing useful without it. Sorted by
    percent-owned, which is a decent proxy for "recently dropped and probably
    a mistake" — the players worth a claim are rarely the ones nobody rosters.
    """
    creds = creds or credentials_from_env()
    filt = json.dumps(
        {
            "players": {
                "filterStatus": {"value": ["FREEAGENT", "WAIVERS"]},
                "limit": limit,
                "sortPercOwned": {"sortAsc": False, "sortPriority": 1},
            }
        }
    )
    resp = httpx.get(
        BASE_URL.format(season=season, league_id=league_id),
        params={"view": "kona_player_info"},
        cookies=creds.cookies,
        headers={"x-fantasy-filter": filt},
        timeout=timeout,
        follow_redirects=True,
    )
    if resp.status_code == 401:
        raise ESPNError("ESPN rejected the cookies when listing free agents")
    resp.raise_for_status()

    rows = []
    for entry in resp.json().get("players", []) or []:
        p = entry.get("player", {}) or {}
        rows.append(
            {
                "espn_id": p.get("id"),
                "name": p.get("fullName"),
                "position": POSITION_BY_ID.get(p.get("defaultPositionId"), "?"),
                "percent_owned": (p.get("ownership") or {}).get("percentOwned", 0.0),
                "injury_status": p.get("injuryStatus"),
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        raise ESPNError("no available players returned")
    return out


def opponent_for(league: dict, team_id: int, week: int) -> int:
    """Which team you play in a given week.

    Needs the ``mMatchup`` view. Fantasy weeks are ``matchupPeriodId``, which is
    not always the NFL week — playoff rounds can span two — so this returns what
    the league itself says rather than assuming they line up.
    """
    for m in league.get("schedule", []) or []:
        if m.get("matchupPeriodId") != week:
            continue
        home = (m.get("home") or {}).get("teamId")
        away = (m.get("away") or {}).get("teamId")
        if team_id == home:
            return away
        if team_id == away:
            return home
    raise ESPNError(f"team {team_id} has no week {week} matchup in this league")


# ESPN lineup slot ids, as the names a manager sees.
SLOT_NAMES = {0: "QB", 2: "RB", 4: "WR", 6: "TE", 16: "D/ST", 17: "K",
              20: "BENCH", 21: "IR", 23: "FLEX"}


def fetch_week(
    league_id: int, season: int, week: int, creds: Credentials | None = None
) -> dict:
    """A played week: locked lineups, per-player points, and final scores.

    This is what makes a missed snapshot recoverable. ESPN keeps each team's
    lineup exactly as it locked, with every player's points under the league's
    own scoring. What it does not keep is the injury designation each player
    carried before kickoff, or any projection — those still need a snapshot or
    a leak-safe recomputation.
    """
    return fetch_league(
        league_id, season,
        views=("mBoxscore", "mMatchupScore", "mTeam", "mSettings"),
        creds=creds, scoring_period=week,
    )


def _week_matchup(payload: dict, team_id: int, week: int) -> tuple[dict, dict, dict | None]:
    for m in payload.get("schedule", []) or []:
        if m.get("matchupPeriodId") != week:
            continue
        home, away = m.get("home") or {}, m.get("away")
        if home.get("teamId") == team_id:
            return m, home, away
        if away and away.get("teamId") == team_id:
            return m, away, home
    raise ESPNError(f"team {team_id} has no matchup in week {week}")


def week_result(payload: dict, team_id: int, week: int) -> dict:
    """Final score for one team's matchup. ``won`` is None until decided."""
    m, mine, theirs = _week_matchup(payload, team_id, week)
    winner = m.get("winner")
    if theirs is None:
        won = None  # a bye week
    elif winner in ("HOME", "AWAY"):
        home_id = (m.get("home") or {}).get("teamId")
        won = (winner == "HOME") == (home_id == team_id)
    else:
        won = None  # UNDECIDED, or a tie
    return {
        "points": float(mine.get("totalPoints") or 0.0),
        "opponent_id": theirs.get("teamId") if theirs else None,
        "opponent_points": float(theirs.get("totalPoints") or 0.0) if theirs else None,
        "won": won,
    }


def week_lineup(payload: dict, team_id: int, week: int) -> pd.DataFrame:
    """One team's roster in a played week: slot as locked and points scored.

    Points are ESPN's ``appliedStatTotal`` — the league's own scoring, which is
    the currency the matchup was decided in, and not necessarily full PPR.
    """
    _m, side, _ = _week_matchup(payload, team_id, week)
    entries = (side.get("rosterForCurrentScoringPeriod") or {}).get("entries") or []
    if not entries:
        raise ESPNError(
            f"team {team_id} week {week}: no lineup in the payload — "
            f"was it fetched with fetch_week?"
        )
    rows = []
    for e in entries:
        ppe = e.get("playerPoolEntry") or {}
        player = ppe.get("player") or {}
        slot_id = e.get("lineupSlotId")
        pos_id = player.get("defaultPositionId")
        rows.append(
            {
                "espn_id": player.get("id"),
                "name": player.get("fullName"),
                "position": POSITION_BY_ID.get(pos_id, f"POS{pos_id}"),
                "slot_id": slot_id,
                "slot": SLOT_NAMES.get(slot_id, f"SLOT{slot_id}"),
                "started": slot_id not in BENCH_SLOTS,
                "espn_points": float(ppe.get("appliedStatTotal") or 0.0),
            }
        )
    return pd.DataFrame(rows)


def matchup_weeks(league: dict) -> list[int]:
    """Every fantasy week the league has scheduled."""
    return sorted(
        {m.get("matchupPeriodId") for m in league.get("schedule", []) or [] if m.get("matchupPeriodId")}
    )


def describe_scoring(league: dict) -> tuple[str, list[str]]:
    """Compare the league's scoring to the PPR the model is trained on.

    Returns a one-line verdict and the specific divergences.
    """
    items = (
        league.get("settings", {})
        .get("scoringSettings", {})
        .get("scoringItems", [])
    )
    if not items:
        return "scoring settings unavailable — assuming full PPR", []

    actual = {i.get("statId"): i.get("points") for i in items}
    diffs = []
    for stat_id, (label, expected) in PPR_EXPECTED.items():
        got = actual.get(stat_id)
        if got is None:
            continue
        if abs(float(got) - expected) > 1e-6:
            diffs.append(f"{label}: league {got} vs model {expected}")

    if not diffs:
        return "league scoring matches the model's full-PPR target", []

    rec = actual.get(53)
    if rec is not None and abs(float(rec) - 1.0) > 1e-6:
        headline = f"⚠ this is NOT full PPR — a reception is worth {rec}, not 1.0"
    else:
        headline = "⚠ league scoring diverges from the model's target"
    return headline, diffs


def slot_counts(league: dict) -> dict[str, int]:
    """Starting-lineup shape, as {position: count} plus a FLEX count."""
    raw = league.get("settings", {}).get("rosterSettings", {}).get("lineupSlotCounts", {})
    slot_names = {"0": "QB", "2": "RB", "4": "WR", "6": "TE", "23": "FLEX"}
    out: dict[str, int] = {}
    for slot_id, name in slot_names.items():
        n = int(raw.get(slot_id, 0) or 0)
        if n:
            out[name] = n
    return out
