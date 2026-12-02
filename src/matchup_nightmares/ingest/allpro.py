"""All-Pro selections, scraped from Wikipedia.

nflverse carries no awards data of any kind — not in ``players``, not in
``misc``, not in the Pro-Football-Reference mirrors — so this comes from
Wikipedia's per-season "YYYY All-Pro Team" articles, which are public,
CC BY-SA licensed, and structured as First team / Second team tables.

Two things make the parsing fiddly, and both are handled explicitly rather than
hoped away:

**Cells hold several players with no delimiter.** A wide receiver cell reads
``"Ja'Marr Chase, Cincinnati (AP, PFWA, TSN) Justin Jefferson, Minnesota (AP)"``
— the only reliable separator is the closing bracket of the selector list, so
records are pulled out with a regex rather than split on anything.

**Selectors are not the same as teams.** AP, PFWA and TSN all name All-Pro
sides, and a player can be PFWA first team while being AP *second* team — 2024
Derrick Henry appears in both columns for exactly that reason. The Associated
Press is the canonical selector, so ``AP`` means first team and ``AP-2`` second,
taken from the tag rather than from which column the name sat in.

Requests are cached on disk and paced; this is somebody's free encyclopedia.
"""

from __future__ import annotations

import io
import re
import time
from dataclasses import dataclass

import httpx
import pandas as pd

from matchup_nightmares import paths

WIKI_URL = "https://en.wikipedia.org/wiki/{season}_All-Pro_Team"

# Wikipedia asks for a descriptive agent that identifies the client.
USER_AGENT = "matchup-nightmares/0.1 (personal fantasy-football project)"

CACHE = paths.CACHE / "allpro"

# The AP is the selector that "All-Pro" colloquially means. Others are recorded
# but do not decide first/second team.
FIRST_TEAM_TAG = "AP"
SECOND_TEAM_TAG = "AP-2"

# "Name, Team (SELECTORS)" — the closing bracket is the only dependable
# boundary between consecutive players in one cell.
#
# The city group requires a letter and permits a trailing comma. Some entries
# are written "Keith Bulluck, Tennessee Titans, (AP-2)" with a comma before the
# bracket; without those guards the engine backtracks, matches a single space
# as the city, and silently folds the team into the player's name.
RECORD_RE = re.compile(r"([^(]+?),\s*([^,(]*[A-Za-z][^,(]*?)\s*,?\s*\(([^)]*)\)")

# Whatever separated the previous record from this one. A name starts with a
# letter, a digit (rare, but "2" never leads one), or a quote — never with
# punctuation, so anything before the first such character is debris.
LEADING_JUNK_RE = re.compile(r"^[^A-Za-z\"']+")

# Cities whose team depends on the season. St. Louis is the Cardinals through
# 1987 and the Rams from 1995 — mapping it statically would put Aaron Donald
# and Todd Gurley on a team that had left the city a decade before they played.
#
# These apply only to a *bare* city name. "Los Angeles Raiders" says which LA
# franchise it means, and must not be swallowed by the "Los Angeles" window —
# see the specificity rule in ``normalise_city``.
SEASONAL_CITIES = {
    "St. Louis": ((1960, 1987, "ARI"), (1995, 2015, "LA")),
    "Los Angeles": ((1946, 1994, "LA"), (2016, 2100, "LA")),
}

# Wikipedia writes city names; nflverse writes team codes. Only the ambiguous
# and relocated ones need mapping — the rest match on the city string.
CITY_TO_TEAM = {
    "New York Giants": "NYG", "New York Jets": "NYJ",
    "Los Angeles Rams": "LA", "Los Angeles Chargers": "LAC",
    "Los Angeles Raiders": "OAK", "Oakland": "OAK", "Las Vegas": "LV",
    "St. Louis Rams": "LA", "St. Louis Cardinals": "ARI",
    "San Diego": "LAC", "Houston Oilers": "TEN", "Tennessee Oilers": "TEN",
    "Baltimore Colts": "IND", "Phoenix": "ARI", "Arizona": "ARI",
    "Washington": "WAS", "Green Bay": "GB", "Kansas City": "KC",
    "New England": "NE", "New Orleans": "NO", "San Francisco": "SF",
    "Tampa Bay": "TB", "Buffalo": "BUF", "Baltimore": "BAL",
    "Cincinnati": "CIN", "Cleveland": "CLE", "Denver": "DEN",
    "Detroit": "DET", "Miami": "MIA", "Minnesota": "MIN",
    "Philadelphia": "PHI", "Pittsburgh": "PIT", "Seattle": "SEA",
    "Atlanta": "ATL", "Carolina": "CAR", "Chicago": "CHI",
    "Dallas": "DAL", "Indianapolis": "IND", "Jacksonville": "JAX",
    "Houston": "HOU", "Jacksonville Jaguars": "JAX",
    "Tennessee": "TEN", "New York": "NYG",  # bare "New York" is rare; Giants by convention
}


class AllProError(Exception):
    """Raised when a season page cannot be read or parsed."""


@dataclass(frozen=True)
class Selection:
    season: int
    player: str
    city: str
    team: str | None
    position: str
    team_designation: int  # 1 or 2
    selectors: tuple[str, ...]


def _fetch(season: int, refresh: bool = False, pause: float = 0.5) -> str:
    """One season's article, cached on disk."""
    dest = CACHE / f"{season}.html"
    if not refresh and dest.exists():
        return dest.read_text()

    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = httpx.get(
        WIKI_URL.format(season=season),
        headers={"User-Agent": USER_AGENT},
        timeout=60,
        follow_redirects=True,
    )
    if resp.status_code == 404:
        raise AllProError(f"no Wikipedia article for {season}")
    resp.raise_for_status()
    dest.write_text(resp.text)
    time.sleep(pause)  # be a good citizen
    return resp.text


def _static_match(city: str) -> tuple[str, str] | None:
    """Longest matching key in ``CITY_TO_TEAM``, as (key, code)."""
    if city in CITY_TO_TEAM:
        return city, CITY_TO_TEAM[city]
    # Longest-prefix match handles "New York Giants" vs a bare "New York".
    for name in sorted(CITY_TO_TEAM, key=len, reverse=True):
        if city.startswith(name):
            return name, CITY_TO_TEAM[name]
    return None


def _seasonal_match(city: str, season: int | None) -> tuple[str, str] | None:
    """Longest matching key in ``SEASONAL_CITIES`` for ``season``."""
    if season is None:
        return None
    for name, windows in SEASONAL_CITIES.items():
        if city.startswith(name):
            for lo, hi, code in windows:
                if lo <= season <= hi:
                    return name, code
    return None


def normalise_city(city: str, season: int | None = None) -> str | None:
    """Map a Wikipedia city string to an nflverse team code.

    ``season`` disambiguates cities that hosted different franchises at
    different times; without it those fall through to the static map.

    **The more specific string wins.** Both maps are matched by prefix, so
    "Los Angeles Raiders" matches the "Los Angeles" season window as well as
    its own entry, and letting the window win folds thirteen years of Raiders
    into the Rams — which is exactly what makes 1984 look like the greatest
    team-season ever assembled. The longer key is the one that actually names
    a franchise, so it takes precedence.
    """
    city = city.strip().rstrip(",").strip()
    if not city:
        return None

    static = _static_match(city)
    seasonal = _seasonal_match(city, season)
    if static and seasonal:
        return static[1] if len(static[0]) >= len(seasonal[0]) else seasonal[1]
    if seasonal:
        return seasonal[1]
    if static:
        return static[1]
    return None


def parse_cell(cell: str) -> list[tuple[str, str, tuple[str, ...]]]:
    """Pull (player, city, selectors) records out of one table cell."""
    if not isinstance(cell, str):
        return []
    out = []
    for player, city, sel in RECORD_RE.findall(cell):
        selectors = tuple(s.strip() for s in sel.split(",") if s.strip())
        out.append((_clean_name(player), city.strip(), selectors))
    return out


def _clean_name(player: str) -> str:
    """Trim separator debris off a captured name.

    The regex begins a record wherever the previous one ended, so any
    separator the page used lands on the front of the next name. Most seasons
    separate with whitespace alone; 2012 uses a semicolon, which otherwise
    produces a second, disconnected "; Champ Bailey" node.
    """
    return LEADING_JUNK_RE.sub("", player).strip()


def parse_season(html: str, season: int) -> list[Selection]:
    """Every AP first- and second-team selection on one season's page."""
    tables = pd.read_html(io.StringIO(html))

    picks: list[Selection] = []
    for table in tables:
        cols = [c[-1] if isinstance(c, tuple) else c for c in table.columns]
        if "Position" not in cols:
            continue
        table = table.copy()
        table.columns = cols

        for _, row in table.iterrows():
            position = str(row.get("Position", "")).strip()
            for column in ("First team", "Second team"):
                if column not in table.columns:
                    continue
                for player, city, selectors in parse_cell(row[column]):
                    # Designation comes from the AP tag, not the column: a
                    # player can be PFWA first team and AP second team.
                    if FIRST_TEAM_TAG in selectors:
                        designation = 1
                    elif SECOND_TEAM_TAG in selectors:
                        designation = 2
                    else:
                        continue  # a non-AP selector only; not an All-Pro here
                    picks.append(
                        Selection(
                            season=season,
                            player=player,
                            city=city,
                            team=normalise_city(city, season),
                            position=position,
                            team_designation=designation,
                            selectors=selectors,
                        )
                    )

    if not picks:
        raise AllProError(f"{season}: parsed no AP selections — page layout may have changed")
    return picks


def load_seasons(seasons: list[int], refresh: bool = False) -> pd.DataFrame:
    """All-Pro selections across many seasons, deduplicated."""
    rows: list[Selection] = []
    failures: list[str] = []
    for season in sorted(seasons):
        try:
            rows.extend(parse_season(_fetch(season, refresh=refresh), season))
        except (AllProError, ValueError) as exc:
            failures.append(f"{season}: {exc}")

    if not rows:
        raise AllProError(f"no seasons parsed. failures: {failures}")

    df = pd.DataFrame([
        {
            "season": s.season, "player": s.player, "city": s.city, "team": s.team,
            "position": s.position, "team_designation": s.team_designation,
            "selectors": ",".join(s.selectors),
        }
        for s in rows
    ])
    # A player can appear once per column; keep his best designation per season.
    df = df.sort_values("team_designation").drop_duplicates(
        subset=["season", "player"], keep="first"
    )
    df.attrs["failures"] = failures
    return df.reset_index(drop=True)
