"""nflverse weekly player stats.

One CSV per season, published as a GitHub release asset and cached locally on
first use — the same fetch-once-then-read-from-disk pattern as
``clean/ids.py::load_crosswalk``.

Two things happen at this boundary and nowhere else:

1. **``player_id`` is renamed to ``gsis_id``.** The values are already in gsis
   form; the rename is what stops a silent collision downstream, because PFF's
   exports carry a ``player_id`` column too holding PFF's own numeric IDs. Two
   different ID spaces under one column name is a merge that produces
   ``player_id_x``/``player_id_y`` and a wrong answer that looks plausible.
2. **Postseason rows are dropped.** Week numbering restarts for the playoffs,
   so REG and POST rows would collide on ``(season, week)``.

Rows exist only for player-weeks with recorded plays: a bye or an inactive
produces no row rather than a zero-stat row. Trailing features therefore count
*games played*, which is what we want, but it also means a missing week is
never distinguishable from a week the player sat out.
"""

from __future__ import annotations

import httpx
import pandas as pd

from matchup_nightmares import paths

STATS_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/"
    "stats_player/stats_player_week_{season}.csv"
)

# Columns this pipeline depends on. nflverse ships ~150; we assert only on the
# ones a downstream failure would be traced back to, so an upstream addition
# elsewhere in the file is not a breaking change.
REQUIRED_COLUMNS = {
    "player_id", "player_display_name", "position", "team", "opponent_team",
    "season", "week", "season_type", "receptions", "targets", "receiving_yards",
    "receiving_tds", "target_share", "air_yards_share", "fantasy_points_ppr",
}

KEY = ["gsis_id", "season", "week"]


class NflverseSchemaError(Exception):
    """Raised when an export does not carry the columns or grain we rely on."""


def _fetch_season(season: int, refresh: bool = False) -> pd.DataFrame:
    dest = paths.nflverse_stats_file(season)
    if refresh or not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        resp = httpx.get(STATS_URL.format(season=season), timeout=120, follow_redirects=True)
        resp.raise_for_status()
        dest.write_bytes(resp.content)
    return pd.read_csv(dest, low_memory=False)


def load_stats_player_week(seasons: list[int], refresh: bool = False) -> pd.DataFrame:
    """Load regular-season weekly player stats for the given seasons."""
    frames = []
    for season in sorted(seasons):
        df = _fetch_season(season, refresh=refresh)

        missing = sorted(REQUIRED_COLUMNS - set(df.columns))
        if missing:
            raise NflverseSchemaError(
                f"stats_player_week_{season}: missing expected columns {missing}. "
                f"nflverse reshaped the export — check the release before trusting features."
            )

        df = df[df["season_type"] == "REG"].copy()
        if df.empty:
            raise NflverseSchemaError(f"stats_player_week_{season}: no REG rows")

        df = df.rename(columns={"player_id": "gsis_id"})

        dupes = df.duplicated(subset=KEY).sum()
        if dupes:
            raise NflverseSchemaError(
                f"stats_player_week_{season}: {dupes} duplicate {KEY} rows. "
                f"The weekly grain is not what it claims to be."
            )
        frames.append(df)

    return pd.concat(frames, ignore_index=True)


def season_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per-season row/player/week counts, for eyeballing an ingest."""
    return (
        df.groupby("season")
        .agg(rows=("gsis_id", "size"), players=("gsis_id", "nunique"), weeks=("week", "nunique"))
        .reset_index()
    )
