"""Per-play coverage scheme, joined to who was actually targeted.

Neither source is sufficient alone. ``pbp_participation`` charts the defensive
scheme on each play but records no outcome; ``pbp`` records the outcome and the
targeted receiver but carries no coverage columns (verified against the 2021
parquet). They join on (game_id, play_id).

Only dropbacks are charted — roughly 38-50% of plays depending on season, which
is essentially all pass plays and exactly the subset we care about. That the
charted share is stable through 2025 is what makes this Rule-1 safe: the feed
is alive, not a discontinued NGS artefact.
"""

from __future__ import annotations

import httpx
import pandas as pd

from matchup_nightmares import paths

PBP_URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{season}.parquet"
PARTICIPATION_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/pbp_participation/"
    "pbp_participation_{season}.csv"
)

# Only what the scheme features need — pbp is ~400 columns and 20MB per season.
PBP_COLUMNS = [
    "game_id", "play_id", "season", "week", "season_type",
    "receiver_player_id", "complete_pass", "yards_gained", "pass_touchdown",
]

PARTICIPATION_COLUMNS = [
    "nflverse_game_id", "play_id", "defense_man_zone_type", "defense_coverage_type",
]


class ParticipationError(Exception):
    """Raised when the coverage feed is missing or has lost a column."""


def _cached(url: str, dest, reader, refresh: bool = False):
    if refresh or not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        resp = httpx.get(url, timeout=300, follow_redirects=True)
        resp.raise_for_status()
        dest.write_bytes(resp.content)
    return reader(dest)


def load_targeted_coverage(seasons: list[int], refresh: bool = False) -> pd.DataFrame:
    """One row per charted target: who was thrown to, against which coverage.

    Returns season, week, gsis_id (receiver), man/zone, coverage type, and the
    PPR value of the play.
    """
    frames = []
    for season in sorted(seasons):
        pbp = _cached(
            PBP_URL.format(season=season),
            paths.NFLVERSE / f"pbp_{season}.parquet",
            lambda p: pd.read_parquet(p, columns=PBP_COLUMNS),
            refresh=refresh,
        )
        part = _cached(
            PARTICIPATION_URL.format(season=season),
            paths.NFLVERSE / f"participation_{season}.csv",
            lambda p: pd.read_csv(p, low_memory=False, usecols=PARTICIPATION_COLUMNS),
            refresh=refresh,
        )

        pbp = pbp[(pbp["season_type"] == "REG") & pbp["receiver_player_id"].notna()]
        merged = pbp.merge(
            part,
            left_on=["game_id", "play_id"],
            right_on=["nflverse_game_id", "play_id"],
            how="inner",
        )
        merged = merged[merged["defense_man_zone_type"].notna()]
        if merged.empty:
            raise ParticipationError(f"no charted coverage plays for {season}")
        frames.append(merged)

    out = pd.concat(frames, ignore_index=True)

    # PPR value of the target itself: a reception is a point, plus a tenth per
    # yard, plus six for the score.
    out["ppr"] = (
        out["complete_pass"].fillna(0)
        + 0.1 * out["yards_gained"].fillna(0) * out["complete_pass"].fillna(0)
        + 6.0 * out["pass_touchdown"].fillna(0)
    )
    out["is_zone"] = (out["defense_man_zone_type"] == "ZONE_COVERAGE").astype(int)

    return out.rename(columns={"receiver_player_id": "gsis_id"})[
        ["gsis_id", "season", "week", "is_zone", "defense_coverage_type", "ppr"]
    ]


def defense_scheme_rates(seasons: list[int], refresh: bool = False) -> pd.DataFrame:
    """Per (defence, season, week): what fraction of charted dropbacks were zone.

    Built from every charted play, not just targeted ones, so the rate reflects
    what the defence actually calls.
    """
    frames = []
    for season in sorted(seasons):
        pbp = _cached(
            PBP_URL.format(season=season),
            paths.NFLVERSE / f"pbp_{season}.parquet",
            lambda p: pd.read_parquet(p, columns=["game_id", "play_id", "season", "week",
                                                  "season_type", "defteam"]),
            refresh=refresh,
        )
        part = _cached(
            PARTICIPATION_URL.format(season=season),
            paths.NFLVERSE / f"participation_{season}.csv",
            lambda p: pd.read_csv(p, low_memory=False, usecols=PARTICIPATION_COLUMNS),
            refresh=refresh,
        )
        pbp = pbp[pbp["season_type"] == "REG"]
        m = pbp.merge(part, left_on=["game_id", "play_id"],
                      right_on=["nflverse_game_id", "play_id"], how="inner")
        m = m[m["defense_man_zone_type"].notna()]
        frames.append(m)

    allp = pd.concat(frames, ignore_index=True)
    allp["is_zone"] = (allp["defense_man_zone_type"] == "ZONE_COVERAGE").astype(int)

    return (
        allp.groupby(["defteam", "season", "week"], as_index=False)
        .agg(zone_rate=("is_zone", "mean"), charted_plays=("is_zone", "size"))
        .rename(columns={"defteam": "defense_team"})
    )
