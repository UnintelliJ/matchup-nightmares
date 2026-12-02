"""Who else is missing, and how much of the target share leaves with them.

The single largest predictable jump in a receiver's usage is a teammate being
ruled out. If the WR1 who normally commands 28% of targets is inactive, that
share is redistributed, and the WR2's trailing average — built entirely from
weeks when the WR1 played — systematically understates him.

This is knowable on Friday from the injury report, so it clears Rule 1. What it
is *not* allowed to use is whether the player actually appeared in the box
score: that is a post-kickoff fact, and inferring absence from a missing stats
row would be exactly the kind of leak that looks like brilliant foresight.

Absence is therefore taken from ``report_status``, and the departing player's
weight is their *trailing* target share, not their share in the game itself.
"""

from __future__ import annotations

import httpx
import pandas as pd

from matchup_nightmares import paths

INJURIES_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/injuries/injuries_{season}.csv"
)

# 'Questionable' is excluded: roughly 70% of questionable players suit up, so
# treating it as absence would inject more noise than signal.
ABSENT_STATUSES = {"Out", "Doubtful"}

AVAILABILITY_FEATURES = [
    "teammate_share_out",
    "n_teammates_out",
]


class InjuriesSchemaError(Exception):
    """Raised when the injury report loses a column we depend on."""


def _fetch_season(season: int, refresh: bool = False) -> pd.DataFrame:
    dest = paths.NFLVERSE / f"injuries_{season}.csv"
    if refresh or not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        resp = httpx.get(INJURIES_URL.format(season=season), timeout=120, follow_redirects=True)
        resp.raise_for_status()
        dest.write_bytes(resp.content)
    return pd.read_csv(dest, low_memory=False)


def load_absences(seasons: list[int], refresh: bool = False) -> pd.DataFrame:
    """Regular-season player-weeks where a receiver was ruled out."""
    frames = []
    for season in sorted(seasons):
        df = _fetch_season(season, refresh=refresh)
        needed = {"season", "week", "team", "gsis_id", "position", "report_status", "game_type"}
        missing = sorted(needed - set(df.columns))
        if missing:
            raise InjuriesSchemaError(f"injuries_{season} missing {missing}")

        df = df[(df["game_type"] == "REG") & df["report_status"].isin(ABSENT_STATUSES)]
        df = df[df["position"].isin(["WR", "TE"])]
        frames.append(df[["season", "week", "team", "gsis_id"]])

    out = pd.concat(frames, ignore_index=True)
    return out.drop_duplicates(subset=["season", "week", "gsis_id"])


def attach_availability(
    stats: pd.DataFrame, seasons: list[int], refresh: bool = False
) -> pd.DataFrame:
    """Attach how much trailing target share is sidelined on the player's team.

    ``stats`` must already carry ``trail_target_share`` — the absent player's
    weight is what they were commanding *before* this week.
    """
    if "trail_target_share" not in stats.columns:
        raise ValueError("attach_availability requires trail_target_share")

    absences = load_absences(seasons, refresh=refresh)

    # A ruled-out player has no stats row that week, so their weight has to come
    # from an earlier one. This is a backward as-of lookup, NOT a groupby-last:
    # taking the player's last row overall would reach into future weeks and
    # weight this week's absence by form the player had not yet shown.
    weights = stats[["gsis_id", "season", "week", "trail_target_share"]].copy()
    weights["_period"] = weights["season"] * 100 + weights["week"]
    weights = weights.sort_values("_period").reset_index(drop=True)

    absent = absences.copy()
    absent["_period"] = absent["season"] * 100 + absent["week"]
    absent = absent.sort_values("_period").reset_index(drop=True)

    absent = pd.merge_asof(
        absent,
        weights[["gsis_id", "_period", "trail_target_share"]],
        on="_period",
        by="gsis_id",
        direction="backward",
    )

    team_out = (
        absent.groupby(["team", "season", "week"], as_index=False)
        .agg(
            teammate_share_out=("trail_target_share", "sum"),
            n_teammates_out=("gsis_id", "size"),
        )
    )

    before = len(stats)
    out = stats.merge(team_out, on=["team", "season", "week"], how="left")
    if len(out) != before:
        raise ValueError(f"availability join changed row count {before} -> {len(out)}")

    # No listed absences means none, not unknown.
    out["teammate_share_out"] = out["teammate_share_out"].fillna(0.0)
    out["n_teammates_out"] = out["n_teammates_out"].fillna(0).astype(int)
    return out
