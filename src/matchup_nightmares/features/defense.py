"""What the opposing defence has been giving up.

Built by aggregating the same weekly player stats from the defence's point of
view: for each (opponent_team, week), sum what WR/TE actually did against them,
then take a trailing mean of those weekly totals. No extra download — the data
is already on disk, viewed sideways.

Two leak-safety points:

1. The trailing mean must end at week N-1. A defence's season-long average
   includes the game being predicted, which is the outcome.
2. Splitting by position matters. A defence that shuts down outside receivers
   may be soft over the middle, and a blended number hides exactly the
   mismatch worth betting on.
"""

from __future__ import annotations

import pandas as pd

DEFENSE_FEATURES = [
    "def_ppr_allowed",
    "def_targets_allowed",
    "def_yards_allowed",
    "def_pos_ppr_allowed",
]


def _weekly_allowed(stats: pd.DataFrame, position: str | None = None) -> pd.DataFrame:
    """Per (defence, season, week) totals conceded to receivers."""
    df = stats if position is None else stats[stats["position"] == position]
    return (
        df.groupby(["opponent_team", "season", "week"], as_index=False)
        .agg(
            ppr=("fantasy_points_ppr", "sum"),
            targets=("targets", "sum"),
            yards=("receiving_yards", "sum"),
        )
        .rename(columns={"opponent_team": "defense_team"})
    )


def _trailing(df: pd.DataFrame, cols: dict[str, str], window: int) -> pd.DataFrame:
    """Trailing mean per defence, strictly excluding the current week."""
    df = df.copy()
    df["_period"] = df["season"] * 100 + df["week"]
    df = df.sort_values(["defense_team", "_period"]).reset_index(drop=True)

    grouped = df.groupby("defense_team", sort=False)
    for src, out in cols.items():
        shifted = grouped[src].shift(1)
        df[out] = (
            shifted.groupby(df["defense_team"], sort=False)
            .rolling(window=window, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
        )
    return df


def build_defense_features(stats: pd.DataFrame, window: int = 4) -> pd.DataFrame:
    """Trailing production allowed by each defence, overall and by position.

    ``window`` is 4 rather than 3: defensive totals aggregate a whole unit's
    week, so they are noisier per game than one player's own line and benefit
    from a slightly longer memory.

    The per-position split is built from whatever positions are actually in
    ``stats``. It used to be hard-coded to WR and TE, which silently produced an
    all-null column for every RB and QB once those positions were added — the
    join found no matching row and left NaN, with no error anywhere.
    """
    overall = _trailing(
        _weekly_allowed(stats),
        {"ppr": "def_ppr_allowed", "targets": "def_targets_allowed", "yards": "def_yards_allowed"},
        window,
    )[["defense_team", "season", "week", "def_ppr_allowed", "def_targets_allowed", "def_yards_allowed"]]

    positions = sorted(stats["position"].dropna().unique())
    by_pos = []
    for pos in positions:
        weekly = _weekly_allowed(stats, pos)
        if weekly.empty:
            continue
        p = _trailing(weekly, {"ppr": "def_pos_ppr_allowed"}, window)
        p["position"] = pos
        by_pos.append(p[["defense_team", "season", "week", "position", "def_pos_ppr_allowed"]])

    if not by_pos:
        raise ValueError("no positions found in stats; cannot build defence splits")

    return overall.merge(
        pd.concat(by_pos, ignore_index=True), on=["defense_team", "season", "week"], how="left"
    )


def attach_defense(stats: pd.DataFrame, window: int = 4) -> pd.DataFrame:
    """Join each player-week to what its opponent has been conceding."""
    feats = build_defense_features(stats, window=window)
    before = len(stats)
    out = stats.merge(
        feats,
        left_on=["opponent_team", "season", "week", "position"],
        right_on=["defense_team", "season", "week", "position"],
        how="left",
    ).drop(columns=["defense_team"])

    if len(out) != before:
        raise ValueError(f"defense join changed row count {before} -> {len(out)}")
    return out
