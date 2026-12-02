"""Feature construction, and the as-of machinery that keeps it honest.

README rule 2: features are not trusted to filter themselves, they are
*prevented* from seeing. Everything here is built so that a row describing
week N can only ever be computed from strictly-earlier rows.

Two mechanisms do that work, and they are deliberately different:

``DataContext``
    A restricted view. ``as_of(season, week)`` returns rows strictly before
    that kickoff and there is no method that returns anything else. Used where
    a genuine point-in-time query is needed — currently the rookie fallback.

``add_trailing_features``
    A vectorised ``shift(1)`` then ``rolling(...)``. Shifting first is what
    guarantees a row can never see its own game; the rolling window then only
    ever spans rows that were already in the past. This avoids one
    ``as_of()`` call per row, which would be an O(n) Python loop over ~14k rows.

The ordering ``season * 100 + week`` is the single trick that makes season
boundaries free: week is always <= 18, so 201817 < 201901 and a trailing
window rolls from the end of one season into the start of the next without a
special case.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from matchup_nightmares.clean import ids
from matchup_nightmares.features import availability, defense, future, scheme
from matchup_nightmares.ingest import nflverse, participation, schedules
from matchup_nightmares.ingest import pff as pff_ingest

# Positions this model covers. WR/TE are fully described by receiving_summary.
# RBs are included once rushing_summary is on disk: receiving alone is 38% of an
# RB's PPR (2025), so modelling them on it would mean projecting a player from
# the smaller half of his job.
POSITIONS = ("WR", "TE", "RB", "QB")

# Positions that need the rushing report to be adequately described. A WR with
# a jet sweep does not; an RB does — and nor does a mobile QB, whose legs are
# 18% of QB PPR and who already appears in rushing_summary.
RUSH_DEPENDENT = ("RB", "FB", "QB")

# Positions whose production is mostly passing. Their nflverse passing columns
# are zero for everyone else, so they are merged for all rows and simply sit at
# zero off-position rather than needing a separate frame.
PASS_DEPENDENT = ("QB",)

TARGET_COLUMN = "fantasy_points_ppr"

# nflverse box-score columns to build trailing means from. All are counting or
# rate stats known after a game has been played. fantasy_points_ppr is absent
# deliberately: its trailing mean IS the house line, so it enters the feature
# set as `house_line` rather than as a duplicate column.
NFLVERSE_TRAILING = {
    "targets": "trail_targets",
    "receptions": "trail_receptions",
    "receiving_yards": "trail_rec_yards",
    "target_share": "trail_target_share",
    "air_yards_share": "trail_air_yards_share",
}

# Passing, for QBs. nflverse already computes fantasy_points_ppr including
# passing — verified at r=0.9984 against hand-scored 0.04/4/-2 — so the target
# and the house line need no rework, only these inputs.
#
# `passing_epa` and `passing_cpoe` are the quality measures; volume (attempts)
# matters more for fantasy, since a QB who throws 40 times scores regardless of
# efficiency. `sacks_suffered` is included because sack yardage is negative
# fantasy points and is a stable offensive-line trait.
NFLVERSE_PASSING_TRAILING = {
    "attempts": "trail_pass_att",
    "completions": "trail_completions",
    "passing_yards": "trail_pass_yards",
    "passing_tds": "trail_pass_tds",
    "passing_interceptions": "trail_ints",
    "passing_epa": "trail_pass_epa",
    "passing_cpoe": "trail_cpoe",
    "sacks_suffered": "trail_sacks",
    "carries": "trail_carries",
    "rushing_yards": "trail_qb_rush_yards",
}

# PFF columns. These are the reason the PFF subscription exists — routes and
# the alignment split have no free equivalent.
PFF_TRAILING = {
    "routes": "trail_routes",
    "route_rate": "trail_route_rate",
    "yprr": "trail_yprr",
    "tprr": "trail_tprr",
    "slot_rate": "trail_slot_rate",
    "wide_rate": "trail_wide_rate",
    "inline_rate": "trail_inline_rate",
    "grades_pass_route": "trail_grade_route",
}

# PFF passing columns, namespaced by the loader. The charted ones are the whole
# point: nflverse records that a pass was intercepted, PFF records whether it
# was a bad decision (turnover_worthy_plays) or a receiver's drop. Pressure and
# time-to-throw are offensive-line and scheme traits invisible in a box score.
PFF_PASS_TRAILING = {
    "pass_dropbacks": "trail_dropbacks",
    "pass_big_time_throws": "trail_btt",
    "pass_btt_rate": "trail_btt_rate",
    "pass_turnover_worthy_plays": "trail_twp",
    "pass_twp_rate": "trail_twp_rate",
    "pass_avg_time_to_throw": "trail_ttt",
    "pass_def_gen_pressures": "trail_pressures",
    "pass_pressure_rate": "trail_pressure_rate",
    "pass_pressure_to_sack_rate": "trail_press_sack_rate",
    "pass_accuracy_percent": "trail_accuracy",
    "pass_avg_depth_of_target": "trail_pass_adot",
    "pass_grades_pass": "trail_grade_pass",
    "pass_scramble_rate": "trail_scramble_rate",
    "pass_td_per_dropback": "trail_td_per_db",
}

# PFF rushing columns, already namespaced by the loader. The charted ones —
# yards after contact, forced missed tackles, the gap/zone split — are what
# nflverse cannot produce, and they are the reason the rushing download exists.
# Volume (attempts, touches) matters more for RBs than efficiency, since
# fantasy scoring is overwhelmingly a volume game.
PFF_RUSH_TRAILING = {
    "rush_attempts": "trail_rush_att",
    "rush_total_touches": "trail_touches",
    "rush_run_plays": "trail_run_plays",
    "rush_yards": "trail_rush_yards",
    "rush_ypa": "trail_ypa",
    "rush_yco_attempt": "trail_yco_att",
    "rush_yards_after_contact": "trail_yac_contact",
    "rush_avoided_tackles": "trail_avoided",
    "rush_avoided_per_touch": "trail_avoided_per_touch",
    "rush_elusive_rating": "trail_elusive",
    "rush_breakaway_percent": "trail_breakaway_pct",
    "rush_explosive_rate": "trail_explosive_rate",
    "rush_gap_rate": "trail_gap_rate",
    "rush_grades_run": "trail_grade_run",
}

# The house line's trailing window, in games. Eight, not three: a 3-game mean
# swings hard on one outlier, and across 2019-2026 the 8-game window is better
# at every point in the season (MAE 4.79 vs 5.02 on 2019-23, 4.56 vs 4.75 on
# 2024-26). See docs/ and `mn backtest --window`.
HOUSE_WINDOW = 8

# Games into a season by which last season's mean stops counting.
PREV_SEASON_DECAY = 5

# Volatility stays on a short window even though the line does not — "erratic
# lately" is a different claim from "erratic over half a season".
STD_WINDOW = 3

# How far back to look when measuring whether a player has been beating his own
# line. Two windows, because the effect is not monotonic in length: the single
# previous week is nearly useless (corr -0.04) while the trailing three is the
# strongest signal on this target we have measured (-0.28).
RESIDUAL_WINDOWS = (3, 5)

RESIDUAL_MOMENTUM = ["resid_last", *[f"trail_resid{w}" for w in RESIDUAL_WINDOWS]]

# Same-week, but legitimately knowable before kickoff: the betting line is
# posted days early, the venue and rest situation are fixed by the schedule.
# This is the one category of current-week feature Rule 1 permits, and it is
# kept separate from the trailing columns so that distinction stays visible.
GAME_CONTEXT = list(schedules.GAME_CONTEXT_FEATURES)

FEATURE_COLUMNS = (
    list(NFLVERSE_TRAILING.values())
    + list(NFLVERSE_PASSING_TRAILING.values())
    + list(PFF_TRAILING.values())
    + list(PFF_RUSH_TRAILING.values())
    + list(PFF_PASS_TRAILING.values())
    + GAME_CONTEXT
    + list(defense.DEFENSE_FEATURES)
    + list(availability.AVAILABILITY_FEATURES)
    + RESIDUAL_MOMENTUM
    # scheme.SCHEME_FEATURES deliberately excluded — measured as no better than
    # noise, and it fails a shuffle test. See features/scheme.py for the numbers.
    # house_line_games, not n_prior_games: a raw career count is an artifact of
    # where the dataset starts, not a property of the player. It averages 14.5
    # in 2018-2020 and 29.4 in 2021 purely because 2021 is later, so a model
    # fitted against it extrapolates into a range it never saw and picks up a
    # systematic bias. What actually matters is how many games back the line,
    # which saturates at the window.
    + ["house_line", "trail_ppr_std", "house_line_games", "position"]
)


def _period(season: pd.Series | int, week: pd.Series | int):
    """Sortable integer for (season, week). Valid because week <= 18 < 100."""
    return season * 100 + week


class DataContext:
    """A view over player-weeks that cannot return the present or the future.

    The frame is sorted once on construction. ``as_of`` is the only accessor —
    there is deliberately no ``all()`` or ``__getitem__``, because the point is
    that calling code should not be able to reach a row it should not see.
    """

    def __init__(self, frame: pd.DataFrame) -> None:
        f = frame.copy()
        f["_period"] = _period(f["season"], f["week"])
        self._frame = f.sort_values("_period").reset_index(drop=True)

    def as_of(self, season: int, week: int) -> pd.DataFrame:
        """Rows strictly before this kickoff. Never same-week, never future."""
        return self._frame.loc[self._frame["_period"] < _period(season, week)]

    @property
    def periods(self) -> list[int]:
        return sorted(self._frame["_period"].unique().tolist())


def add_trailing_features(
    df: pd.DataFrame,
    columns: dict[str, str],
    id_col: str = "gsis_id",
    window: int = 3,
) -> pd.DataFrame:
    """Trailing mean of each column over the player's previous ``window`` games.

    The sort is load-bearing: ``shift``/``rolling`` operate on row order within
    each group and will silently produce wrong values on an unsorted frame.
    """
    df = df.copy()
    df["_period"] = _period(df["season"], df["week"])
    df = df.sort_values([id_col, "_period"]).reset_index(drop=True)

    grouped = df.groupby(id_col, sort=False)
    for src, out in columns.items():
        # shift(1) first: a row must never contribute to its own feature.
        shifted = grouped[src].shift(1)
        df[out] = (
            shifted.groupby(df[id_col], sort=False)
            .rolling(window=window, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
        )
    return df


def _asof_position_median(df: pd.DataFrame, column: str) -> pd.Series:
    """Position median computed only from rows before each row's own kickoff.

    Looped per distinct (season, week) — about 70 iterations — rather than per
    row. A global median would be the exact leak this project exists to avoid:
    it would encode how the rest of the season turned out.
    """
    ctx = DataContext(df)
    out = pd.Series(index=df.index, dtype=float)
    for period, rows in df.groupby(_period(df["season"], df["week"]), sort=True):
        season, week = divmod(int(period), 100)
        prior = ctx.as_of(season, week)
        if prior.empty:
            continue
        medians = prior.groupby("position")[column].median()
        out.loc[rows.index] = rows["position"].map(medians).to_numpy()
    return out


def add_prev_season_mean(
    df: pd.DataFrame, column: str = TARGET_COLUMN, min_games: int = 4
) -> pd.DataFrame:
    """Each player's per-game mean in the *previous* season.

    Strictly a completed-season fact, so it can be known in full before week 1
    — which is the point: it is the only view of a player that does not depend
    on how the current season has gone.

    Players with fewer than ``min_games`` last season get NaN. A two-game
    sample is mostly noise, and the blend below treats NaN as "no opinion"
    rather than as a zero.
    """
    per_season = (
        df.groupby(["gsis_id", "season"], sort=False)[column]
        .agg(prev_season_ppg="mean", prev_season_games="size")
        .reset_index()
    )
    per_season["season"] += 1  # attribute last season's mean to this one
    per_season.loc[per_season["prev_season_games"] < min_games, "prev_season_ppg"] = np.nan

    return df.merge(per_season, on=["gsis_id", "season"], how="left")


def add_house_line(
    df: pd.DataFrame,
    window: int = HOUSE_WINDOW,
    column: str = TARGET_COLUMN,
    prev_decay: int = PREV_SEASON_DECAY,
) -> pd.DataFrame:
    """Attach the house line and the target residual.

    The line is a player's trailing ``window``-game mean of ``column``, carried
    across season boundaries. Players with fewer than ``window`` prior games
    use however many they have — never zero-padded, because a zero would assert
    a bad performance that did not happen. Players with no history at all fall
    back to the as-of position median.

    **Early in a season the trailing window is blended with last season's
    per-game mean**, with a weight that decays linearly to nothing by the
    ``prev_decay``-th game. A trailing mean spanning the offseason is a claim
    that December's role survived free agency, a draft and a coaching change,
    and it measurably does not: across 2019–2026, last season's average beats
    the trailing line in week 1 of every single season, and the trailing line
    runs 0.8 points hot. Set ``prev_decay=0`` to disable the blend.
    """
    # First, because merging reindexes: every Series built below has to share an
    # index with the frame it is combined with, or the blend aligns on nothing.
    if prev_decay > 0 and "prev_season_ppg" not in df.columns:
        df = add_prev_season_mean(df, column=column)

    df = add_trailing_features(df, {column: "_house_raw"}, window=window)
    df["n_prior_games"] = df.groupby("gsis_id", sort=False).cumcount()
    # How many games the line is actually averaged over. Capped at the window
    # because a 9th prior game contributes nothing to an 8-game mean.
    df["house_line_games"] = df["n_prior_games"].clip(upper=window)
    df["games_this_season"] = df.groupby(["gsis_id", "season"], sort=False).cumcount()

    fallback = _asof_position_median(df, column)
    df["used_position_fallback"] = df["_house_raw"].isna()
    line = df["_house_raw"].fillna(fallback)

    if prev_decay > 0:
        weight = (1 - df["games_this_season"] / prev_decay).clip(lower=0.0, upper=1.0)
        # No previous season means no opinion to blend in, not a zero.
        weight = weight.where(df["prev_season_ppg"].notna(), 0.0)
        df["prev_season_weight"] = weight
        line = weight * df["prev_season_ppg"].fillna(0.0) + (1 - weight) * line
    else:
        df["prev_season_weight"] = 0.0

    df["house_line"] = line

    # Trailing volatility — a player whose recent scores swing wildly is a
    # different proposition from a metronome on the same mean. Deliberately a
    # short window even when the line is a long one: this is about how erratic
    # a player has been *lately*, not over half a season.
    df["trail_ppr_std"] = (
        df.groupby("gsis_id", sort=False)[column]
        .shift(1)
        .groupby(df["gsis_id"], sort=False)
        .rolling(window=STD_WINDOW, min_periods=2)
        .std()
        .reset_index(level=0, drop=True)
    )

    df = df.drop(columns=["_house_raw"])
    df["y"] = df[column] - df["house_line"]
    return df


def assert_no_dead_features(df: pd.DataFrame, columns: list[str]) -> None:
    """Fail if a feature is entirely null for a position that is being modelled.

    An all-null column does not raise anywhere — the imputer fills it, the model
    trains, and the metrics look plausible. That is exactly how the defence
    features sat dead for every RB and QB after the position gate opened: the
    per-position split was hard-coded to WR and TE, so the join matched nothing
    and left NaN, silently.

    A feature that is null for *some* rows is normal and expected. A feature
    null for 100% of a position means the join or the source is wrong.
    """
    dead = []
    for pos, grp in df.groupby("position", sort=False):
        for col in columns:
            if col in grp.columns and grp[col].isna().all():
                dead.append(f"{col} is 100% null for {pos} ({len(grp):,} rows)")
    if dead:
        raise ValueError(
            "dead feature columns detected — a join is matching nothing:\n  "
            + "\n  ".join(dead)
        )


def add_residual_momentum(df: pd.DataFrame, windows=RESIDUAL_WINDOWS) -> pd.DataFrame:
    """How the player has been doing *relative to his own line* lately.

    Counter-intuitively this is a fade, not a follow. Residuals are negatively
    autocorrelated (corr with the last three is -0.28), and the week after two
    consecutive booms averages -3.9 against the line. That is mechanical rather
    than mysterious: the house line IS a trailing mean, so a boom enters it and
    raises the bar the player is next measured against. The line over-reacts,
    and this feature is how the model learns to discount it.

    It is emphatically not a "hot hand" feature. Rewarding recent booms would
    push predictions the wrong way — see docs/ and the tests for the measured
    reversion.

    Strictly backward-looking: every value is shifted a week before averaging.
    """
    df = df.sort_values(["gsis_id", "season", "week"]).copy()
    prior = df.groupby("gsis_id", sort=False)["y"].shift(1)

    df["resid_last"] = prior
    for w in windows:
        df[f"trail_resid{w}"] = (
            prior.groupby(df["gsis_id"], sort=False)
            .rolling(window=w, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
        )
    return df


def assemble_player_week(
    seasons: list[int],
    report: str = "receiving_summary",
    positions: tuple[str, ...] = POSITIONS,
    window: int = 3,
    house_window: int | None = None,
    prev_decay: int = PREV_SEASON_DECAY,
    refresh: bool = False,
    with_scheme: bool = False,
    with_rushing: bool = True,
    with_passing: bool = True,
    project_week: tuple[int, int] | None = None,
    roster_overrides: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Build the model-ready frame: one row per WR/TE player-week.

    ``with_scheme`` attaches the coverage-matchup columns. Off by default: they
    measured as noise (see features/scheme.py) and cost a ~160MB play-by-play
    download, so they are opt-in for further experimentation only.

    nflverse supplies the target and the outcome; PFF supplies the usage
    detail. The two are joined on gsis_id, which ``clean/ids.py`` resolves from
    PFF's own numeric player_id.

    ``window`` sizes the trailing *feature* means; ``house_window`` sizes the
    house line, and defaults to ``HOUSE_WINDOW``. They are separate because
    they answer different questions — "what has his usage looked like lately"
    wants a short window, "what is he worth per game" wants a stable one — and
    because tying them together makes any measurement of one a measurement of
    both.
    """
    stats = nflverse.load_stats_player_week(seasons, refresh=refresh)
    stats = stats[stats["position"].isin(positions)].copy()

    # Placeholder rows for an unplayed week go in HERE — before any trailing
    # computation — so the same shift/rolling machinery that keeps a backtest
    # honest fills their history from the player's last real games.
    if project_week is not None:
        season, week = project_week
        # As of kickoff: nothing at or after the projected week may exist, even
        # when it has since been played. This is what lets a finished week be
        # re-projected honestly for a review — the rows are cut here rather than
        # trusted to stay out — and it is a no-op for a week not yet played.
        stats = stats[_period(stats["season"], stats["week"]) < _period(season, week)]
        stats, override_log = future.attach_future_week(
            stats,
            season,
            week,
            schedules.load_schedule_frame(seasons + [season], refresh=refresh),
            positions,
            refresh=refresh,
            overrides=roster_overrides,
        )
        for line in override_log:
            print(f"  roster override — {line}")

    # House line and target come from nflverse alone, computed BEFORE the PFF
    # join, so a player missing from PFF that week keeps a valid target and
    # stays in the backtest instead of vanishing from it.
    stats = add_trailing_features(stats, NFLVERSE_TRAILING, window=window)
    if any(p in PASS_DEPENDENT for p in positions):
        stats = add_trailing_features(stats, NFLVERSE_PASSING_TRAILING, window=window)
    stats = add_house_line(
        stats, window=HOUSE_WINDOW if house_window is None else house_window,
        prev_decay=prev_decay,
    )

    # Needs y, so it has to follow add_house_line.
    stats = add_residual_momentum(stats)

    # What this week's opponent has been conceding to WR/TE. Derived from the
    # same WR/TE frame, so it measures receiving defence specifically rather
    # than a blended number diluted by rushing.
    stats = defense.attach_defense(stats)

    # How much of the team's usual target share is ruled out this week. Taken
    # from the injury report, which is public before kickoff.
    stats = availability.attach_availability(stats, seasons, refresh=refresh)

    if with_scheme:
        stats = scheme.attach_scheme(
            stats,
            participation.load_targeted_coverage(seasons, refresh=refresh),
            participation.defense_scheme_rates(seasons, refresh=refresh),
        )

    pff = _load_pff_trailing(
        seasons, report=report, positions=positions, window=window,
        trailing=PFF_TRAILING, dedup_col="routes", project_week=project_week,
    )

    merged = _join_pff_asof(stats, pff, "receiving")

    # Rushing, when any covered position needs it. Merged separately because it
    # is a different export with its own namespace. A player with no rushing
    # history at all has nothing to join and is zero-filled on volume below —
    # genuinely zero prior carries, not "no carries this week".
    if with_rushing and any(p in RUSH_DEPENDENT for p in positions):
        rush = _load_pff_trailing(
            seasons, report="rushing_summary", positions=positions, window=window,
            trailing=PFF_RUSH_TRAILING, dedup_col="rush_total_touches",
            project_week=project_week,
        )
        merged = _join_pff_asof(merged, rush, "rushing")
        for col in RUSH_ZERO_FILL:
            merged[col] = merged[col].fillna(0.0)

    # Passing, for QBs. Same pattern: a receiver who has never dropped back has
    # no history, so his dropback count is zero while his accuracy is undefined.
    if with_passing and any(p in PASS_DEPENDENT for p in positions):
        passing = _load_pff_trailing(
            seasons, report="passing_summary", positions=positions, window=window,
            trailing=PFF_PASS_TRAILING, dedup_col="pass_dropbacks",
            project_week=project_week,
        )
        merged = _join_pff_asof(merged, passing, "passing")
        for col in PASS_ZERO_FILL:
            merged[col] = merged[col].fillna(0.0)

    context_seasons = seasons + ([project_week[0]] if project_week else [])
    context = schedules.load_game_context(context_seasons, refresh=refresh)
    before = len(merged)
    merged = merged.merge(context, on=["team", "season", "week"], how="left")
    if len(merged) != before:
        raise ValueError(
            f"game-context join changed row count {before} -> {len(merged)}; "
            f"(team, season, week) is not unique in the schedule."
        )

    # The very first period has no prior rows for anyone, so neither the
    # trailing mean nor its fallback is defined. Drop rather than invent.
    first = min(_period(s, 1) for s in seasons)
    undefined = merged["house_line"].isna()
    if undefined.any():
        merged = merged.loc[~undefined].copy()

    merged.attrs["dropped_undefined_house_line"] = int(undefined.sum())
    merged.attrs["first_period"] = first
    merged = merged.reset_index(drop=True)
    assert_no_dead_features(merged, FEATURE_COLUMNS)
    return merged


def _load_pff_trailing(
    seasons: list[int],
    report: str,
    positions: tuple[str, ...],
    window: int,
    trailing: dict[str, str],
    dedup_col: str,
    project_week: tuple[int, int] | None = None,
) -> pd.DataFrame:
    """Each player's PFF state *after* every game he appears in, by period.

    Returned keyed on ``_period`` rather than (season, week), because it is not
    meant to be joined on an exact week — see ``_join_pff_asof``. The value on
    a row is the rolling mean over that player's last ``window`` PFF games up to
    and including that one; the join then takes the latest such state strictly
    before the week being described.

    ``dedup_col`` is the workload measure for this report — routes for
    receiving, touches for rushing — used to pick the right row when a traded
    player appears twice in one week.
    """
    frames = []
    for season in seasons:
        available = {f.week for f in pff_ingest.available(report, season)}
        for week in sorted(available):
            frames.append(pff_ingest.load_pff_week(report, season, week))
    if not frames:
        raise ValueError(f"no {report} exports on disk for seasons {seasons}")

    pff = pd.concat(frames, ignore_index=True)
    pff = pff[pff["position"].isin(positions)].copy()

    # attach_gsis adds gsis_id; PFF's own player_id stays as-is and would
    # collide with nflverse's, so it is renamed before it can reach a merge.
    pff, _unmatched = ids.attach_gsis(pff, pff_id_col="player_id")
    pff = pff.rename(columns={"player_id": "pff_player_id"})
    pff = pff[pff["gsis_id"].notna()].copy()

    # A traded player can appear twice in one week; keep the row describing the
    # larger workload, which is the one that actually characterises the week.
    pff = pff.sort_values(dedup_col, ascending=False).drop_duplicates(
        subset=["gsis_id", "season", "week"], keep="first"
    )

    # As of kickoff, exactly as for the stats frame. The strict-before join
    # would ignore these rows anyway; cutting them here means nothing at or
    # after the projected week is ever in memory to be joined by mistake.
    if project_week is not None:
        season, week = project_week
        pff = pff[_period(pff["season"], pff["week"]) < _period(season, week)]

    pff = pff.sort_values(["gsis_id", "season", "week"]).copy()
    out = pd.DataFrame(
        {"gsis_id": pff["gsis_id"], "_period": _period(pff["season"], pff["week"])}
    )
    grouped = pff.groupby("gsis_id", sort=False)
    for src, dst in trailing.items():
        out[dst] = (
            grouped[src].rolling(window=window, min_periods=1).mean()
            .reset_index(level=0, drop=True)
        )
    return out.reset_index(drop=True)


def _join_pff_asof(stats: pd.DataFrame, post: pd.DataFrame, name: str) -> pd.DataFrame:
    """Attach each player's latest PFF state from strictly before the row's week.

    **This replaces an exact (gsis_id, season, week) join that leaked.** PFF
    exports only contain a player in a week he recorded the relevant action —
    rushing_summary lists a player only in weeks he had a carry. With an exact
    join, a row could only receive its *trailing* PFF numbers if the player
    also had a PFF row in the *current* week, so "these features are missing"
    silently meant "he had no carries this week": a post-kickoff fact, strongly
    tied to a low score, which the model learned to use. Live projections never
    had it — every projected player gets a row — so the model lost the tell it
    was trained on, and its floors came out too high (23% of players finished
    below the 10th percentile, against 10% expected; the same pipeline measured
    14% in backtest).

    With an as-of join, what a row sees depends only on games before its week,
    and a backtested week and a live projection go through identical code.
    """
    left = stats.assign(
        _period=_period(stats["season"], stats["week"]), _row=np.arange(len(stats))
    )
    right = post.copy()
    right["gsis_id"] = right["gsis_id"].astype(object)
    left["gsis_id"] = left["gsis_id"].astype(object)

    merged = pd.merge_asof(
        left.sort_values("_period"),
        right.sort_values("_period"),
        on="_period",
        by="gsis_id",
        direction="backward",
        allow_exact_matches=False,   # strictly before: the week itself is unknown
    )
    if len(merged) != len(stats):
        raise ValueError(f"{name} as-of join changed row count {len(stats)} -> {len(merged)}")
    merged = merged.sort_values("_row").drop(columns=["_period", "_row"])
    merged["gsis_id"] = merged["gsis_id"].astype(stats["gsis_id"].dtype)
    merged.index = stats.index
    return merged


# Trailing rushing columns where a missing row means zero, not unknown. A
# receiver with no carries genuinely had zero attempts; his yards-per-attempt
# is undefined, not zero, and filling it would invent an efficiency he never
# recorded.
RUSH_ZERO_FILL = (
    "trail_rush_att", "trail_touches", "trail_run_plays",
    "trail_rush_yards", "trail_yac_contact", "trail_avoided",
)

# Same rule for passing: counts are genuinely zero for a non-passer, rates are
# undefined. A WR's accuracy percentage is not 0% — it does not exist.
PASS_ZERO_FILL = (
    "trail_dropbacks", "trail_btt", "trail_twp", "trail_pressures",
)
