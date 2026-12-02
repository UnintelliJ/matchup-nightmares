"""PFF export loader.

PFF data arrives as CSVs a human downloaded and filed. This module assumes
those files are missing, stale, or reshaped, and says so loudly — a silent
null column is the failure mode being guarded against.

Two facts about the exports drive the design (see docs/pff.md):

1. **There is no week column.** A weeks-1-4 export and a full-season export
   have byte-identical headers. The week range comes from the file path and
   is validated against ``player_game_count``.
2. **Only server-side params reach the export.** ``season`` and ``week`` are
   query params that determine what PFF aggregates; ``position`` and
   ``minimum`` are client-side display filters that never reach the CSV.
   So exports are always unfiltered — filter here, not in the browser.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from matchup_nightmares import paths


class PFFSchemaError(Exception):
    """Raised when an export does not match its expected schema or week range."""


# --- Schemas -----------------------------------------------------------------
# Confirmed against real exports 2026-08-09. Any drift from this is a hard
# failure: PFF reshaping a report silently would otherwise produce null columns
# that look like legitimate missing data.

RECEIVING_SUMMARY = [
    "player", "player_id", "position", "team_name", "player_game_count",
    "avg_depth_of_target", "avoided_tackles", "caught_percent",
    "contested_catch_rate", "contested_receptions", "contested_targets",
    "declined_penalties", "drop_rate", "drops", "epa", "first_downs",
    "franchise_id", "fumbles", "grades_hands_drop", "grades_hands_fumble",
    "grades_offense", "grades_pass_block", "grades_pass_route", "inline_rate",
    "inline_snaps", "interceptions", "longest", "pass_block_rate", "pass_blocks",
    "pass_plays", "penalties", "positive_epa_percent", "receptions", "route_rate",
    "routes", "slot_rate", "slot_snaps", "targeted_qb_rating", "targets",
    "touchdowns", "wide_rate", "wide_snaps", "yards", "yards_after_catch",
    "yards_after_catch_per_reception", "yards_per_reception", "yprr",
]

# A 15-column basic box score that PFF sometimes serves in place of the real
# report — no routes, no yprr, no slot/wide/inline alignment, no grades, no
# aDOT, no EPA.
#
# ⚠ The week range is NOT what selects it. That was the original 2026-08-09
# reading and it was wrong; it cost a 141-file download on 2026-08-10. Session
# state is the cause. Re-pulled all 141 weeks on 2026-08-14: every one is a
# single-week export and every one has 47 columns.
#
# It is also intermittent, not merely a logged-out/logged-in switch. During that
# same run 2019 week 7 came back as this basic report on a session that was
# authenticated and working either side of it; the retry returned 47 columns.
# So a valid session is necessary but not sufficient — every file has to be
# schema-checked on arrival, which is what scripts/file_pff_downloads.py enforces.
#
# Everything in this schema is already available free from nflverse, so files
# matching it carry no independent value. Kept as a distinct report so such
# exports are recognised and quarantined rather than silently mistaken for the
# real thing. See docs/pff.md.
RECEIVING_WEEKLY_BASIC = [
    "player", "player_id", "position", "team_name", "player_game_count",
    "caught_percent", "first_downs", "franchise_id", "fumbles", "longest",
    "receptions", "targets", "touchdowns", "yards", "yards_per_reception",
]

# Confirmed against a real export 2026-08-20 (2024 week 7, 130 rows).
#
# Note the position list is wider than receiving: QB, LB, S and WR all appear,
# because anyone who carries the ball is charted. QB rows are how quarterback
# rushing gets covered later — `scrambles` and `designed_yards` separate a
# broken play from a called run, which nflverse does not distinguish.
#
# ⚠️ 17 column names are shared with RECEIVING_SUMMARY but mean different
# things. `yards` is RUSHING yards here and RECEIVING yards there; the same
# applies to touchdowns, longest, first_downs and yprr. See RUSH_PREFIX.
RUSHING_SUMMARY = [
    "player", "player_id", "position", "team_name", "player_game_count",
    "attempts", "avoided_tackles", "breakaway_attempts", "breakaway_percent",
    "breakaway_yards", "declined_penalties", "designed_yards", "drops",
    "elu_recv_mtf", "elu_rush_mtf", "elu_yco", "elusive_rating", "explosive",
    "first_downs", "franchise_id", "fumbles", "gap_attempts",
    "grades_hands_fumble", "grades_offense", "grades_offense_penalty",
    "grades_pass", "grades_pass_block", "grades_pass_route", "grades_run",
    "grades_run_block", "longest", "penalties", "rec_yards", "receptions",
    "routes", "run_plays", "scramble_yards", "scrambles", "targets",
    "total_touches", "touchdowns", "yards", "yards_after_contact",
    "yco_attempt", "ypa", "yprr", "zone_attempts",
]

# Confirmed against a real export 2026-08-20 (2024 week 7, 41 rows). Only ~32
# QBs start in a week, so this is a far smaller report than the other two.
#
# The charted columns are the point: pressure faced, time to throw, big-time
# throws and turnover-worthy plays separate a QB's own play from his result.
# nflverse has attempts, yards and interceptions; it has no idea whether an
# interception was a bad decision or a receiver's drop off the hands.
PASSING_SUMMARY = [
    "player", "player_id", "position", "team_name", "player_game_count",
    "accuracy_percent", "aimed_passes", "attempts", "avg_depth_of_target",
    "avg_time_to_throw", "bats", "big_time_throws", "btt_rate",
    "completion_percent", "completions", "declined_penalties",
    "def_gen_pressures", "drop_rate", "dropbacks", "drops", "epa",
    "first_downs", "franchise_id", "grades_hands_fumble", "grades_offense",
    "grades_pass", "grades_run", "hit_as_threw", "interceptions",
    "passing_snaps", "penalties", "positive_epa_percent",
    "pressure_to_sack_rate", "qb_rating", "sack_percent", "sacks", "scrambles",
    "spikes", "thrown_aways", "touchdowns", "turnover_worthy_plays", "twp_rate",
    "yards", "ypa",
]

PFF_SCHEMAS: dict[str, list[str]] = {
    "receiving_summary": RECEIVING_SUMMARY,
    "receiving_weekly_basic": RECEIVING_WEEKLY_BASIC,
    "rushing_summary": RUSHING_SUMMARY,
    "passing_summary": PASSING_SUMMARY,
}

# Columns that make PFF worth the manual effort — per report, because what
# counts as "premium" differs. A report lacking these is not a substitute for
# the full export, and its absence is how an unauthenticated session gets
# caught before 141 useless files reach disk.
#
# Chosen on one rule: could nflverse produce this for free? Rushing yards and
# touchdowns, yes. Yards after contact, forced missed tackles and the gap/zone
# split, no — those are charted by hand and are the whole reason to pay.
REPORT_HEADLINES: dict[str, frozenset[str]] = {
    "receiving_summary": frozenset(
        {"routes", "yprr", "slot_rate", "wide_rate", "inline_rate", "pass_plays"}
    ),
    "rushing_summary": frozenset(
        {
            "yards_after_contact", "yco_attempt", "avoided_tackles",
            "elusive_rating", "breakaway_percent", "gap_attempts",
            "zone_attempts", "run_plays",
        }
    ),
    # The basic report is judged against the FULL receiving set, because being
    # short of it is the entire point: `mn pff-reports` must keep printing
    # "⚠ missing routes, yprr, ..." for it. Mapping it to an empty set would
    # make the worthless report advertise itself as complete — which is the
    # opposite of the warning this table exists to give.
    "receiving_weekly_basic": frozenset(
        {"routes", "yprr", "slot_rate", "wide_rate", "inline_rate", "pass_plays"}
    ),
    "passing_summary": frozenset(
        {
            "big_time_throws", "turnover_worthy_plays", "avg_time_to_throw",
            "def_gen_pressures", "pressure_to_sack_rate", "accuracy_percent",
            "dropbacks",
        }
    ),
}

# Retained for the receiving path and existing callers.
HEADLINE_COLUMNS = REPORT_HEADLINES["receiving_summary"]


def headline_columns(report: str) -> frozenset[str]:
    """Premium marker columns for a report; empty if the report is unknown."""
    return REPORT_HEADLINES.get(report, frozenset())


# Non-identity columns of rushing_summary are prefixed on load, because 17 of
# them collide with receiving_summary while meaning something else entirely.
# Merging an RB's two reports without this silently overwrites receiving yards
# with rushing yards — a wrong number that looks completely plausible.
RUSH_PREFIX = "rush_"
PASS_PREFIX = "pass_"

# Every report except the incumbent receiving one gets namespaced. Receiving is
# left bare because it came first and the feature code refers to `routes` and
# `yprr` unqualified; renaming it now would be churn for no safety gain, since
# a collision only needs ONE side prefixed to be impossible.
REPORT_PREFIX = {
    "rushing_summary": RUSH_PREFIX,
    "passing_summary": PASS_PREFIX,
}

IDENTITY_COLUMNS = frozenset(
    {"player", "player_id", "position", "team_name", "player_game_count", "franchise_id"}
)


def _namespace(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Prefix every non-identity column so reports cannot overwrite each other."""
    keep = {"season", "week"} | IDENTITY_COLUMNS
    return df.rename(columns={c: f"{prefix}{c}" for c in df.columns if c not in keep})


def identify_schema(header: list[str]) -> str | None:
    """Which known report does this header match? None if unrecognised."""
    for name, cols in PFF_SCHEMAS.items():
        if header == cols:
            return name
    return None

# Columns where blank means "undefined", NOT zero. A 0.0 PFF grade is a real
# value, and yprr is blank exactly when routes == 0.
NULLABLE_NUMERIC = {
    "yprr", "grades_offense", "grades_pass_route", "grades_hands_drop",
    "grades_hands_fumble", "grades_pass_block", "avg_depth_of_target",
    "caught_percent", "drop_rate", "contested_catch_rate", "targeted_qb_rating",
    "yards_per_reception", "yards_after_catch_per_reception", "positive_epa_percent",
}

# The rushing equivalents: rate stats that are undefined rather than zero when
# the denominator is empty. `ypa` and `yco_attempt` are blank at zero attempts,
# and a blank grade is "not enough snaps to grade", not a grade of 0.0.
RUSHING_NULLABLE = {
    "ypa", "yco_attempt", "yprr", "breakaway_percent", "elusive_rating",
    "grades_offense", "grades_run", "grades_pass", "grades_pass_block",
    "grades_pass_route", "grades_run_block", "grades_hands_fumble",
    "grades_offense_penalty",
}

# Passing rate stats that are undefined at zero dropbacks, plus the grades.
PASSING_NULLABLE = {
    "accuracy_percent", "avg_depth_of_target", "avg_time_to_throw", "btt_rate",
    "completion_percent", "drop_rate", "positive_epa_percent",
    "pressure_to_sack_rate", "qb_rating", "sack_percent", "twp_rate", "ypa",
    "grades_offense", "grades_pass", "grades_run", "grades_hands_fumble",
}

_NULLABLE_BY_REPORT = {
    "receiving_summary": NULLABLE_NUMERIC,
    "rushing_summary": RUSHING_NULLABLE,
    "passing_summary": PASSING_NULLABLE,
}


def nullable_numeric(report: str) -> set[str]:
    """Columns where blank means undefined, for a given report."""
    return _NULLABLE_BY_REPORT.get(report, set())

# PFF calls running backs "HB". Everything downstream uses nflverse vocabulary.
POSITION_MAP = {"HB": "RB"}
# QB is included because rushing_summary charts quarterback carries — scrambles
# and designed runs are ~18% of QB fantasy points, and PFF separates the two
# where nflverse does not.
SKILL_POSITIONS = {"WR", "TE", "RB", "FB", "QB"}

# Weeks per season. 17-game seasons from 2021 => 18 week slots.
def weeks_in_season(season: int) -> int:
    return 18 if season >= 2021 else 17


@dataclass(frozen=True)
class PFFFile:
    report: str
    season: int
    week: int
    path: Path


# --- Loading -----------------------------------------------------------------

def _read_raw(path: Path, report: str) -> pd.DataFrame:
    if not path.exists():
        raise PFFSchemaError(f"missing export: {path}")

    df = pd.read_csv(path, dtype={"player_id": str, "franchise_id": str})

    expected = PFF_SCHEMAS[report]
    got = list(df.columns)
    if got != expected:
        missing = [c for c in expected if c not in got]
        extra = [c for c in got if c not in expected]
        raise PFFSchemaError(
            f"schema drift in {path.name}: "
            f"missing={missing or 'none'} extra={extra or 'none'} "
            f"(got {len(got)} cols, expected {len(expected)})"
        )
    return df


def _validate_week_span(df: pd.DataFrame, path: Path, expected_weeks: int) -> None:
    """A single-week export must have player_game_count <= 1 for every row.

    This is the only in-file evidence of what week range produced the export,
    and it is what catches a mislabelled or wrongly-filtered download.
    """
    observed = int(df["player_game_count"].max())
    if observed > expected_weeks:
        raise PFFSchemaError(
            f"{path.name}: player_game_count reaches {observed} but the path "
            f"implies at most {expected_weeks} week(s). The export does not match "
            f"its filename — likely a wrong week filter or a misfiled download."
        )


def _derive_receiving(df: pd.DataFrame) -> pd.DataFrame:
    # TPRR — the headline feature. routes == 0 is real (QBs on trick plays,
    # blockers), so guard rather than fill.
    df["tprr"] = df["targets"].where(df["routes"] > 0) / df["routes"].where(df["routes"] > 0)

    # Alignment residual: PFF gives slot/wide/inline as a share of pass_plays.
    # What's left is backfield alignment, which matters for RBs.
    df["backfield_rate"] = (
        100.0 - df[["slot_rate", "wide_rate", "inline_rate"]].sum(axis=1)
    ).clip(lower=0.0)
    return df


def _derive_rushing(df: pd.DataFrame) -> pd.DataFrame:
    """Rushing derivations, then namespace every non-identity column.

    The prefix is not cosmetic. 17 of these names also exist in
    RECEIVING_SUMMARY meaning something else — `yards` is rushing yards here and
    receiving yards there — so an RB carrying both reports would otherwise have
    one silently overwrite the other.
    """
    # `.where` rather than `.replace(0, pd.NA)`: replace upcasts an integer
    # column to object holding NAType, which then cannot be rolling-averaged.
    # where() yields float NaN and stays numeric.
    attempts = df["attempts"].where(df["attempts"] > 0)
    touches = df["total_touches"].where(df["total_touches"] > 0)
    scheme_total = df["gap_attempts"] + df["zone_attempts"]
    scheme_attempts = scheme_total.where(scheme_total > 0)

    # Run-scheme mix. Unlike coverage, this is charted per attempt rather than
    # per target, so the per-player sample is deep enough to be worth modelling.
    df["gap_rate"] = df["gap_attempts"] / scheme_attempts
    df["explosive_rate"] = df["explosive"] / attempts
    df["avoided_per_touch"] = df["avoided_tackles"] / touches

    return _namespace(df, RUSH_PREFIX)


def _derive_passing(df: pd.DataFrame) -> pd.DataFrame:
    """Passing derivations, then namespace.

    13 column names collide with each of the other two reports — `attempts` is
    pass attempts here and rush attempts there, `yards` is passing yards here
    and receiving yards in the receiving export.
    """
    dropbacks = df["dropbacks"].where(df["dropbacks"] > 0)

    # Pressure faced is an offensive-line and scheme trait, and it is the thing
    # nflverse cannot see: sacks are recorded, pressure is charted.
    df["pressure_rate"] = df["def_gen_pressures"] / dropbacks
    df["scramble_rate"] = df["scrambles"] / dropbacks
    df["td_per_dropback"] = df["touchdowns"] / dropbacks

    return _namespace(df, PASS_PREFIX)


DERIVATIONS = {
    "receiving_summary": _derive_receiving,
    "rushing_summary": _derive_rushing,
    "passing_summary": _derive_passing,
}


def load_pff_week(report: str, season: int, week: int) -> pd.DataFrame:
    """Load one week's export, validated and cleaned.

    Adds ``season`` / ``week`` (absent from the file itself), maps positions to
    nflverse vocabulary, filters to skill positions, and applies the
    report-specific derivations.
    """
    path = paths.pff_file(report, season, week)
    df = _read_raw(path, report)
    _validate_week_span(df, path, expected_weeks=1)

    df = df.copy()
    df["season"] = season
    df["week"] = week

    df["position"] = df["position"].replace(POSITION_MAP)
    df = df[df["position"].isin(SKILL_POSITIONS)].copy()

    # Blank-vs-zero: pandas already reads empty fields as NaN. Assert we did not
    # coerce a real 0.0 grade into a null by mistake. Done before renaming,
    # because these names are the raw ones.
    for col in nullable_numeric(report) & set(df.columns):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    derive = DERIVATIONS.get(report)
    return derive(df) if derive else df


def load_pff(report: str, season: int, weeks: list[int] | None = None) -> pd.DataFrame:
    """Load and concatenate a season's weekly exports."""
    if weeks is None:
        weeks = [f.week for f in available(report, season)]
    frames = [load_pff_week(report, season, w) for w in sorted(weeks)]
    if not frames:
        raise PFFSchemaError(f"no {report} exports found for {season}")
    return pd.concat(frames, ignore_index=True)


# --- Coverage ----------------------------------------------------------------

def available(report: str, season: int) -> list[PFFFile]:
    """Which weeks are actually on disk for this season."""
    d = paths.pff_dir(report, season)
    if not d.exists():
        return []
    out = []
    for p in sorted(d.glob("week=*.csv")):
        try:
            week = int(p.stem.split("=")[1])
        except (IndexError, ValueError):
            continue
        out.append(PFFFile(report, season, week, p))
    return out


def coverage(report: str, seasons: list[int]) -> pd.DataFrame:
    """Per-season coverage table: what's present, what's missing.

    Drives ``mn pff-status``. The PFF drop is a manual step, so a forgotten
    download must surface as a visible gap rather than silently missing data.
    """
    rows = []
    for season in seasons:
        expected = set(range(1, weeks_in_season(season) + 1))
        have = {f.week for f in available(report, season)}
        rows.append(
            {
                "season": season,
                "expected": len(expected),
                "present": len(have & expected),
                "missing": sorted(expected - have),
                "unexpected": sorted(have - expected),
                "complete": have >= expected,
            }
        )
    return pd.DataFrame(rows)
