"""Passing export, the third namespace, and the dead-feature guard."""

from __future__ import annotations

import pandas as pd
import pytest

from matchup_nightmares.features.base import assert_no_dead_features
from matchup_nightmares.ingest import pff


def test_passing_schema_is_registered():
    assert "passing_summary" in pff.PFF_SCHEMAS
    assert len(pff.PASSING_SUMMARY) == 44


def test_passing_headlines_are_charted_not_box_score():
    head = pff.headline_columns("passing_summary")
    # nflverse cannot tell a bad decision from a receiver's drop; PFF can.
    assert {"big_time_throws", "turnover_worthy_plays", "def_gen_pressures"} <= head
    # These are free from nflverse and must not mark a report as premium.
    assert "attempts" not in head
    assert "completions" not in head
    assert "yards" not in head


def test_passing_collides_with_both_other_reports():
    """Why the third prefix exists."""
    for other in (pff.RECEIVING_SUMMARY, pff.RUSHING_SUMMARY):
        amb = set(pff.PASSING_SUMMARY) & set(other) - pff.IDENTITY_COLUMNS
        assert len(amb) > 5
    # The specific landmine: `attempts` means different things in each.
    assert "attempts" in set(pff.PASSING_SUMMARY) & set(pff.RUSHING_SUMMARY)


def test_every_namespaced_report_has_a_prefix():
    for report in pff.REPORT_PREFIX:
        assert report in pff.PFF_SCHEMAS
    # Receiving is deliberately bare — a collision needs only one side prefixed.
    assert "receiving_summary" not in pff.REPORT_PREFIX


def _pass_row(**over):
    base = {c: 0 for c in pff.PASSING_SUMMARY}
    base.update({"season": 2024, "week": 1})
    base.update(over)
    return pd.DataFrame([base])


def test_passing_derivation_prefixes_non_identity_columns():
    out = pff._derive_passing(_pass_row(dropbacks=30))
    for col in out.columns:
        if col in pff.IDENTITY_COLUMNS or col in ("season", "week"):
            assert not col.startswith(pff.PASS_PREFIX)
        else:
            assert col.startswith(pff.PASS_PREFIX), col


def test_pressure_rate_is_pressures_over_dropbacks():
    out = pff._derive_passing(_pass_row(dropbacks=40, def_gen_pressures=10))
    assert out["pass_pressure_rate"].iloc[0] == pytest.approx(0.25)


def test_passing_rates_are_null_at_zero_dropbacks():
    out = pff._derive_passing(_pass_row(dropbacks=0, def_gen_pressures=0))
    assert pd.isna(out["pass_pressure_rate"].iloc[0])
    assert pd.isna(out["pass_scramble_rate"].iloc[0])


def test_passing_rates_stay_numeric():
    out = pff._derive_passing(_pass_row(dropbacks=30, def_gen_pressures=9, scrambles=3, touchdowns=2))
    for col in ("pass_pressure_rate", "pass_scramble_rate", "pass_td_per_dropback"):
        assert out[col].dtype.kind == "f"


def test_three_reports_can_coexist_without_overwriting():
    """A mobile QB carries all three exports; none may clobber another."""
    rec = pd.DataFrame({"gsis_id": ["qb"], "season": [2024], "week": [1], "yards": [15]})

    rush = pff._derive_rushing(
        pd.DataFrame([{c: 0 for c in pff.RUSHING_SUMMARY} | {"season": 2024, "week": 1}])
    )
    rush["yards" if "yards" in rush else "rush_yards"] = 60
    rush["gsis_id"] = "qb"

    pas = pff._derive_passing(
        pd.DataFrame([{c: 0 for c in pff.PASSING_SUMMARY} | {"season": 2024, "week": 1}])
    )
    pas["pass_yards"] = 300
    pas["gsis_id"] = "qb"

    m = (
        rec.merge(rush[["gsis_id", "season", "week", "rush_yards"]], on=["gsis_id", "season", "week"])
           .merge(pas[["gsis_id", "season", "week", "pass_yards"]], on=["gsis_id", "season", "week"])
    )
    assert m["yards"].iloc[0] == 15        # receiving
    assert m["rush_yards"].iloc[0] == 60   # rushing
    assert m["pass_yards"].iloc[0] == 300  # passing


# --- the dead-feature guard --------------------------------------------------

def test_guard_catches_a_column_dead_for_one_position():
    """The actual bug: def_* was 100% null for RB after the gate opened."""
    df = pd.DataFrame(
        {
            "position": ["WR"] * 3 + ["RB"] * 3,
            "feat": [1.0, 2.0, 3.0, None, None, None],
        }
    )
    with pytest.raises(ValueError, match="dead feature"):
        assert_no_dead_features(df, ["feat"])


def test_guard_names_the_offending_column_and_position():
    df = pd.DataFrame({"position": ["QB", "QB"], "bad": [None, None]})
    with pytest.raises(ValueError) as exc:
        assert_no_dead_features(df, ["bad"])
    assert "bad" in str(exc.value) and "QB" in str(exc.value)


def test_guard_allows_a_sparse_but_present_column():
    """Off-position sparsity is legitimate: 80 WRs really did throw a pass."""
    df = pd.DataFrame(
        {
            "position": ["WR"] * 100,
            "trail_accuracy": [None] * 99 + [72.5],
        }
    )
    assert_no_dead_features(df, ["trail_accuracy"])  # must not raise


def test_guard_ignores_columns_not_in_the_frame():
    df = pd.DataFrame({"position": ["WR"], "present": [1.0]})
    assert_no_dead_features(df, ["present", "not_a_column"])
