"""Rushing export: schema, namespacing, and the collision it prevents."""

from __future__ import annotations

import pandas as pd
import pytest

from matchup_nightmares.ingest import pff


def test_rushing_schema_is_registered():
    assert "rushing_summary" in pff.PFF_SCHEMAS
    assert len(pff.RUSHING_SUMMARY) == 47


def test_rushing_headlines_are_charted_columns_nflverse_cannot_produce():
    head = pff.headline_columns("rushing_summary")
    assert {"yards_after_contact", "yco_attempt", "avoided_tackles"} <= head
    # Plain volume is free from nflverse and must not be a premium marker.
    assert "attempts" not in head
    assert "yards" not in head


def test_every_report_headline_is_actually_in_its_schema():
    """A headline column absent from its own schema would flag every file."""
    for report, head in pff.REPORT_HEADLINES.items():
        if report == "receiving_weekly_basic":
            continue  # defined by NOT having them
        assert head <= set(pff.PFF_SCHEMAS[report]), report


def test_basic_report_is_still_flagged_as_lacking_headlines():
    """Regression: mapping basic to an empty set made it advertise as complete."""
    missing = pff.headline_columns("receiving_weekly_basic") - set(
        pff.PFF_SCHEMAS["receiving_weekly_basic"]
    )
    assert missing, "the basic report must report missing headline columns"


def test_headline_columns_of_unknown_report_is_empty():
    assert pff.headline_columns("does_not_exist") == frozenset()


# --- the collision -----------------------------------------------------------

def test_the_two_reports_really_do_collide():
    """Documents why the prefix exists; if this stops being true, simplify."""
    shared = set(pff.RUSHING_SUMMARY) & set(pff.RECEIVING_SUMMARY)
    ambiguous = shared - pff.IDENTITY_COLUMNS
    assert "yards" in ambiguous
    assert "touchdowns" in ambiguous
    assert len(ambiguous) > 10


def test_rushing_derivation_prefixes_every_non_identity_column():
    raw = pd.DataFrame(
        [{c: 1 for c in pff.RUSHING_SUMMARY} | {"season": 2024, "week": 1}]
    )
    out = pff._derive_rushing(raw.copy())

    for col in out.columns:
        if col in pff.IDENTITY_COLUMNS or col in ("season", "week"):
            assert not col.startswith(pff.RUSH_PREFIX)
        else:
            assert col.startswith(pff.RUSH_PREFIX), col


def test_prefixed_rushing_cannot_overwrite_receiving_on_merge():
    """The actual failure mode: rushing yards silently replacing receiving yards."""
    rec = pd.DataFrame({"gsis_id": ["x"], "season": [2024], "week": [1], "yards": [80]})
    rush_raw = pd.DataFrame(
        [{c: 0 for c in pff.RUSHING_SUMMARY} | {"season": 2024, "week": 1}]
    )
    rush_raw["yards"] = 120
    rush = pff._derive_rushing(rush_raw.copy())
    rush["gsis_id"] = "x"

    merged = rec.merge(
        rush[["gsis_id", "season", "week", "rush_yards"]],
        on=["gsis_id", "season", "week"],
        how="left",
    )
    assert merged["yards"].iloc[0] == 80        # receiving intact
    assert merged["rush_yards"].iloc[0] == 120  # rushing alongside it


# --- derived rate columns ----------------------------------------------------

def _rush_row(**over):
    base = {c: 0 for c in pff.RUSHING_SUMMARY}
    base.update({"season": 2024, "week": 1})
    base.update(over)
    return pd.DataFrame([base])


def test_gap_rate_is_the_share_of_charted_scheme_attempts():
    out = pff._derive_rushing(_rush_row(gap_attempts=6, zone_attempts=14))
    assert out["rush_gap_rate"].iloc[0] == pytest.approx(0.3)


def test_rate_columns_are_null_not_zero_when_undefined():
    """Zero attempts means undefined efficiency, not zero efficiency."""
    out = pff._derive_rushing(_rush_row(attempts=0, total_touches=0,
                                        gap_attempts=0, zone_attempts=0))
    assert pd.isna(out["rush_gap_rate"].iloc[0])
    assert pd.isna(out["rush_explosive_rate"].iloc[0])
    assert pd.isna(out["rush_avoided_per_touch"].iloc[0])


def test_derived_rates_stay_numeric():
    """Regression: pd.NA upcast these to object and broke rolling means."""
    out = pff._derive_rushing(_rush_row(attempts=10, total_touches=12, explosive=2,
                                        avoided_tackles=3, gap_attempts=4, zone_attempts=6))
    for col in ("rush_gap_rate", "rush_explosive_rate", "rush_avoided_per_touch"):
        assert out[col].dtype.kind == "f", f"{col} is {out[col].dtype}, must be float"


def test_avoided_per_touch_uses_touches_not_attempts():
    out = pff._derive_rushing(_rush_row(attempts=5, total_touches=10, avoided_tackles=4))
    assert out["rush_avoided_per_touch"].iloc[0] == pytest.approx(0.4)


def test_rushing_nullable_set_is_distinct_from_receiving():
    assert pff.nullable_numeric("rushing_summary") != pff.nullable_numeric("receiving_summary")
    assert "yco_attempt" in pff.nullable_numeric("rushing_summary")
    assert "ypa" in pff.nullable_numeric("rushing_summary")
