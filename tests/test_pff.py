"""Tests for PFF ingest.

No PFF data is committed — the licence is personal-use only. Fixtures are
synthetic frames matching the real schemas.
"""

from __future__ import annotations

import csv

import pytest

from matchup_nightmares.ingest import pff


def _write(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def _synthetic_row(**over):
    """One plausible receiving_summary row, overridable per test."""
    base = dict.fromkeys(pff.RECEIVING_SUMMARY, 0)
    base.update(
        player="Test Player", player_id="99999", position="WR", team_name="SEA",
        player_game_count=1, routes=30, targets=6, receptions=4, yards=55,
        pass_plays=34, slot_snaps=10, wide_snaps=22, inline_snaps=1,
        slot_rate=29.4, wide_rate=64.7, inline_rate=2.9, yprr=1.83,
    )
    base.update(over)
    return [base[c] for c in pff.RECEIVING_SUMMARY]


def test_identify_schema_distinguishes_the_two_reports():
    assert pff.identify_schema(pff.RECEIVING_SUMMARY) == "receiving_summary"
    assert pff.identify_schema(pff.RECEIVING_WEEKLY_BASIC) == "receiving_weekly_basic"
    assert pff.identify_schema(["player", "targets"]) is None


def test_weekly_basic_lacks_headline_columns():
    """The 15-column single-week export is not a substitute for the real report.

    Regression guard for the 2026-08-09 discovery: 141 files were downloaded
    before anyone noticed the single-week view drops routes and alignment.
    """
    basic = set(pff.RECEIVING_WEEKLY_BASIC)
    assert not (pff.HEADLINE_COLUMNS & basic)
    assert pff.HEADLINE_COLUMNS <= set(pff.RECEIVING_SUMMARY)


def test_weeks_in_season_accounts_for_the_17_game_era():
    assert pff.weeks_in_season(2020) == 17
    assert pff.weeks_in_season(2021) == 18


def test_load_week_rejects_a_multi_week_export(tmp_path, monkeypatch):
    """A cumulative export filed as a single week must fail, not pass silently.

    The CSVs carry no week column, so player_game_count is the only in-file
    evidence of what range produced them.
    """
    monkeypatch.setattr(pff.paths, "PFF", tmp_path)
    dest = pff.paths.pff_file("receiving_summary", 2025, 7)
    _write(dest, pff.RECEIVING_SUMMARY, [_synthetic_row(player_game_count=4)])

    with pytest.raises(pff.PFFSchemaError, match="player_game_count reaches 4"):
        pff.load_pff_week("receiving_summary", 2025, 7)


def test_load_week_rejects_schema_drift(tmp_path, monkeypatch):
    monkeypatch.setattr(pff.paths, "PFF", tmp_path)
    dest = pff.paths.pff_file("receiving_summary", 2025, 7)
    _write(dest, pff.RECEIVING_SUMMARY[:-1], [_synthetic_row()[:-1]])

    with pytest.raises(pff.PFFSchemaError, match="schema drift"):
        pff.load_pff_week("receiving_summary", 2025, 7)


def test_load_week_derives_tprr_and_maps_positions(tmp_path, monkeypatch):
    monkeypatch.setattr(pff.paths, "PFF", tmp_path)
    dest = pff.paths.pff_file("receiving_summary", 2025, 7)
    _write(
        dest,
        pff.RECEIVING_SUMMARY,
        [
            _synthetic_row(routes=30, targets=6),
            _synthetic_row(player="Back", position="HB", routes=20, targets=4,
                           slot_rate=10.0, wide_rate=5.0, inline_rate=0.0),
            _synthetic_row(player="Lineman", position="T", routes=1, targets=1),
        ],
    )
    df = pff.load_pff_week("receiving_summary", 2025, 7)

    assert set(df["position"]) == {"WR", "RB"}          # HB mapped, T dropped
    assert df.loc[df["player"] == "Test Player", "tprr"].iloc[0] == pytest.approx(0.2)
    assert df.loc[df["player"] == "Back", "backfield_rate"].iloc[0] == pytest.approx(85.0)
    assert (df["season"] == 2025).all() and (df["week"] == 7).all()


def test_zero_routes_yields_null_tprr_not_zero(tmp_path, monkeypatch):
    """routes == 0 is real (QBs on trick plays). Undefined != 0.0."""
    monkeypatch.setattr(pff.paths, "PFF", tmp_path)
    dest = pff.paths.pff_file("receiving_summary", 2025, 7)
    _write(dest, pff.RECEIVING_SUMMARY, [_synthetic_row(routes=0, targets=1)])

    df = pff.load_pff_week("receiving_summary", 2025, 7)
    assert df["tprr"].isna().all()


def test_coverage_reports_missing_weeks(tmp_path, monkeypatch):
    monkeypatch.setattr(pff.paths, "PFF", tmp_path)
    for week in (1, 2, 5):
        _write(pff.paths.pff_file("receiving_summary", 2025, week),
               pff.RECEIVING_SUMMARY, [_synthetic_row()])

    cov = pff.coverage("receiving_summary", [2025])
    assert cov.loc[0, "present"] == 3
    assert cov.loc[0, "expected"] == 18
    assert not cov.loc[0, "complete"]
    assert 3 in cov.loc[0, "missing"]
