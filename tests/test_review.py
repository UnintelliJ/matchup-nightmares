"""Retrospective views: bench accounting, per-player bias, and noise guards."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from rich.console import Console

from matchup_nightmares.backtest.lineup import SlotSpec
from matchup_nightmares.report.review import (
    bench_summary,
    scheme_diagnostic,
    season_review,
    weekly_review,
)


def _rows(specs):
    """specs: (name, proj, actual, floor, ceil, week, zone)"""
    return pd.DataFrame(
        [
            {
                "gsis_id": n,
                "player_display_name": n,
                "position": "WR",
                "team": "TST",
                "opponent_team": "OPP",
                "week": wk,
                "proj_points": p,
                "fantasy_points_ppr": a,
                "floor_p10": f,
                "ceiling_p90": c,
                "spread_p10_p90": c - f,
                "p_ceiling": 0.2,
                "p_dud": 0.2,
                "p_boom": 0.2,
                "p_bust": 0.2,
                "opp_zone_rate": z,
            }
            for n, p, a, f, c, wk, z in specs
        ]
    )


def _text(renderable) -> str:
    console = Console(width=200, record=True)
    console.print(renderable)
    return console.export_text()


# --- bench accounting -------------------------------------------------------

ONE_WR = SlotSpec(counts={"WR": 1}, flex=0)
TWO_WR = SlotSpec(counts={"WR": 2}, flex=0)


def test_bench_summary_reports_zero_when_lineup_was_optimal():
    rows = _rows([("A", 10, 20, 5, 25, 1, 0.6), ("B", 8, 3, 2, 15, 1, 0.6)])
    assert "Optimal" in bench_summary(rows, {"A"}, ONE_WR)


def test_bench_summary_names_who_should_have_played():
    rows = _rows([("Started", 15, 2, 5, 25, 1, 0.6), ("Benched", 8, 22, 2, 15, 1, 0.6)])
    out = bench_summary(rows, {"Started"}, ONE_WR)
    assert "20.0 points" in out
    assert "Benched" in out


def test_bench_summary_only_counts_the_slots_available():
    """Two slots means the best legal two, not everyone who outscored a starter."""
    rows = _rows([
        ("S1", 15, 10, 5, 25, 1, 0.6),
        ("B1", 8, 12, 2, 15, 1, 0.6),
        ("B2", 8, 11, 2, 15, 1, 0.6),
    ])
    out = bench_summary(rows, {"S1"}, TWO_WR)
    # best two = 12 + 11 = 23; started = 10. Lost 13.
    assert "13.0" in out


def test_bench_summary_respects_position_limits():
    """The bug QBs exposed: it recommended two QBs in a one-QB league.

    Picking the top N scorers ignores slot legality. The alternative lineup has
    to be one you could actually field.
    """
    rows = pd.DataFrame(
        [
            {**r, "position": pos}
            for r, pos in zip(
                _rows([
                    ("QB1", 20, 30, 10, 35, 1, 0.6),
                    ("QB2", 18, 28, 9, 33, 1, 0.6),
                    ("WR1", 10, 5, 3, 20, 1, 0.6),
                ]).to_dict("records"),
                ["QB", "QB", "WR"],
                strict=True,
            )
        ]
    )
    spec = SlotSpec(counts={"QB": 1, "WR": 1}, flex=0)
    out = bench_summary(rows, {"QB1", "WR1"}, spec)
    # QB2 outscores WR1 but cannot be started — only one QB slot exists.
    assert "QB2" not in out


# --- weekly view ------------------------------------------------------------

def test_weekly_review_marks_started_players():
    rows = _rows([("Yes", 10, 12, 5, 20, 1, 0.6), ("No", 9, 8, 4, 18, 1, 0.6)])
    out = _text(weekly_review(rows, {"Yes"}))
    assert "Yes" in out and "No" in out


def test_weekly_review_orders_by_actual_not_projection():
    rows = _rows([("LowActual", 20, 1, 5, 30, 1, 0.6), ("HighActual", 5, 25, 1, 12, 1, 0.6)])
    out = _text(weekly_review(rows, set()))
    assert out.index("HighActual") < out.index("LowActual")


def test_weekly_review_shows_scheme_column_only_when_asked():
    rows = _rows([("A", 10, 12, 5, 20, 1, 0.63)])
    assert "Zone%" not in _text(weekly_review(rows, set(), show_scheme=False))
    assert "Zone%" in _text(weekly_review(rows, set(), show_scheme=True))


# --- season view ------------------------------------------------------------

def test_season_review_separates_systematic_from_player_specific_bias():
    """Every player biased +2 is systematic; nobody should read as an outlier."""
    specs = []
    for name in ("A", "B", "C"):
        for wk in range(1, 6):
            specs.append((name, 10.0, 12.0, 4.0, 20.0, wk, 0.6))
    out = _text(season_review(_rows(specs)))
    # Raw bias +2.0 for all, so 'vs typ' must be +0.0 for all.
    assert "+2.0" in out
    assert out.count("+0.0") >= 3


def test_season_review_flags_a_genuinely_outlying_player():
    specs = []
    for wk in range(1, 6):
        specs.append(("Normal", 10.0, 11.0, 4.0, 20.0, wk, 0.6))
        specs.append(("Under", 10.0, 20.0, 4.0, 20.0, wk, 0.6))
    out = _text(season_review(_rows(specs)))
    assert "Under" in out and "Normal" in out


def test_season_review_respects_min_weeks():
    specs = [("Regular", 10, 11, 4, 20, wk, 0.6) for wk in range(1, 6)]
    specs += [("OneOff", 10, 30, 4, 20, 1, 0.6)]
    out = _text(season_review(_rows(specs), min_weeks=3))
    assert "Regular" in out
    assert "OneOff" not in out


# --- the noise guard --------------------------------------------------------

def test_scheme_diagnostic_calls_a_small_sample_correlation_noise():
    """A large correlation on few weeks must be labelled noise, not a finding."""
    rng = np.random.default_rng(0)
    specs = [("Player", 10.0, 10.0 + 20 * z, 4.0, 20.0, wk, z)
             for wk, z in enumerate(rng.uniform(0.4, 0.9, 6), start=1)]
    out = scheme_diagnostic(_rows(specs))
    assert "noise" in out


def test_scheme_diagnostic_reports_sample_size_with_each_correlation():
    # Actuals must vary, or the error has zero variance and the correlation is
    # undefined — in which case the player is correctly skipped entirely.
    specs = [
        ("Player", 10.0, 10.0 + wk, 4.0, 20.0, wk, 0.5 + 0.02 * wk) for wk in range(1, 9)
    ]
    out = scheme_diagnostic(_rows(specs))
    assert "n= 8" in out or "n=8" in out


def test_scheme_diagnostic_handles_missing_coverage_data():
    rows = _rows([("A", 10, 12, 5, 20, 1, 0.6)])
    rows["opp_zone_rate"] = np.nan
    assert "--with-scheme" in scheme_diagnostic(rows)


def test_scheme_diagnostic_refuses_tiny_samples():
    rows = _rows([("A", 10, 12, 5, 20, 1, 0.6), ("B", 9, 8, 4, 18, 1, 0.7)])
    assert "Too few" in scheme_diagnostic(rows)


@pytest.mark.parametrize("n_weeks,expect_wider", [(5, True), (16, False)])
def test_noise_threshold_tightens_with_more_weeks(n_weeks, expect_wider):
    """More weeks must lower the bar a correlation has to clear."""
    specs = [
        ("P", 10.0, 10.0 + wk, 4.0, 20.0, wk, 0.5 + 0.01 * wk)
        for wk in range(1, n_weeks + 1)
    ]
    out = scheme_diagnostic(_rows(specs))
    se_shown = float(out.split("2se=")[1].split(")")[0])
    assert (se_shown > 0.7) == expect_wider
