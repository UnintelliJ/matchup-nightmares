"""Terminal rendering: the classification and the shared bar axis."""

from __future__ import annotations

import pandas as pd
import pytest
from rich.console import Console

from matchup_nightmares.report.terminal import (
    _bar,
    classify,
    lineup_panel,
    projection_table,
)


def _row(proj, floor, ceil, p_ceiling=0.1, p_dud=0.1, **kw):
    d = {
        "proj_points": proj,
        "floor_p10": floor,
        "ceiling_p90": ceil,
        "spread_p10_p90": ceil - floor,
        "p_ceiling": p_ceiling,
        "p_dud": p_dud,
        "p_boom": 0.1,
        "p_bust": 0.1,
        "player_display_name": "Test Player",
        "position": "WR",
        "team": "TST",
    }
    d.update(kw)
    return pd.Series(d)


def test_narrow_distribution_is_safe():
    label, _ = classify(_row(proj=12.0, floor=9.0, ceil=15.0))  # ratio 0.5
    assert label == "SAFE"


def test_wide_distribution_is_volatile():
    label, _ = classify(_row(proj=8.0, floor=1.0, ceil=22.0))  # ratio 2.6
    assert label == "VOLATILE"


def test_real_shot_at_both_ends_is_a_coin_flip():
    label, _ = classify(_row(proj=11.0, floor=2.0, ceil=24.0, p_ceiling=0.30, p_dud=0.30))
    assert label == "COIN FLIP"


def test_coin_flip_beats_volatile_when_both_apply():
    """A high-variance player with real mass at both ends is a coin flip."""
    label, _ = classify(_row(proj=5.0, floor=0.0, ceil=25.0, p_ceiling=0.4, p_dud=0.4))
    assert label == "COIN FLIP"


def test_classification_uses_absolute_not_residual_probabilities():
    """The bug this guards: p_bust is vs the house line and misreads on screen.

    A player projected 10.9 can carry p_bust=0.58 purely because his trailing
    average is 16. That must not make him a coin flip when his absolute odds
    of a dud are low.
    """
    label, _ = classify(
        _row(proj=10.9, floor=3.7, ceil=24.2, p_ceiling=0.22, p_dud=0.18)
    )
    assert label != "COIN FLIP"


def test_bar_marks_the_median_and_spans_floor_to_ceiling():
    bar = _bar(lo=5.0, med=10.0, hi=15.0, axis_lo=0.0, axis_hi=20.0, width=21)
    text = bar.plain
    assert len(text) == 21
    assert "●" in text
    # Median at 10 of 0-20 across 21 cells -> centre.
    assert text.index("●") == 10


def test_bars_share_one_axis_so_widths_are_comparable():
    narrow = _bar(9.0, 10.0, 11.0, 0.0, 30.0, width=30).plain
    wide = _bar(2.0, 10.0, 25.0, 0.0, 30.0, width=30).plain
    assert wide.count("█") > narrow.count("█")


def test_projection_table_renders_and_sorts_by_projection():
    df = pd.DataFrame([
        _row(8.0, 2.0, 15.0, player_display_name="Low"),
        _row(18.0, 9.0, 26.0, player_display_name="High"),
    ])
    table = projection_table(df, title="t")
    console = Console(width=200, record=True)
    console.print(table)
    rendered = console.export_text()
    assert rendered.index("High") < rendered.index("Low")


def test_lineup_panel_renders_starters_and_bench():
    starters = pd.DataFrame([_row(15.0, 8.0, 22.0, player_display_name="Starter", slot="WR")])
    bench = pd.DataFrame([_row(6.0, 1.0, 12.0, player_display_name="Benchy")])
    console = Console(width=200, record=True)
    console.print(lineup_panel(starters, bench))
    out = console.export_text()
    assert "Starter" in out and "Benchy" in out


def test_lineup_panel_handles_empty_bench():
    starters = pd.DataFrame([_row(15.0, 8.0, 22.0, slot="WR")])
    console = Console(width=200, record=True)
    console.print(lineup_panel(starters, pd.DataFrame()))
    assert "Test Player" in console.export_text()


def test_zero_projection_does_not_blow_up_the_ratio():
    label, _ = classify(_row(proj=0.0, floor=0.0, ceil=0.0))
    assert isinstance(label, str)


@pytest.mark.parametrize("width", [10, 22, 60])
def test_bar_length_always_matches_requested_width(width):
    assert len(_bar(1.0, 5.0, 9.0, 0.0, 10.0, width=width).plain) == width
