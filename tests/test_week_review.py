"""Week review: the model is judged only on decisions it could make."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from matchup_nightmares.backtest.lineup import SlotSpec
from matchup_nightmares.report import week_review as wr

SPEC = SlotSpec(counts={"QB": 1, "RB": 1, "WR": 1}, flex=1, flex_positions=("RB", "WR", "TE"))


def _row(eid, pos, slot, proj, pts, ruled_out=False):
    return {"espn_id": eid, "position": pos, "slot": slot, "started": slot not in ("BENCH", "IR"),
            "proj_points": proj, "espn_points": pts, "ruled_out": ruled_out}


def _roster(*rows):
    return pd.DataFrame(list(rows))


def test_model_starts_by_projection_and_keeps_kicker():
    lu = _roster(
        _row(1, "QB", "QB", 20, 15), _row(2, "RB", "RB", 10, 30), _row(3, "RB", "BENCH", 14, 2),
        _row(4, "WR", "WR", 12, 10), _row(5, "WR", "FLEX", 9, 12), _row(6, "K", "K", None, 8),
    )
    ids = set(wr.model_lineup(lu, SPEC))
    assert ids == {1, 3, 2, 4, 6}  # RB 14 moves into flex over WR 9; kicker untouched


def test_unprojected_starter_keeps_their_slot():
    """A rookie with no projection is your call, not the model's."""
    lu = _roster(
        _row(1, "QB", "QB", 20, 15), _row(2, "RB", "RB", None, 22), _row(3, "RB", "BENCH", 14, 2),
        _row(4, "WR", "WR", 12, 10), _row(5, "WR", "FLEX", 9, 12),
    )
    ids = set(wr.model_lineup(lu, SPEC))
    assert 2 in ids            # locked
    assert len(ids) == 4       # and it consumed a slot rather than adding one
    assert 3 in ids and 5 not in ids


def test_ruled_out_player_is_never_started_by_the_model():
    lu = _roster(
        _row(1, "QB", "QB", 20, 15), _row(2, "RB", "RB", 30, 0, ruled_out=True),
        _row(3, "RB", "BENCH", 5, 9), _row(4, "WR", "WR", 12, 10), _row(5, "WR", "BENCH", 9, 12),
    )
    assert 2 not in wr.model_lineup(lu, SPEC)


def test_hindsight_uses_actual_points_and_ignores_ir():
    lu = _roster(
        _row(1, "QB", "QB", 20, 15), _row(2, "RB", "RB", 10, 3), _row(3, "RB", "BENCH", 5, 20),
        _row(4, "WR", "WR", 12, 10), _row(5, "WR", "BENCH", 9, 12), _row(6, "WR", "IR", 9, 40),
    )
    ids = set(wr.hindsight_lineup(lu, SPEC))
    assert ids == {1, 3, 5, 4}
    assert wr.points(lu, list(ids)) == pytest.approx(57.0)


@pytest.mark.parametrize("margin, model_margin, expect", [
    (-2.0, 5.0, "would have WON"),
    (4.0, -1.0, "would have LOST"),
    (-2.0, -1.0, "no lineup the model would set"),
    (10.0, 12.0, "also wins"),
])
def test_verdict(margin, model_margin, expect):
    assert expect in wr.verdict_for(margin, model_margin, 0.5)


def test_calibration_counts_tails_and_compares_to_naive():
    f = pd.DataFrame({
        "proj_points": [10.0, 10.0, 10.0, 10.0], "floor_p10": [5.0] * 4, "ceiling_p90": [15.0] * 4,
        "house_line": [12.0] * 4, "actual": [20.0, 1.0, 10.0, np.nan], "position": ["WR"] * 4,
    })
    c = wr.calibration(f)
    assert c["n"] == 3
    # A median forecast is calibrated when half the field beats it; the MEAN
    # error is positive on skewed data even when the median is perfect.
    assert c["share_above"] == pytest.approx(1 / 3)
    assert c["median_bias"] == pytest.approx(0.0)
    assert c["above_p90"] == pytest.approx(1 / 3) and c["below_p10"] == pytest.approx(1 / 3)
    assert c["mae_model"] == pytest.approx((10 + 9 + 0) / 3)
    assert c["mae_naive"] == pytest.approx((8 + 11 + 2) / 3)
