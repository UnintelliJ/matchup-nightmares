"""A played week, judged three ways: what you started, what the model would
have started, and what was best in hindsight.

The question a close loss raises is "was that the lineup, or the dice?", and
the pieces here are arranged to answer exactly that:

* **Pre-game P(win)** for the lineups both teams actually fielded, simulated
  from projections made as of kickoff. A 45% underdog who loses by two was not
  wronged by the model or by their own decisions.
* **Would the model's lineup have flipped it?** Scored in ESPN's own points —
  the currency the matchup was decided in — so a swap is judged by what it
  would really have added, not by a PPR number the league does not use.
* **Hindsight optimal** bounds how much was ever on the table. A lineup can be
  wrong and still not be why you lost.

**What the model does not choose.** Kickers, defences, and any player without
a projection (a rookie with no NFL snaps, a crosswalk miss) keep whatever slot
ESPN locked them into, in the model's lineup as in yours. The model is only
credited or blamed for the decisions it was actually able to make.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from matchup_nightmares.backtest.lineup import SlotSpec, best_lineup

SKILL = ("QB", "RB", "WR", "TE")

# Stand-ins for starters the model cannot project, used only inside the win
# probability. Roughly a league-average week at each; applied identically to
# both sides, so they shift both totals rather than tilting the matchup.
PLACEHOLDER_POINTS = {"K": 8.0, "DST": 7.0}


@dataclass
class TeamWeek:
    """One team's week, assembled."""

    team_name: str
    opponent_name: str | None
    result: dict
    lineup: pd.DataFrame          # every rostered player, projected where possible
    spec: SlotSpec
    notes: list[str] = field(default_factory=list)


def locked_and_free(lineup: pd.DataFrame, spec: SlotSpec) -> tuple[pd.DataFrame, SlotSpec]:
    """Split a roster into what the model may move and the slots left for it.

    Returns the pool the model chooses from and a SlotSpec with the locked
    players' slots removed. A player is locked when ESPN started them and the
    model has no projection for them.
    """
    started = lineup["started"] & (lineup["slot"] != "IR")
    locked = lineup[started & lineup["proj_points"].isna() & lineup["position"].isin(SKILL)]

    counts = dict(spec.counts)
    flex = spec.flex
    for slot in locked["slot"]:
        if slot == "FLEX":
            flex = max(0, flex - 1)
        elif slot in counts:
            counts[slot] = max(0, counts[slot] - 1)

    free = lineup[
        lineup["position"].isin(SKILL)
        & lineup["proj_points"].notna()
        & (lineup["slot"] != "IR")
        & ~lineup.get("ruled_out", pd.Series(False, index=lineup.index)).fillna(False).astype(bool)
    ]
    return free, SlotSpec(counts=counts, flex=flex, flex_positions=spec.flex_positions)


def _keyed_by_espn(frame: pd.DataFrame, value_col: str) -> pd.DataFrame:
    """A pool for ``best_lineup``, which keys on a column named gsis_id.

    Lineups are identified by ESPN id here because every rostered player has
    one, while a gsis_id can be missing for a crosswalk miss.
    """
    return pd.DataFrame({
        "gsis_id": frame["espn_id"].to_numpy(),
        "position": frame["position"].to_numpy(),
        value_col: frame[value_col].to_numpy(),
    })


def model_lineup(lineup: pd.DataFrame, spec: SlotSpec) -> list[str]:
    """The lineup the model would have set, as espn_ids.

    Locked players (ESPN-started, unprojectable) keep their slots; the model
    fills the rest by median projection.
    """
    started = lineup["started"] & (lineup["slot"] != "IR")
    keep = lineup[started & ~(lineup["position"].isin(SKILL) & lineup["proj_points"].notna())]

    free, reduced = locked_and_free(lineup, spec)
    pool = _keyed_by_espn(free, "proj_points")
    chosen, _ = best_lineup(pool, reduced, "proj_points")
    return keep["espn_id"].tolist() + list(chosen)


def hindsight_lineup(lineup: pd.DataFrame, spec: SlotSpec) -> list[str]:
    """The best legal lineup given what everyone actually scored.

    Only skill slots are re-optimised; kickers and defences stay as fielded,
    so the gap measures skill-position decisions and nothing else.
    """
    started = lineup["started"] & (lineup["slot"] != "IR")
    keep = lineup[started & ~lineup["position"].isin(SKILL)]
    pool = lineup[lineup["position"].isin(SKILL) & (lineup["slot"] != "IR")]
    pool = _keyed_by_espn(pool, "espn_points")
    chosen, _ = best_lineup(pool, spec, "espn_points")
    return keep["espn_id"].tolist() + list(chosen)


def points(lineup: pd.DataFrame, ids: list) -> float:
    return float(lineup.loc[lineup["espn_id"].isin(ids), "espn_points"].sum())


def verdict_for(margin_actual: float, margin_model: float, p_win: float | None) -> str:
    """One sentence on whether the result was the lineup or the variance."""
    lost = margin_actual < 0
    flipped = (margin_actual < 0) != (margin_model < 0)
    odds = "" if p_win is None else f" at {p_win:.0%} pre-game"

    if lost and flipped:
        return f"the model's lineup would have WON by {margin_model:+.1f}{odds}"
    if not lost and flipped:
        return f"the model's lineup would have LOST ({margin_model:+.1f}) — your calls won this{odds}"
    if lost:
        if p_win is not None and p_win >= 0.5:
            return f"lost as the favourite{odds}; no lineup the model would set changes it"
        return f"lost as the underdog{odds}; no lineup the model would set changes it"
    return f"won{odds}; the model's lineup also wins"


def calibration(frame: pd.DataFrame) -> dict:
    """How the quantile model did across every projected player this week.

    ``frame`` needs proj_points, floor_p10, ceiling_p90, house_line, actual.
    Scored in PPR, the model's own target — this is the model's report card,
    separate from any league's scoring.
    """
    df = frame.dropna(subset=["actual", "proj_points"])
    if df.empty:
        return {"n": 0}
    err = df["actual"] - df["proj_points"]
    naive = df["actual"] - df["house_line"]
    inside = df["actual"].between(df["floor_p10"], df["ceiling_p90"])
    return {
        "n": len(df),
        "mae_model": float(err.abs().mean()),
        "mae_naive": float(naive.abs().mean()),
        # A projection is a MEDIAN, so the honest calibration check is whether
        # half the field finishes above it. The mean error cannot be zero for a
        # median forecast of a right-skewed quantity — fantasy points have a
        # mean-median gap near +2.9 — and reading it as bias sends you hunting
        # for a defect that is arithmetic.
        "share_above": float((df["actual"] > df["proj_points"]).mean()),
        "median_bias": float(err.median()),
        "bias": float(err.mean()),
        "coverage_80": float(inside.mean()),
        "above_p90": float((df["actual"] > df["ceiling_p90"]).mean()),
        "below_p10": float((df["actual"] < df["floor_p10"]).mean()),
    }


def calibration_by_position(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pos, grp in frame.groupby("position"):
        c = calibration(grp)
        if c["n"]:
            rows.append({"position": pos, **c})
    return pd.DataFrame(rows)


def placeholder_value(row: pd.Series, proj_median_by_pos: dict[str, float]) -> float:
    """What an unprojectable starter is worth inside the win probability."""
    if row["position"] in PLACEHOLDER_POINTS:
        return PLACEHOLDER_POINTS[row["position"]]
    return float(proj_median_by_pos.get(row["position"], 8.0))


def p_win_from_totals(mine: np.ndarray, theirs: np.ndarray) -> float:
    return float((mine - theirs > 0).mean())
