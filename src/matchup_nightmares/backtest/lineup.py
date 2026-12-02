"""Would the model have set a better lineup than you did?

MAE is an abstraction. This is the question that actually matters: across a
season, does starting the model's picks beat starting the ones you picked?

Four lineups are scored every week. The headline is **model vs naive**, and
the others exist to stop that number being misread:

``literal``    exactly the starters named, counting only those who played.
               Reference only — it under-fills whenever a starter is on bye or
               hurt, so beating it is not an achievement.
``naive``      every slot filled by trailing average (the house line). This is
               what a person actually does: start whoever has been producing.
               It is the honest baseline.
``model``      every slot filled by median projection.
``hindsight``  the best legal lineup after the fact. Unreachable, but it bounds
               how much was ever on the table — without it, "+12 points" could
               be most of what was winnable or a rounding error.

Comparing model against ``literal`` was the first thing tried here and it
overstated the model by roughly a factor of three, because in 12 of 18 weeks
the named starters could not fill four slots and the model was quietly playing
four players against two. ``naive`` fills the same slots from the same pool, so
the comparison isolates the projection instead of rewarding roster depth.

⚠️ Availability is taken from whether a player recorded a stat line that week.
Byes are knowable in advance, but a surprise inactive is not, so this is mildly
optimistic. It applies identically to all three lineups, so the comparison
stays fair even though the absolute totals are a touch generous.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import pandas as pd


@dataclass(frozen=True)
class SlotSpec:
    """A lineup's shape: how many of each position, plus flex eligibility."""

    counts: dict[str, int]
    flex: int = 0
    flex_positions: tuple[str, ...] = ("WR", "TE")

    @property
    def total(self) -> int:
        return sum(self.counts.values()) + self.flex


def best_lineup(
    pool: pd.DataFrame, spec: SlotSpec, value_col: str
) -> tuple[list[str], float]:
    """Highest-scoring legal lineup by ``value_col``.

    Exhaustive over flex choices. The pool is one team's bench, so the search
    space is tiny and an exact answer beats a greedy approximation that can be
    subtly wrong exactly when the flex decision is interesting.
    """
    if pool.empty:
        return [], 0.0

    by_pos = {
        pos: pool[pool["position"] == pos].sort_values(value_col, ascending=False)
        for pos in set(list(spec.counts) + list(spec.flex_positions))
    }

    # Fill the fixed slots greedily — with no cross-slot constraint, taking the
    # top N of each position is optimal.
    fixed: list[str] = []
    for pos, n in spec.counts.items():
        fixed.extend(by_pos.get(pos, pool.iloc[:0])["gsis_id"].head(n).tolist())

    if spec.flex == 0:
        chosen = fixed
    else:
        remaining = pool[
            ~pool["gsis_id"].isin(fixed) & pool["position"].isin(spec.flex_positions)
        ]
        best_extra, best_val = [], float("-inf")
        for combo in combinations(remaining["gsis_id"].tolist(), min(spec.flex, len(remaining))):
            val = remaining[remaining["gsis_id"].isin(combo)][value_col].sum()
            if val > best_val:
                best_val, best_extra = val, list(combo)
        chosen = fixed + best_extra

    scored = pool[pool["gsis_id"].isin(chosen)]
    return chosen, float(scored[value_col].sum())


def assign_slots(pool: pd.DataFrame, spec: SlotSpec, chosen: list[str]) -> dict[str, str]:
    """Which slot each chosen player actually fills.

    Labels must come from position, not from projection rank. Sorting the
    starters by points and dealing out slot names in spec order put a running
    back in the QB row and a quarterback at RB — the lineup was correct and the
    display was nonsense, which is worse than an obvious error.

    Fixed slots are filled first from players eligible for them; whoever is
    left over is the flex.
    """
    picked = pool[pool["gsis_id"].isin(chosen)]
    remaining = set(chosen)
    out: dict[str, str] = {}

    for pos, n in spec.counts.items():
        eligible = (
            picked[(picked["position"] == pos) & picked["gsis_id"].isin(remaining)]
            .sort_values("position")["gsis_id"]
            .tolist()
        )
        for gid in eligible[:n]:
            out[gid] = pos
            remaining.discard(gid)

    # Whatever is left goes to flex — but only if it is flex-eligible. A player
    # who is not gets "INELIGIBLE" rather than a FLEX label, which is what lets
    # a caller reject the lineup. Labelling him FLEX regardless would let a
    # second quarterback into a standard league's flex slot, and the lineup
    # would look legal in every count.
    eligible = set(spec.flex_positions)
    pos_by_id = picked.set_index("gsis_id")["position"].to_dict()
    for gid in remaining:
        out[gid] = "FLEX" if pos_by_id.get(gid) in eligible else "INELIGIBLE"
    return out


def is_legal(pool: pd.DataFrame, spec: SlotSpec, ids: list[str]) -> bool:
    """Could this lineup actually be submitted?

    Every fixed slot filled by an eligible player, the flex filled by a
    flex-eligible one, and no more players than there are slots.
    """
    if len(ids) > spec.total:
        return False
    slots = assign_slots(pool, spec, ids)
    if any(v == "INELIGIBLE" for v in slots.values()):
        return False
    for position, n in spec.counts.items():
        if sum(1 for v in slots.values() if v == position) > n:
            return False
    return sum(1 for v in slots.values() if v == "FLEX") <= spec.flex


def run_lineup_backtest(
    predictions: pd.DataFrame,
    roster: dict[str, str],
    starters: list[str],
    spec: SlotSpec,
    season: int,
    proj_col: str = "proj_points",
    actual_col: str = "fantasy_points_ppr",
    naive_col: str = "house_line",
) -> pd.DataFrame:
    """Week-by-week comparison of literal, naive, model and hindsight lineups.

    ``predictions`` needs gsis_id, week, position, the projection, the house
    line and the outcome. ``roster`` maps gsis_id -> display name; ``starters``
    is the gsis_ids actually named as starters.
    """
    rows = []
    for week, grp in predictions[predictions["season"] == season].groupby("week", sort=True):
        pool = grp[grp["gsis_id"].isin(roster)].copy()
        if pool.empty:
            continue

        started = pool[pool["gsis_id"].isin(starters)]
        literal_pts = float(started[actual_col].sum())

        naive_ids, _ = best_lineup(pool, spec, naive_col)
        naive_pts = float(pool[pool["gsis_id"].isin(naive_ids)][actual_col].sum())

        model_ids, _ = best_lineup(pool, spec, proj_col)
        model_pts = float(pool[pool["gsis_id"].isin(model_ids)][actual_col].sum())

        _best_ids, best_pts = best_lineup(pool, spec, actual_col)

        rows.append(
            {
                "week": int(week),
                "avail": len(pool),
                "slots": min(spec.total, len(pool)),
                "starters_up": len(started),
                "literal_pts": literal_pts,
                "naive_pts": naive_pts,
                "model_pts": model_pts,
                "hindsight_pts": float(best_pts),
                "model_vs_naive": model_pts - naive_pts,
                "model_names": ", ".join(roster[i] for i in model_ids),
            }
        )

    return pd.DataFrame(rows)


def summarise_lineup_backtest(report: pd.DataFrame) -> dict:
    """Season totals, measured against the naive lineup rather than the literal one."""
    literal = report["literal_pts"].sum()
    naive = report["naive_pts"].sum()
    model = report["model_pts"].sum()
    hindsight = report["hindsight_pts"].sum()
    winnable = hindsight - naive

    return {
        "weeks": len(report),
        "literal_total": literal,
        "naive_total": naive,
        "model_total": model,
        "hindsight_total": hindsight,
        "model_gain": model - naive,
        "winnable_gain": winnable,
        "pct_of_winnable": (model - naive) / winnable if winnable > 0 else float("nan"),
        "weeks_model_better": int((report["model_vs_naive"] > 0).sum()),
        "weeks_model_worse": int((report["model_vs_naive"] < 0).sum()),
        "weeks_tied": int((report["model_vs_naive"] == 0).sum()),
    }
