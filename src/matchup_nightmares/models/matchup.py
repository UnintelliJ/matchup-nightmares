"""Head-to-head simulation, and choosing a lineup for the bet you are in.

Two ideas that only work together.

**Simulate both sides.** Comparing your distribution against a single opponent
number throws away the half of the variance that belongs to them. A 120-point
favourite against a 115-point opponent is not 60% to win — both totals move,
and the difference has roughly √2 times the spread of either. Simulating both
rosters and differencing gives the real number.

**Then pick for the situation.** Once the opponent is a distribution rather than
a constant, expected points stops being the objective. A heavy favourite wants
the lineup that most often clears a bar they are likely to clear anyway; a heavy
underdog needs variance, because the median outcome loses. Ranking candidate
lineups by P(win) rather than by projection is the only way that shows up.

Opposing rosters are simulated with their own correlation structure, and the two
sides are drawn independently of each other — a real cross-roster effect exists
only when players share an NFL game, which is rare across two fantasy teams and
measured at +0.02 anyway.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from matchup_nightmares.backtest.lineup import SlotSpec, best_lineup, is_legal
from matchup_nightmares.models import simulate


@dataclass(frozen=True)
class LineupOption:
    """One legal lineup and the shape of the week it implies."""

    label: str
    ids: tuple[str, ...]
    mean: float
    floor_p10: float
    ceiling_p90: float
    std: float
    p_win: float | None

    @property
    def names(self) -> str:
        return self.label


def simulate_side(
    qpred: pd.DataFrame,
    house_line: np.ndarray,
    players: pd.DataFrame,
    chosen: list[str],
    n_sims: int,
    seed: int,
) -> np.ndarray:
    """One roster's simulated weekly total."""
    return simulate.simulate_lineup(
        qpred, house_line, players, chosen, n_sims=n_sims, seed=seed
    )


def head_to_head(
    mine: np.ndarray,
    theirs: np.ndarray,
) -> dict:
    """Win probability and margin from two simulated totals.

    The margin's spread is the point: it is wider than either side's, which is
    why comparing against the opponent's *mean* overstates how settled a
    matchup is.
    """
    if len(mine) != len(theirs):
        raise ValueError(f"sim counts differ: {len(mine)} vs {len(theirs)}")
    margin = mine - theirs
    return {
        "p_win": float((margin > 0).mean()),
        "my_mean": float(mine.mean()),
        "their_mean": float(theirs.mean()),
        "margin_mean": float(margin.mean()),
        "margin_std": float(margin.std()),
        "margin_p10": float(np.percentile(margin, 10)),
        "margin_p90": float(np.percentile(margin, 90)),
        "my_std": float(mine.std()),
        "their_std": float(theirs.std()),
    }


NAME_SUFFIXES = {"jr", "jr.", "sr", "sr.", "ii", "iii", "iv", "v"}


def short_name(full: str) -> str:
    """"Kenneth Walker III" -> "K. Walker".

    A bare last word is ambiguous exactly where it matters: it turns Walker III
    into "III" and Mike Washington Jr. into "Jr.", and "Williams" could be the
    quarterback or the receiver on the same roster.
    """
    parts = [p for p in str(full).split() if p.lower() not in NAME_SUFFIXES]
    if len(parts) < 2:
        return str(full)
    return f"{parts[0][0]}. {parts[-1]}"


def candidate_lineups(
    pool: pd.DataFrame,
    spec: SlotSpec,
    value_col: str = "proj_points",
    max_swaps: int = 2,
    limit: int = 12,
) -> list[tuple[str, list[str]]]:
    """Legal lineups worth considering, not every legal lineup.

    The full space is combinatorial and mostly uninteresting — swapping your
    third-best receiver for your fourth changes nothing you would act on. This
    takes the projection-optimal lineup and enumerates single and double swaps
    against the bench, which is the set of decisions a manager actually faces.
    """
    optimal, _ = best_lineup(pool, spec, value_col)
    seen = {frozenset(optimal)}
    out: list[tuple[str, list[str]]] = [("optimal (by projection)", list(optimal))]

    names = pool.set_index("gsis_id")["player_display_name"].to_dict()
    proj = pool.set_index("gsis_id")[value_col].to_dict()
    bench = [g for g in pool["gsis_id"] if g not in optimal]

    # Order swaps by how small a projection sacrifice they make. A decision is
    # only live when two players project similarly — swapping a 20-point starter
    # for a 2-point rookie is not a risk trade-off, it is just worse, and
    # filling the table with those hides the ones worth thinking about.
    bench.sort(key=lambda g: -proj.get(g, 0.0))

    def legal(ids: list[str]) -> bool:
        """Legality is delegated, so flex eligibility is checked in one place."""
        return is_legal(pool, spec, ids) and len(ids) == min(spec.total, len(pool))

    scored: list[tuple[float, str, list[str]]] = []
    for n_swap in range(1, max_swaps + 1):
        for outs in combinations(optimal, n_swap):
            for ins in combinations(bench, n_swap):
                ids = [g for g in optimal if g not in outs] + list(ins)
                key = frozenset(ids)
                if key in seen or not legal(ids):
                    continue
                seen.add(key)
                cost = sum(proj.get(o, 0.0) for o in outs) - sum(proj.get(i, 0.0) for i in ins)
                swap = ", ".join(
                    f"{short_name(names.get(o, o))}→{short_name(names.get(i, i))}"
                    for o, i in zip(outs, ins, strict=True)
                )
                scored.append((cost, swap, ids))

    # Cheapest sacrifices first — those are the live decisions.
    scored.sort(key=lambda t: t[0])
    for cost, swap, ids in scored[: max(limit - 1, 0)]:
        out.append((f"{swap}  (-{cost:.1f} proj)", ids))
    return out


def compare_lineups(
    qpred: pd.DataFrame,
    house_line: np.ndarray,
    pool: pd.DataFrame,
    options: list[tuple[str, list[str]]],
    opponent_totals: np.ndarray | None = None,
    n_sims: int = 10_000,
    seed: int = 0,
) -> list[LineupOption]:
    """Simulate every candidate lineup so they can be ranked by risk, not points."""
    results = []
    for i, (label, ids) in enumerate(options):
        totals = simulate_side(qpred, house_line, pool, ids, n_sims=n_sims, seed=seed + i)
        p_win = None
        if opponent_totals is not None:
            n = min(len(totals), len(opponent_totals))
            p_win = float((totals[:n] > opponent_totals[:n]).mean())
        results.append(
            LineupOption(
                label=label,
                ids=tuple(ids),
                mean=float(totals.mean()),
                floor_p10=float(np.percentile(totals, 10)),
                ceiling_p90=float(np.percentile(totals, 90)),
                std=float(totals.std()),
                p_win=p_win,
            )
        )
    return results


def recommend(options: list[LineupOption]) -> dict[str, LineupOption]:
    """The lineup that best serves each objective.

    These frequently disagree, and that disagreement is the useful output: if
    the highest-floor and highest-ceiling lineups are the same, the decision is
    easy; if they are not, the matchup tells you which to take.
    """
    if not options:
        return {}
    picks = {
        "most points": max(options, key=lambda o: o.mean),
        "highest floor": max(options, key=lambda o: o.floor_p10),
        "highest ceiling": max(options, key=lambda o: o.ceiling_p90),
    }
    if options[0].p_win is not None:
        picks["best win chance"] = max(options, key=lambda o: o.p_win or 0.0)
    return picks
