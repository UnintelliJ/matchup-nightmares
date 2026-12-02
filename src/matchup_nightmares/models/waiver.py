"""Which available player would actually improve your team.

A free agent's projection is not his value to you. A 16-point quarterback is
worth nothing behind a 16-point quarterback, because you can only start one;
a 9-point tight end is worth four points a week if your tight end projects 5.
Value is **marginal**: how much better your best legal lineup becomes if you
add him, which depends entirely on the shape of the roster you already have.

That reframing is the whole point. It is also why this is worth more than
lineup optimisation: setting a lineup is bounded by the players you own —
perfect hindsight over 2025 was only ~120 points, and the model captures a
single-digit fraction of it. Acquisition has no such ceiling.

Two costs are made explicit rather than assumed away:

*The drop.* Adding requires dropping, so the reported gain is net of losing
your worst bench player — the one the optimiser would never start anyway.

*The horizon.* A player is added for the rest of the season, not one week, so
a one-week projection overstates a streamer and understates someone stepping
into a permanent role. Both a single-week and a rest-of-season view are
reported, and they frequently disagree.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from matchup_nightmares.backtest.lineup import SlotSpec, best_lineup


@dataclass(frozen=True)
class WaiverTarget:
    """One available player, valued by what he would change."""

    name: str
    position: str
    team: str
    percent_owned: float
    injury_status: str | None
    proj_points: float
    floor_p10: float
    ceiling_p90: float
    lineup_gain: float
    would_start: bool
    drop_candidate: str | None

    @property
    def worth_a_claim(self) -> bool:
        """A gain small enough to be noise is not a reason to burn a claim."""
        return self.lineup_gain >= 0.5


def _lineup_value(pool: pd.DataFrame, spec: SlotSpec, value_col: str) -> float:
    _ids, total = best_lineup(pool, spec, value_col)
    return float(total)


def worst_droppable(
    roster: pd.DataFrame, spec: SlotSpec, value_col: str = "proj_points"
) -> str | None:
    """The bench player the optimiser would never start.

    Dropping a starter to add a free agent is almost never right, so the drop
    candidate is drawn from outside the optimal lineup.
    """
    starters, _ = best_lineup(roster, spec, value_col)
    bench = roster[~roster["gsis_id"].isin(starters)]
    if bench.empty:
        return None
    return str(bench.sort_values(value_col).iloc[0]["player_display_name"])


def starter_baseline(
    roster: pd.DataFrame, spec: SlotSpec, value_col: str = "proj_points"
) -> dict[str, float]:
    """What you currently start at each position, at its weakest.

    This is the bar an addition has to clear, and it differs by position: a
    16-point quarterback behind a 17-point one is a miss by a point, while a
    16-point tight end behind a 10-point one is a transformation.
    """
    starters, _ = best_lineup(roster, spec, value_col)
    playing = roster[roster["gsis_id"].isin(starters)]
    return playing.groupby("position")[value_col].min().to_dict()


def rank_waivers(
    roster: pd.DataFrame,
    available: pd.DataFrame,
    spec: SlotSpec,
    value_col: str = "proj_points",
    limit: int = 20,
    baseline: dict[str, float] | None = None,
) -> list[WaiverTarget]:
    """Rank available players by how much they would improve the lineup.

    ``roster`` and ``available`` must both already carry projections and the
    identity columns. Positions the league does not start are dropped: a kicker
    is not a lineup upgrade in a model that does not cover kickers.
    """
    startable = set(spec.counts) | set(spec.flex_positions)
    available = available[available["position"].isin(startable)]
    if available.empty:
        return []

    base = _lineup_value(roster, spec, value_col)
    drop = worst_droppable(roster, spec, value_col)
    if baseline is None:
        baseline = starter_baseline(roster, spec, value_col)

    out: list[WaiverTarget] = []
    for _, fa in available.iterrows():
        # The comparison must be like-for-like: add the free agent, remove the
        # player you would actually cut, then re-optimise.
        trial = pd.concat([roster[roster["player_display_name"] != drop], fa.to_frame().T])
        gain = _lineup_value(trial, spec, value_col) - base
        new_starters, _ = best_lineup(trial, spec, value_col)

        out.append(
            WaiverTarget(
                name=str(fa["player_display_name"]),
                position=str(fa["position"]),
                team=str(fa.get("team", "")),
                percent_owned=float(fa.get("percent_owned", 0.0)),
                injury_status=fa.get("injury_status"),
                proj_points=float(fa[value_col]),
                floor_p10=float(fa.get("floor_p10", np.nan)),
                ceiling_p90=float(fa.get("ceiling_p90", np.nan)),
                lineup_gain=float(gain),
                would_start=fa["gsis_id"] in new_starters,
                drop_candidate=drop,
            )
        )

    # Marginal gain is zero for most of the pool — you already start someone
    # better at that slot — so the tie-break decides what the table shows.
    # Raw projection is the wrong one: quarterbacks outscore every other
    # position in absolute points, so it returns six backup QBs and no sign of
    # the receiver who is a point off your worst starter. Ranking by the gap to
    # your own weakest starter at that position puts every position on the same
    # scale, which is the comparison a manager is actually making.
    def shortfall(t: WaiverTarget) -> float:
        return t.proj_points - baseline.get(t.position, 0.0)

    out.sort(key=lambda t: (-t.lineup_gain, -shortfall(t)))
    return out[:limit]


def positional_need(
    roster: pd.DataFrame, spec: SlotSpec, value_col: str = "proj_points"
) -> pd.DataFrame:
    """Where the lineup is weakest, by what each started slot projects.

    Answers the question a ranked list does not: even if nobody on waivers is a
    clear add, which position is the hole?
    """
    starters, _ = best_lineup(roster, spec, value_col)
    started = roster[roster["gsis_id"].isin(starters)]
    rows = (
        started.groupby("position")
        .agg(
            n=("gsis_id", "size"),
            weakest=(value_col, "min"),
            weakest_player=("player_display_name", lambda s: s.iloc[0]),
            mean=(value_col, "mean"),
        )
        .reset_index()
        .sort_values("weakest")
    )
    # Name the actual weakest starter, not whichever row happened to be first.
    fix = []
    for _, r in rows.iterrows():
        pos_players = started[started["position"] == r["position"]]
        fix.append(pos_players.sort_values(value_col).iloc[0]["player_display_name"])
    rows["weakest_player"] = fix
    return rows
