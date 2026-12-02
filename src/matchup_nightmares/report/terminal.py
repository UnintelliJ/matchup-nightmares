"""Terminal rendering of projections as distributions, not point estimates.

The model's whole claim is that two players projected at 11 points can be
completely different bets. A table of single numbers throws that away, so every
player is drawn as a floor-to-ceiling bar with the median marked:

    Zay Flowers      WR  BAL  ██████●━━━━━━      11.2   4.1 ─ 19.8   SAFE

The bar is scaled to a shared axis across all rows, so widths are comparable
down the column — a wide bar really is a riskier player, not just a longer
name. ``rich`` is already present via typer, so this needs no new dependency.
"""

from __future__ import annotations

import pandas as pd
from rich.console import Console
from rich.table import Table
from rich.text import Text

# Fraction of the p10-p90 spread, relative to the median projection, above
# which a player is called volatile. Tuned by eye against 2025 output: most
# WR/TE land between 0.8 and 2.2.
VOLATILE_RATIO = 1.6
SAFE_RATIO = 1.0


def classify(row) -> tuple[str, str]:
    """A short label for the shape of a player's distribution.

    Judged on absolute outcomes, not residual-vs-line: a player with a real
    shot at 20 and a real shot at under 5 is a coin flip regardless of where
    his trailing average happens to sit.
    """
    spread, proj = row["spread_p10_p90"], max(row["proj_points"], 1e-6)
    ratio = spread / proj

    if row.get("p_ceiling", 0.0) >= 0.25 and row.get("p_dud", 0.0) >= 0.25:
        return "COIN FLIP", "yellow"
    if ratio >= VOLATILE_RATIO:
        return "VOLATILE", "magenta"
    if ratio <= SAFE_RATIO:
        return "SAFE", "green"
    return "NEUTRAL", "cyan"


def _bar(lo: float, med: float, hi: float, axis_lo: float, axis_hi: float, width: int = 22) -> Text:
    """One player's floor-to-ceiling range on a shared axis."""
    span = max(axis_hi - axis_lo, 1e-6)
    to_col = lambda v: max(0, min(width - 1, int((v - axis_lo) / span * (width - 1))))

    c_lo, c_med, c_hi = to_col(lo), to_col(med), to_col(hi)
    out = Text()
    for i in range(width):
        if i == c_med:
            out.append("●", style="bold white")
        elif c_lo <= i <= c_hi:
            out.append("█", style="blue")
        else:
            out.append("─", style="grey30")
    return out


def projection_table(
    df: pd.DataFrame,
    title: str = "Projections",
    name_col: str = "player_display_name",
    limit: int | None = None,
) -> Table:
    """Render projections with their distributions.

    ``df`` needs the columns produced by ``models.quantile.summarise`` plus a
    name, position and team.
    """
    data = df.sort_values("proj_points", ascending=False)
    if limit:
        data = data.head(limit)

    axis_lo = float(min(data["floor_p10"].min(), 0.0))
    axis_hi = float(data["ceiling_p90"].max())

    table = Table(title=title, title_style="bold", header_style="bold", expand=False)
    table.add_column("Player", no_wrap=True)
    table.add_column("Pos", width=3)
    table.add_column("Tm", width=4)
    table.add_column(f"floor {axis_lo:.0f} ─ ceiling {axis_hi:.0f}", no_wrap=True)
    table.add_column("Proj", justify="right")
    table.add_column("Floor", justify="right")
    table.add_column("Ceil", justify="right")
    table.add_column("20+", justify="right")
    table.add_column("<5", justify="right")
    table.add_column("Nature", no_wrap=True)

    for _, r in data.iterrows():
        label, colour = classify(r)
        # No prior games means the line is the position median, so the whole
        # distribution describes a generic player at that position.
        if r.get("used_position_fallback", False):
            label, colour = "NO HISTORY", "grey50"
        table.add_row(
            str(r.get(name_col, "?")),
            str(r.get("position", "")),
            str(r.get("team", "")),
            _bar(r["floor_p10"], r["proj_points"], r["ceiling_p90"], axis_lo, axis_hi),
            f"{r['proj_points']:.1f}",
            f"{r['floor_p10']:.1f}",
            f"{r['ceiling_p90']:.1f}",
            f"{r.get('p_ceiling', float('nan')):.0%}",
            f"{r.get('p_dud', float('nan')):.0%}",
            Text(label, style=colour),
        )
    return table


def lineup_panel(
    starters: pd.DataFrame, bench: pd.DataFrame, name_col: str = "player_display_name"
) -> Table:
    """Start/sit view: the chosen lineup above what it beat."""
    table = Table(title="Recommended lineup", title_style="bold", header_style="bold")
    table.add_column("Slot", no_wrap=True)
    table.add_column("Player", no_wrap=True)
    table.add_column("Proj", justify="right")
    table.add_column("Floor", justify="right")
    table.add_column("Ceil", justify="right")
    table.add_column("Nature", no_wrap=True)

    for _, r in starters.iterrows():
        label, colour = classify(r)
        table.add_row(
            Text(str(r.get("slot", "")), style="bold"),
            str(r.get(name_col, "?")),
            f"{r['proj_points']:.1f}",
            f"{r['floor_p10']:.1f}",
            f"{r['ceiling_p90']:.1f}",
            Text(label, style=colour),
        )

    if not bench.empty:
        table.add_section()
        for _, r in bench.iterrows():
            label, colour = classify(r)
            table.add_row(
                Text("bench", style="grey50"),
                Text(str(r.get(name_col, "?")), style="grey50"),
                Text(f"{r['proj_points']:.1f}", style="grey50"),
                Text(f"{r['floor_p10']:.1f}", style="grey50"),
                Text(f"{r['ceiling_p90']:.1f}", style="grey50"),
                Text(label, style="grey50"),
            )
    return table


def render(*renderables) -> None:
    console = Console()
    for r in renderables:
        console.print(r)
        console.print()
