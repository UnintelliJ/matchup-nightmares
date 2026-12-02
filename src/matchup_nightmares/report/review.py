"""Look back at a week: what we said, what happened, and against whom.

Two views, answering different questions.

**Weekly** — for one week, every rostered player's projection beside the actual
result, the opponent faced, and whether the model would have started them. The
number that matters is points left on the bench: a projection can be badly
wrong and still set the right lineup, and it can be nearly right and still cost
you the week.

**Season** — per player, the projection's bias and error across the year. This
is the one that improves the model. A player the model is systematically wrong
about is a missing feature, and the per-player bias column is where that shows
up first. If a receiver is under-projected by four points a week for a month,
something about his role changed and nothing in the feature set noticed.

Both views can carry opponent coverage columns so a hypothesis about scheme can
be checked against the record rather than argued about.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from rich.table import Table
from rich.text import Text

from matchup_nightmares.report.terminal import classify


def _delta_text(value: float) -> Text:
    """Signed error, coloured by direction. Green = beat the projection."""
    style = "green" if value > 0 else "red" if value < 0 else "grey50"
    return Text(f"{value:+.1f}", style=style)


def weekly_review(
    week_rows: pd.DataFrame,
    started_ids: set[str],
    show_scheme: bool = False,
    name_col: str = "player_display_name",
) -> Table:
    """Projection vs outcome for one week, ordered by what actually happened."""
    data = week_rows.sort_values("fantasy_points_ppr", ascending=False)

    table = Table(
        title="Projected vs actual", title_style="bold", header_style="bold"
    )
    table.add_column("", width=3)  # started marker
    table.add_column("Player", no_wrap=True)
    table.add_column("Pos", width=3)
    table.add_column("Opp", width=4)
    if show_scheme:
        table.add_column("Zone%", justify="right")
    table.add_column("Proj", justify="right")
    table.add_column("Actual", justify="right")
    table.add_column("Δ", justify="right")
    table.add_column("Range", no_wrap=True)
    table.add_column("Called", no_wrap=True)

    for _, r in data.iterrows():
        started = r["gsis_id"] in started_ids
        label, colour = classify(r)
        delta = r["fantasy_points_ppr"] - r["proj_points"]

        # A player with no prior games is projected from the position median,
        # not from anything about him. In week 1 that is every rookie, and the
        # projection deserves to be read as a placeholder rather than a read.
        if r.get("used_position_fallback", False):
            label, colour = "NO HISTORY", "grey50"

        # Did the outcome land inside the predicted 80% band?
        inside = r["floor_p10"] <= r["fantasy_points_ppr"] <= r["ceiling_p90"]
        band = Text(
            f"{r['floor_p10']:.0f}–{r['ceiling_p90']:.0f}",
            style="grey50" if inside else "yellow",
        )

        row = [
            Text("▶" if started else " ", style="bold green" if started else ""),
            Text(str(r.get(name_col, "?")), style="" if started else "grey50"),
            str(r.get("position", "")),
            str(r.get("opponent_team", "")),
        ]
        if show_scheme:
            z = r.get("opp_zone_rate", float("nan"))
            row.append(f"{z:.0%}" if pd.notna(z) else "—")
        row += [
            f"{r['proj_points']:.1f}",
            Text(f"{r['fantasy_points_ppr']:.1f}", style="bold"),
            _delta_text(delta),
            band,
            Text(label, style=colour),
        ]
        table.add_row(*row)

    return table


def bench_summary(week_rows: pd.DataFrame, started_ids: set[str], spec) -> str:
    """How much was left on the bench, and who should have played.

    The alternative must be a *legal* lineup. Taking the top N scorers ignores
    slot limits and will happily recommend two quarterbacks in a one-QB league —
    which it did, the first week QBs were added.
    """
    from matchup_nightmares.backtest.lineup import best_lineup

    started = week_rows[week_rows["gsis_id"].isin(started_ids)]
    best_ids, _ = best_lineup(week_rows, spec, "fantasy_points_ppr")
    best = week_rows[week_rows["gsis_id"].isin(best_ids)]

    lost = float(best["fantasy_points_ppr"].sum() - started["fantasy_points_ppr"].sum())
    if lost <= 0.05:
        return "Optimal lineup — nothing left on the bench."

    missed = best[~best["gsis_id"].isin(started_ids)]
    names = ", ".join(missed["player_display_name"].tolist())
    return f"Left {lost:.1f} points on the bench. Should have started: {names}"


def season_review(
    rows: pd.DataFrame, name_col: str = "player_display_name", min_weeks: int = 2
) -> Table:
    """Per-player projection accuracy across a season.

    ``bias`` is mean(actual - projected): positive means the model has been
    under-projecting this player, which is the actionable direction.
    """
    rows = rows.copy()
    rows["err"] = rows["fantasy_points_ppr"] - rows["proj_points"]
    rows["inside"] = (
        (rows["fantasy_points_ppr"] >= rows["floor_p10"])
        & (rows["fantasy_points_ppr"] <= rows["ceiling_p90"])
    )

    agg = (
        rows.groupby([name_col, "position"], as_index=False)
        .agg(
            wk=("week", "nunique"),
            proj=("proj_points", "mean"),
            actual=("fantasy_points_ppr", "mean"),
            bias=("err", "mean"),
            mae=("err", lambda s: float(np.mean(np.abs(s)))),
            covered=("inside", "mean"),
        )
        .query("wk >= @min_weeks")
        .sort_values("bias", ascending=False)
    )

    table = Table(
        title="Season accuracy by player  (bias > 0 = model under-projected)",
        title_style="bold",
        header_style="bold",
    )
    table.add_column("Player", no_wrap=True)
    table.add_column("Pos", width=3)
    table.add_column("Wk", justify="right")
    table.add_column("Proj", justify="right")
    table.add_column("Actual", justify="right")

    # The model fits the conditional median of a right-skewed distribution, so
    # it under-projects everyone by roughly a point. Showing raw bias makes
    # every player look under-projected and hides which ones actually are, so
    # the systematic part is subtracted out into its own column.
    systematic = agg["bias"].median()

    table.add_column("Bias", justify="right")
    table.add_column("vs typ", justify="right")
    table.add_column("MAE", justify="right")
    table.add_column("In 80%", justify="right")

    for _, r in agg.iterrows():
        # Coverage far from 80% means the interval is wrong for this player,
        # not merely the point estimate.
        cov = r["covered"]
        cov_style = "grey50" if 0.65 <= cov <= 0.92 else "yellow"
        table.add_row(
            str(r[name_col]),
            str(r["position"]),
            str(int(r["wk"])),
            f"{r['proj']:.1f}",
            f"{r['actual']:.1f}",
            Text(f"{r['bias']:+.1f}", style="grey50"),
            _delta_text(r["bias"] - systematic),
            f"{r['mae']:.1f}",
            Text(f"{cov:.0%}", style=cov_style),
        )

    table.caption = (
        f"Bias is inflated for everyone by ~{systematic:+.1f} — the model fits the median of a\n"
        "right-skewed distribution. 'vs typ' removes that; only it indicates a player-specific miss.\n"
        "Yellow 'In 80%' means the interval is wrong for that player, not just the point estimate."
    )
    table.caption_style = "grey50"
    return table


def scheme_diagnostic(rows: pd.DataFrame, name_col: str = "player_display_name") -> str:
    """Does projection error track the coverage a player faced?

    The honest test of the 'adjust for zone' hypothesis, run on the actual
    record. A meaningful correlation would show up here per player.
    """
    if "opp_zone_rate" not in rows.columns or rows["opp_zone_rate"].isna().all():
        return "No coverage data attached — re-run with --with-scheme."

    d = rows.dropna(subset=["opp_zone_rate"]).copy()
    d["err"] = d["fantasy_points_ppr"] - d["proj_points"]
    if len(d) < 5:
        return "Too few charted weeks to say anything."

    overall = d["err"].corr(d["opp_zone_rate"])
    headline = (
        f"corr(projection error, opponent zone rate) = {overall:+.3f} "
        f"over {len(d)} player-weeks"
    )
    lines = [headline]

    grouped = [(n, g) for n, g in d.groupby(name_col) if len(g) >= 4]
    if grouped:
        lines.append("per player — 'noise' means it does not clear 2 standard errors:")
        rows = []
        for name, g in grouped:
            c = g["err"].corr(g["opp_zone_rate"])
            if pd.isna(c):
                continue
            n = len(g)
            se = 1.0 / np.sqrt(max(n - 3, 1))  # Fisher-z approximation
            verdict = "noise" if abs(c) < 2 * se else "worth a look"
            rows.append((c, name, n, se, verdict))
        for c, name, n, se, verdict in sorted(rows):
            lines.append(f"    {name:22s} {c:+.3f}  (n={n:2d}, 2se={2*se:.2f})  {verdict}")

    caveat = (
        "\nWith a season of one roster, almost nothing here clears the bar — the largest"
        "\ncorrelation among seven players is expected to look big by chance. Treat this"
        "\nas a way to spot a hypothesis worth testing on the full dataset, not the test."
    )
    lines.append(caveat)
    return "\n".join(lines)
