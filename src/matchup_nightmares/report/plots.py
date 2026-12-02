"""Seaborn figures for the Monte Carlo.

Kept out of the notebook so the notebook reads as an argument rather than as
plotting boilerplate, and so the figures are testable and reusable from the CLI.

Every chart here answers a question the terminal tables cannot:

* ``lineup_total`` — what will my *team* score, not each player
* ``correlation_effect`` — does stacking actually widen the total (barely)
* ``player_distributions`` — who is a floor play and who is a dart
* ``win_probability_curve`` — how the matchup flips as the opponent's total moves
* ``season_wins`` — the record this roster implies over a full season
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# One palette, colourblind-safe, applied everywhere.
PALETTE = "colorblind"
FLOOR_C, MEDIAN_C, CEIL_C = "#B3446C", "#1B2A41", "#2E7D32"


def use_house_style() -> None:
    """Consistent look across every figure in the notebook."""
    sns.set_theme(style="whitegrid", palette=PALETTE, context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def lineup_total(totals: np.ndarray, opponent: float | None = None, ax=None):
    """Distribution of the simulated weekly team total."""
    ax = ax or plt.subplots(figsize=(9, 4.5))[1]
    sns.histplot(totals, bins=60, kde=True, ax=ax, color="#4C72B0", alpha=0.45,
                 edgecolor=None, line_kws={"linewidth": 2})

    p10, med, p90 = np.percentile(totals, [10, 50, 90])
    for val, colour, label in (
        (p10, FLOOR_C, f"10th pct  {p10:.0f}"),
        (med, MEDIAN_C, f"median  {med:.0f}"),
        (p90, CEIL_C, f"90th pct  {p90:.0f}"),
    ):
        ax.axvline(val, color=colour, linestyle="--", linewidth=1.6, label=label)

    if opponent is not None:
        p_win = float((totals > opponent).mean())
        ax.axvline(opponent, color="black", linewidth=2.2,
                   label=f"opponent {opponent:.0f} — win {p_win:.0%}")
        # Shade only the losing tail; the eye should land on the risk.
        lo = totals[totals <= opponent]
        if len(lo):
            sns.histplot(lo, bins=30, ax=ax, color="#C44E52", alpha=0.30, edgecolor=None)

    ax.set_title("Simulated weekly team total")
    ax.set_xlabel("fantasy points")
    ax.set_ylabel("simulations")
    ax.legend(frameon=False, loc="upper right")
    return ax


def correlation_effect(independent: np.ndarray, correlated: np.ndarray, ax=None):
    """Whether modelling correlation actually changes the total's spread."""
    ax = ax or plt.subplots(figsize=(9, 4.5))[1]
    for data, label, colour in (
        (independent, f"independent  (sd {independent.std():.1f})", "#8C8C8C"),
        (correlated, f"correlated   (sd {correlated.std():.1f})", "#4C72B0"),
    ):
        sns.kdeplot(data, ax=ax, label=label, linewidth=2.2, color=colour, fill=True, alpha=0.18)

    pct = 100 * (correlated.std() / independent.std() - 1)
    ax.set_title(f"Correlation widens the total by {pct:+.1f}%")
    ax.set_xlabel("fantasy points")
    ax.legend(frameon=False)
    return ax


def player_distributions(draws: np.ndarray, names: list[str], ax=None):
    """Per-player simulated range, ordered by median — floor plays vs darts."""
    long = pd.DataFrame(draws, columns=names).melt(var_name="player", value_name="points")
    order = long.groupby("player")["points"].median().sort_values(ascending=False).index

    ax = ax or plt.subplots(figsize=(9, 0.55 * len(names) + 1.5))[1]
    sns.violinplot(data=long, y="player", x="points", order=order, ax=ax,
                   inner="quartile", cut=0, linewidth=1, density_norm="width")
    ax.set_title("Each starter's simulated range")
    ax.set_xlabel("fantasy points")
    ax.set_ylabel("")
    return ax


def win_probability_curve(totals: np.ndarray, ax=None):
    """P(win) across the range of opponent totals you might face."""
    grid = np.linspace(np.percentile(totals, 1), np.percentile(totals, 99), 200)
    p = [(totals > g).mean() for g in grid]

    ax = ax or plt.subplots(figsize=(9, 4))[1]
    ax.plot(grid, p, linewidth=2.4, color="#4C72B0")
    ax.axhline(0.5, color="black", linewidth=1, linestyle=":")

    even = float(np.median(totals))
    ax.axvline(even, color=MEDIAN_C, linestyle="--", linewidth=1.5,
               label=f"coin flip at {even:.0f}")
    ax.set_title("Win probability vs the opponent's total")
    ax.set_xlabel("opponent points")
    ax.set_ylabel("P(you win)")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    return ax


def season_wins(win_distribution: np.ndarray, ax=None):
    """Distribution of season wins implied by this roster."""
    n = len(win_distribution) - 1
    ax = ax or plt.subplots(figsize=(9, 4))[1]
    colours = ["#C44E52" if w <= n / 2 else "#55A868" for w in range(n + 1)]
    ax.bar(range(n + 1), win_distribution, color=colours, alpha=0.85)

    exp = float(np.dot(np.arange(n + 1), win_distribution))
    ax.axvline(exp, color=MEDIAN_C, linestyle="--", linewidth=1.8,
               label=f"expected {exp:.1f} wins")
    ax.set_title(f"Season record over {n} weeks  (green = winning record)")
    ax.set_xlabel("wins")
    ax.set_ylabel("probability")
    ax.legend(frameon=False)
    return ax


def correlation_heatmap(corr: np.ndarray, names: list[str], ax=None):
    """The correlation matrix actually used by the simulation."""
    ax = ax or plt.subplots(figsize=(7, 6))[1]
    sns.heatmap(
        pd.DataFrame(corr, index=names, columns=names),
        annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-0.3, vmax=0.3,
        square=True, cbar_kws={"shrink": 0.7}, ax=ax, annot_kws={"size": 8},
    )
    ax.set_title("Measured correlation between starters")
    return ax
