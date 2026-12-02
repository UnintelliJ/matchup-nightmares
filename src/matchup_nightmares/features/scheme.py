"""Player-vs-coverage matchup — measured, and it does not work.

⛔ NOT IN THE DEFAULT FEATURE SET. Kept because the finding is worth keeping,
and because the ingest is reusable if a better formulation turns up.

Tested three ways on 2018-2023 -> 2024-2025, against a core GBM at MAE 3.7983:

1. **Player zone-vs-man edge x opponent zone rate** — 3.7863, apparently +0.012.
   But shuffling which opponent each row faced, which destroys the matchup while
   leaving player identity intact, still scored 3.7906. Two thirds of the gain
   survives destroying the thing the feature is supposed to measure, so it was
   mostly giving the tree extra splitting material, not matchup signal.

2. **Finer coverage types** (COVER_2, Tampa 2, etc). Not attempted after
   measuring the samples: the median player sees **4 targets per season against
   a given coverage type**, and 2 against 2_MAN. Only 7.4% of
   (player, season, coverage) cells reach 20 targets. No amount of modelling
   rescues an efficiency estimate built on four throws.

3. **Alignment instead of player split** — PFF ``slot_rate`` (large, reliable
   sample) x opponent zone rate, on the theory that slot receivers see more
   zone. Scored 3.8022, slightly *worse* than core.

The underlying problem is sample size meeting noise. After honest shrinkage the
interaction term has standard deviation 0.018 PPR, against a residual standard
deviation of 6.25 — three orders of magnitude apart. Roughly a third of that
residual is touchdown variance no coverage feature can address.

What follows is the implementation of (1), retained intact.

---

Original design notes:

The idea: some receivers genuinely beat zone (find soft spots, work the middle)
and others beat man (win one-on-one, separate deep). If a player's edge can be
measured, and the upcoming defence's zone rate is known, the product is a real
matchup signal.

The reason this usually fails is sample size. A receiver might see 40 zone
targets across a season; the difference between his zone and man PPR-per-target
over that sample is mostly noise, and a model handed the raw split will happily
fit it. So the observed edge is shrunk towards zero by

    shrunk = observed * n / (n + k)

with ``k`` in units of targets. A player with k targets of evidence gets half
his observed edge; a player with 10 gets a sixth of it. This is the standard
empirical-Bayes/James-Stein form, and the choice to shrink towards *zero*
(rather than a position mean) encodes the honest prior: absent evidence, assume
a player has no special scheme skill.

Everything is trailing. A player's edge is computed from weeks before the one
being predicted, and the opponent's zone rate likewise — a defence's
season-long tendency includes the game being forecast.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SCHEME_FEATURES = [
    "opp_zone_rate",
    "player_zone_edge",
    "scheme_matchup",
]

# Targets of prior weight. 60 is deliberately heavy — roughly a full season of
# one-scheme volume — because the failure mode here is over-trusting a split,
# not under-trusting it.
SHRINKAGE_K = 60.0


def _trailing_sum(df: pd.DataFrame, group: list[str], cols: list[str]) -> pd.DataFrame:
    """Cumulative sums strictly before the current row, within each group."""
    df = df.sort_values([*group, "_period"]).reset_index(drop=True)
    g = df.groupby(group, sort=False)
    for c in cols:
        df[f"cum_{c}"] = g[c].cumsum() - df[c]
    return df


def build_player_scheme_edge(
    targeted: pd.DataFrame, k: float = SHRINKAGE_K
) -> pd.DataFrame:
    """Per (player, season, week): shrunk zone-vs-man edge in PPR per target.

    Positive means the player has been better against zone than against man.
    """
    df = targeted.copy()
    df["_period"] = df["season"] * 100 + df["week"]

    # Collapse to player-week totals split by scheme before accumulating.
    weekly = (
        df.groupby(["gsis_id", "season", "week", "_period", "is_zone"], as_index=False)
        .agg(ppr=("ppr", "sum"), tgt=("ppr", "size"))
    )
    wide = (
        weekly.pivot_table(
            index=["gsis_id", "season", "week", "_period"],
            columns="is_zone",
            values=["ppr", "tgt"],
            fill_value=0.0,
        )
        .reset_index()
    )
    wide.columns = [
        c[0] if not isinstance(c, tuple) or c[1] == "" else f"{c[0]}_{'zone' if c[1] == 1 else 'man'}"
        for c in wide.columns
    ]
    for col in ("ppr_zone", "ppr_man", "tgt_zone", "tgt_man"):
        if col not in wide:
            wide[col] = 0.0

    wide = _trailing_sum(
        wide, ["gsis_id"], ["ppr_zone", "ppr_man", "tgt_zone", "tgt_man"]
    )

    zone_rate = wide["cum_ppr_zone"] / wide["cum_tgt_zone"].replace(0, np.nan)
    man_rate = wide["cum_ppr_man"] / wide["cum_tgt_man"].replace(0, np.nan)
    observed = (zone_rate - man_rate).fillna(0.0)

    # Effective sample is the smaller arm: 200 zone targets and 3 man targets
    # is not 203 targets of evidence about the difference.
    n_eff = np.minimum(wide["cum_tgt_zone"], wide["cum_tgt_man"])
    wide["player_zone_edge"] = observed * (n_eff / (n_eff + k))

    return wide[["gsis_id", "season", "week", "player_zone_edge"]]


def build_opponent_zone_rate(rates: pd.DataFrame, window: int = 6) -> pd.DataFrame:
    """Trailing zone rate per defence, excluding the current week."""
    df = rates.copy()
    df["_period"] = df["season"] * 100 + df["week"]
    df = df.sort_values(["defense_team", "_period"]).reset_index(drop=True)

    shifted = df.groupby("defense_team", sort=False)["zone_rate"].shift(1)
    df["opp_zone_rate"] = (
        shifted.groupby(df["defense_team"], sort=False)
        .rolling(window=window, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )
    return df[["defense_team", "season", "week", "opp_zone_rate"]]


def attach_scheme(
    stats: pd.DataFrame,
    targeted: pd.DataFrame,
    rates: pd.DataFrame,
    k: float = SHRINKAGE_K,
    window: int = 6,
) -> pd.DataFrame:
    """Join scheme edge, opponent tendency, and their interaction."""
    edge = build_player_scheme_edge(targeted, k=k)
    opp = build_opponent_zone_rate(rates, window=window)

    before = len(stats)
    out = stats.merge(edge, on=["gsis_id", "season", "week"], how="left")
    out = out.merge(
        opp,
        left_on=["opponent_team", "season", "week"],
        right_on=["defense_team", "season", "week"],
        how="left",
    ).drop(columns=["defense_team"])
    if len(out) != before:
        raise ValueError(f"scheme join changed row count {before} -> {len(out)}")

    out["player_zone_edge"] = out["player_zone_edge"].fillna(0.0)
    league_zone = out["opp_zone_rate"].mean()
    out["opp_zone_rate"] = out["opp_zone_rate"].fillna(league_zone)

    # The actual matchup term: a zone-beater facing a zone-heavy defence is
    # positive; the same player facing a man-heavy defence is negative.
    out["scheme_matchup"] = out["player_zone_edge"] * (out["opp_zone_rate"] - league_zone)
    return out
