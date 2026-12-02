"""Which feature groups actually pay for themselves.

Two views, because either alone misleads:

*Leave-one-out* asks what breaks if a group is removed. A group can look
worthless here purely because another group carries the same information.

*Core-plus-one* asks what a group is worth on its own. A group can look strong
here and still be redundant once everything else is present.

A group that is weak in both is genuinely not earning its place, and the honest
move is to say so rather than keep it because it was effort to build.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from matchup_nightmares.backtest import splits


def _mae(model, train, test, cols, target="y"):
    fitted = model.fit(train[cols], train[target])
    pred = test["house_line"].to_numpy() + model.predict(fitted, test[cols])
    return float(np.mean(np.abs(pred - test["fantasy_points_ppr"].to_numpy())))


def run_ablation(
    df: pd.DataFrame,
    train_seasons: list[int],
    test_seasons: list[int],
    feature_columns: list[str],
    groups: dict[str, list[str]],
    core: list[str],
    models: list,
) -> pd.DataFrame:
    """Per-group leave-one-out and core-plus-one MAE for each model."""
    train, test = splits.season_split(df, train_seasons, test_seasons)

    naive_mae = float(
        np.mean(np.abs(test["house_line"].to_numpy() - test["fantasy_points_ppr"].to_numpy()))
    )

    rows = [{"variant": "naive", "group": "-", "model": "naive", "mae": naive_mae, "delta_vs_full": np.nan}]

    full = {m.NAME: _mae(m, train, test, feature_columns) for m in models}
    for name, val in full.items():
        rows.append({"variant": "all_features", "group": "-", "model": name, "mae": val, "delta_vs_full": 0.0})

    for name, val in {m.NAME: _mae(m, train, test, core) for m in models}.items():
        rows.append({"variant": "core_only", "group": "-", "model": name, "mae": val,
                     "delta_vs_full": val - full[name]})

    for group, cols in groups.items():
        rest = [c for c in feature_columns if c not in cols]
        for m in models:
            val = _mae(m, train, test, rest)
            rows.append({"variant": "leave_one_out", "group": group, "model": m.NAME,
                         "mae": val, "delta_vs_full": val - full[m.NAME]})

    for group, cols in groups.items():
        for m in models:
            val = _mae(m, train, test, core + cols)
            rows.append({"variant": "core_plus_one", "group": group, "model": m.NAME,
                         "mae": val, "delta_vs_full": val - full[m.NAME]})

    return pd.DataFrame(rows)
