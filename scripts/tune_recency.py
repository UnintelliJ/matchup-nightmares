"""Choose the recency half-life by measurement, then confirm it once.

Weighting recent seasons more heavily is a knob, and a knob tuned on the same
seasons used to report a result is not a result. So the sweep runs on a
*validation* split (train 2018-2021, score 2022-2023) and only the winner is
run against 2024-2025 — once.

    uv run python scripts/tune_recency.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from matchup_nightmares.features.base import FEATURE_COLUMNS, assemble_player_week
from matchup_nightmares.models import quantile, weights

HALF_LIVES: list[float | None] = [None, 8, 6, 4, 3, 2, 1.5, 1]


def score(model, rows: pd.DataFrame) -> dict:
    q = quantile.predict(model, rows[FEATURE_COLUMNS])
    su = quantile.summarise(q, rows["house_line"].to_numpy())
    actual = rows["fantasy_points_ppr"].to_numpy(float)
    lo, hi, med = su.floor_p10.to_numpy(), su.ceiling_p90.to_numpy(), su.proj_points.to_numpy()
    ok = ~np.isnan(actual)
    return {
        "n": int(ok.sum()),
        "mae": float(np.abs(actual - med)[ok].mean()),
        "bias": float((actual - med)[ok].mean()),
        "inside80": float(((actual >= lo) & (actual <= hi))[ok].mean()),
        "below_p10": float((actual < lo)[ok].mean()),
    }


def run(df: pd.DataFrame, train_seasons: range, test_seasons: list[int], label: str,
        half_lives: list[float | None]) -> pd.DataFrame:
    tr = df[df["season"].isin(train_seasons)]
    te = df[df["season"].isin(test_seasons)]
    print(f"\n{label}: train {min(train_seasons)}-{max(train_seasons)} "
          f"({len(tr):,} rows) -> test {test_seasons} ({len(te):,} rows)", flush=True)

    rows = []
    for hl in half_lives:
        w = weights.recency(tr, hl)
        model = quantile.fit(tr[FEATURE_COLUMNS], tr["y"], sample_weight=w)
        r = score(model, te)
        r["half_life"] = "none" if hl is None else hl
        # How much of the sample the weighting effectively keeps.
        r["effective_n"] = int(w.sum() ** 2 / (w ** 2).sum()) if w is not None else len(tr)
        rows.append(r)
        print(f"  half-life {r['half_life']!s:>4}  MAE {r['mae']:.4f}  "
              f"bias {r['bias']:+.3f}  inside80 {r['inside80']:.3f}  "
              f"below_p10 {r['below_p10']:.3f}  effective rows {r['effective_n']:,}", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    df = assemble_player_week(list(range(2018, 2026)))

    dev = run(df, range(2018, 2022), [2022, 2023], "VALIDATION", HALF_LIVES)
    best = dev.loc[dev["mae"].idxmin(), "half_life"]
    naive_mae = dev.loc[dev["half_life"] == "none", "mae"].iloc[0]
    print(f"\nbest on validation: half-life {best}  "
          f"({naive_mae - dev['mae'].min():+.4f} MAE vs unweighted)")

    chosen = None if best == "none" else float(best)
    print("\nconfirming on the held-out seasons — unweighted vs the chosen half-life only")
    run(df, range(2018, 2024), [2024, 2025], "TEST", [None, chosen])


if __name__ == "__main__":
    main()
