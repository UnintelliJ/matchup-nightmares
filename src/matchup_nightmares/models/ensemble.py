"""Put every model on the same footing so they can actually be compared.

The models produce different *kinds* of output, which makes a naive comparison
meaningless:

``naive``     the house line — a point estimate with no model at all
``linear``    a point estimate
``gbm``       a point estimate
``quantile``  a full conditional distribution

Ranking these by MAE compares like with like, but asking "which gives the better
floor" does not: three of them have no floor. So a point model is given a
predictive distribution by **bootstrapping its own training residuals** — draw
an actual mistake it made historically and add it to the prediction. That is a
legitimate empirical predictive distribution, and it is the honest counterpart
to what the quantile model does natively.

The comparison this enables is the one worth making. The bootstrap gives every
player the *same* spread, because it knows only how wrong the model was on
average. The quantile model gives each player his *own* spread, because it
fitted one. If conditional spread is worth having, it shows up here: the
quantile lineup should have a materially different floor from the bootstrap
ones even when the medians agree.

⚠️ Bootstrapped residuals are drawn independently per player, so a lineup total
built from them understates correlation. That matters little in practice — the
measured effect of correlation on a 7-player total is +2-3% of standard
deviation — but it means the quantile path is the one to trust for a total.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from matchup_nightmares.models import gbm, linear, quantile, simulate


@dataclass(frozen=True)
class FittedModel:
    """A model plus whatever it needs to produce a distribution."""

    name: str
    kind: str  # "point" or "quantile"
    fitted: object
    residuals: np.ndarray | None = None  # training residuals, for point models

    @property
    def gives_native_distribution(self) -> bool:
        return self.kind == "quantile"


POINT_MODELS = {"linear": linear, "gbm": gbm}


def fit_all(
    train: pd.DataFrame,
    feature_columns: list[str],
    target: str = "y",
) -> dict[str, FittedModel]:
    """Fit every model, keeping training residuals for the point ones."""
    out: dict[str, FittedModel] = {}

    for name, module in POINT_MODELS.items():
        fitted = module.fit(train[feature_columns], train[target])
        resid = train[target].to_numpy() - module.predict(fitted, train[feature_columns])
        out[name] = FittedModel(name, "point", fitted, residuals=resid)

    out["quantile"] = FittedModel(
        "quantile", "quantile", quantile.fit(train[feature_columns], train[target])
    )
    return out


def predict_points(
    model: FittedModel, features: pd.DataFrame, house_line: np.ndarray
) -> np.ndarray:
    """Central projection, whatever the model's shape."""
    if model.kind == "quantile":
        q = quantile.predict(model.fitted, features)
        return house_line + q["q50"].to_numpy()
    module = POINT_MODELS[model.name]
    return house_line + module.predict(model.fitted, features)


def simulate_players(
    model: FittedModel,
    features: pd.DataFrame,
    house_line: np.ndarray,
    players: pd.DataFrame,
    n_sims: int = 10_000,
    seed: int = 0,
) -> np.ndarray:
    """Simulated points per player, shape (n_sims, n_players).

    Quantile models sample their own fitted curves through the correlation
    copula. Point models get bootstrapped residuals — the same empirical spread
    for everyone, which is precisely the limitation being illustrated.
    """
    if model.kind == "quantile":
        q = quantile.predict(model.fitted, features)
        return simulate.sample_players(q, house_line, players, n_sims=n_sims, seed=seed)

    centre = predict_points(model, features, house_line)
    if model.residuals is None or len(model.residuals) == 0:
        raise ValueError(f"{model.name} has no residuals to bootstrap")

    rng = np.random.default_rng(seed)
    draws = rng.choice(model.residuals, size=(n_sims, len(centre)), replace=True)
    return centre[None, :] + draws


def compare_models(
    models: dict[str, FittedModel],
    features: pd.DataFrame,
    house_line: np.ndarray,
    players: pd.DataFrame,
    chosen: list[str],
    opponent_totals: np.ndarray | None = None,
    n_sims: int = 10_000,
) -> pd.DataFrame:
    """One row per model: what it says this lineup will score.

    Also reports each model's spread so the difference between a *fitted*
    conditional spread and a *constant* bootstrapped one is visible rather
    than buried.
    """
    mask = players["gsis_id"].isin(chosen).to_numpy()
    rows = []
    for i, (name, model) in enumerate(models.items()):
        draws = simulate_players(
            model, features[mask], house_line[mask], players[mask],
            n_sims=n_sims, seed=i,
        )
        totals = draws.sum(axis=1)
        row = {
            "model": name,
            "kind": "fitted distribution" if model.gives_native_distribution
                    else "bootstrapped residuals",
            "mean": float(totals.mean()),
            "median": float(np.median(totals)),
            "floor_p10": float(np.percentile(totals, 10)),
            "ceiling_p90": float(np.percentile(totals, 90)),
            "std": float(totals.std()),
        }
        if opponent_totals is not None:
            n = min(len(totals), len(opponent_totals))
            row["p_win"] = float((totals[:n] > opponent_totals[:n]).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def model_lineups(
    models: dict[str, FittedModel],
    features: pd.DataFrame,
    house_line: np.ndarray,
    players: pd.DataFrame,
    spec,
) -> pd.DataFrame:
    """Which lineup each model would actually set, and where they disagree.

    Disagreement is the interesting column. Where every model starts the same
    seven players the decision is not close; where they split, it is.
    """
    from matchup_nightmares.backtest.lineup import best_lineup

    picks = {}
    for name, model in models.items():
        scored = players.assign(_v=predict_points(model, features, house_line))
        ids, _ = best_lineup(scored, spec, "_v")
        picks[name] = set(ids)

    names = players.set_index("gsis_id")["player_display_name"].to_dict()
    everyone = sorted({g for ids in picks.values() for g in ids})
    rows = []
    for gid in everyone:
        started_by = [m for m, ids in picks.items() if gid in ids]
        rows.append(
            {
                "player": names.get(gid, gid),
                "position": players.loc[players.gsis_id == gid, "position"].iloc[0],
                "started_by": ", ".join(started_by),
                "unanimous": len(started_by) == len(picks),
            }
        )
    return pd.DataFrame(rows).sort_values(["unanimous", "player"])
