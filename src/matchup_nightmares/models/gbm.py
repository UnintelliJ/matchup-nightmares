"""LightGBM on the same features as the linear model.

Parameters are deliberately modest and untuned. This pass is asking whether a
non-linear model finds structure the linear one misses, not how well a tuned
GBM can do — tuning against the 2021 test set would invalidate it as a test set.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from matchup_nightmares.models import _pipeline

NAME = "gbm"


def fit(X: pd.DataFrame, y: pd.Series, sample_weight: np.ndarray | None = None):
    model = _pipeline.build(
        LGBMRegressor(
            # Train the loss we actually score. LightGBM defaults to squared
            # error, but the backtest reports MAE, and that mismatch was worth
            # more than every context feature combined: on 2018-2023 -> 2024-25,
            # l2 gives MAE 4.0016 and mae gives 3.7983.
            #
            # It is a genuine trade, not a free win — the same switch moves RMSE
            # the other way (5.6899 -> 5.7845). L1 tolerates a few large misses
            # to be closer more often, which is the right call for ranking a
            # lineup and the wrong one if a single blow-up week is what hurts.
            objective="mae",
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=40,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=0,
            verbose=-1,
        ),
        X,
    )
    model.fit(X, y, est__sample_weight=sample_weight)
    return model


def predict(model, X: pd.DataFrame) -> np.ndarray:
    return model.predict(X)
