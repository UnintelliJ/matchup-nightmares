"""Ridge regression on trailing usage.

Ridge rather than plain least squares because the trailing features are highly
collinear by construction — targets, receptions and routes all move together
for the same player.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from matchup_nightmares.models import _pipeline

NAME = "linear"


def fit(X: pd.DataFrame, y: pd.Series, sample_weight: np.ndarray | None = None):
    model = _pipeline.build(Ridge(alpha=1.0), X)
    model.fit(X, y, est__sample_weight=sample_weight)
    return model


def predict(model, X: pd.DataFrame) -> np.ndarray:
    return model.predict(X)
