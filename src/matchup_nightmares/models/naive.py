"""The baseline: predict no deviation from the house line.

Residual zero means the final prediction is the house line untouched. Every
other model has to beat this to have earned its complexity — if a trailing
3-game average is as good as a fitted model, that is the result.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NAME = "naive"


def fit(X: pd.DataFrame, y: pd.Series) -> None:
    """Stateless — there is nothing to learn."""


def predict(model: None, X: pd.DataFrame) -> np.ndarray:
    return np.zeros(len(X), dtype=float)
