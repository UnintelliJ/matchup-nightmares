"""Shared preprocessing, so linear and gbm see byte-identical inputs.

Imputation lives inside the pipeline rather than in feature construction. That
is a leakage decision, not a style one: fitted on the training split only, the
imputer's medians cannot carry information from the test seasons back into
training. Filling with 0 during feature building would be both leaky-adjacent
and wrong — a missing trailing yprr means "unknown", not "gained nothing".
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

CATEGORICAL = ["position"]


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric = [c for c in X.columns if c not in CATEGORICAL]
    return ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), CATEGORICAL),
            # add_indicator keeps "this was missing" as its own signal rather
            # than letting the median silently stand in for it.
            ("num", SimpleImputer(strategy="median", add_indicator=True), numeric),
        ],
        remainder="drop",
    )


def build(estimator, X: pd.DataFrame) -> Pipeline:
    return Pipeline([("prep", build_preprocessor(X)), ("est", estimator)])
