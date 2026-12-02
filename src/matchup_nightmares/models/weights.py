"""Training weights that favour recent football over old football.

The league changes: rules, pace, how often teams throw, how a running back is
used. A 2018 player-week is a weaker guide to 2026 than a 2025 one, but it is
not worthless — dropping old seasons outright costs more in sample size than it
gains in relevance, and the residual this model predicts is mostly noise that
needs volume to estimate.

So old rows are *discounted*, not discarded, on an exponential decay with a
half-life measured in seasons: a row one half-life old counts half as much as
a fresh one, two half-lives a quarter, and so on. The half-life is the only
knob, and it is chosen by measurement rather than taste — see
``scripts/tune_recency.py``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Weeks per season, for measuring age in fractional seasons. The exact value
# matters little; it only decides how much a week is worth against a year.
WEEKS_PER_SEASON = 18.0


def season_age(frame: pd.DataFrame, reference: float | None = None) -> np.ndarray:
    """How old each row is, in fractional seasons, relative to the newest row."""
    point = frame["season"].to_numpy(float) + frame["week"].to_numpy(float) / WEEKS_PER_SEASON
    ref = float(point.max()) if reference is None else reference
    return np.maximum(ref - point, 0.0)


def recency(frame: pd.DataFrame, half_life: float | None) -> np.ndarray | None:
    """Exponential decay weights, or None for "weight everything equally".

    ``half_life`` is in seasons. None (or a non-positive value) disables the
    weighting entirely and is the honest default until a measurement says
    otherwise.
    """
    if half_life is None or half_life <= 0:
        return None
    return np.asarray(0.5 ** (season_age(frame) / float(half_life)), dtype=float)
