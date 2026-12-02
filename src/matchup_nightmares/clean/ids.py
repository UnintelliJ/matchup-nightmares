"""Player identity resolution.

``gsis_id`` is canonical. Everything else resolves to it.

The DynastyProcess crosswalk carries ``pff_id`` alongside ``gsis_id`` and
``pfr_id``, which makes the PFF join deterministic — no fuzzy name matching.
Verified 2026-08-09: 478/478 skill-position players in the 2025 receiving
export resolved cleanly.

Unmatched rows are counted and reported, never silently dropped. A join that
quietly loses 12% of players will not announce itself, and every downstream
number would be wrong in a way that looks plausible.
"""

from __future__ import annotations

import httpx
import pandas as pd

from matchup_nightmares import paths

CROSSWALK_URL = (
    "https://raw.githubusercontent.com/dynastyprocess/data/master/files/db_playerids.csv"
)
CROSSWALK_CACHE = paths.CACHE / "db_playerids.csv"

# Below this, the build fails rather than proceeding on a broken join.
COVERAGE_FLOOR = 0.98


class IDCoverageError(Exception):
    """Raised when a join falls below the acceptable coverage floor."""


def load_crosswalk(refresh: bool = False) -> pd.DataFrame:
    """Fetch (and cache) the DynastyProcess player ID crosswalk."""
    if refresh or not CROSSWALK_CACHE.exists():
        CROSSWALK_CACHE.parent.mkdir(parents=True, exist_ok=True)
        resp = httpx.get(CROSSWALK_URL, timeout=60, follow_redirects=True)
        resp.raise_for_status()
        CROSSWALK_CACHE.write_bytes(resp.content)
    return pd.read_csv(CROSSWALK_CACHE, dtype=str, low_memory=False)


def pff_to_gsis(refresh: bool = False) -> pd.DataFrame:
    """Two-column map: pff_id -> gsis_id, deduplicated."""
    xw = load_crosswalk(refresh=refresh)
    out = (
        xw.loc[xw["pff_id"].notna() & xw["gsis_id"].notna(), ["pff_id", "gsis_id", "name"]]
        .drop_duplicates(subset="pff_id")
        .reset_index(drop=True)
    )
    out["pff_id"] = out["pff_id"].str.strip()
    return out


def attach_gsis(
    df: pd.DataFrame,
    pff_id_col: str = "player_id",
    floor: float = COVERAGE_FLOOR,
    raise_below_floor: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach ``gsis_id`` to a PFF frame.

    Returns ``(joined, unmatched)``. Unmatched rows are returned rather than
    dropped so the caller can inspect them; coverage below ``floor`` raises.
    """
    xw = pff_to_gsis()
    keys = df[pff_id_col].astype(str).str.strip()
    joined = df.assign(**{pff_id_col: keys}).merge(
        xw.rename(columns={"pff_id": pff_id_col}).drop(columns=["name"]),
        on=pff_id_col,
        how="left",
    )

    unmatched = joined[joined["gsis_id"].isna()]
    coverage = 1.0 - (len(unmatched) / len(joined)) if len(joined) else 1.0

    if raise_below_floor and coverage < floor:
        sample = unmatched.head(10)[["player", "position", "team_name", pff_id_col]]
        raise IDCoverageError(
            f"pff_id -> gsis_id coverage {coverage:.1%} is below the {floor:.0%} floor "
            f"({len(unmatched)} of {len(joined)} rows unmatched).\n{sample.to_string(index=False)}"
        )
    return joined, unmatched
