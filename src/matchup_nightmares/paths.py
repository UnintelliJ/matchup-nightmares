"""Single source of truth for where things live on disk."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CONFIG = ROOT / "config"
DATA = ROOT / "data"

RAW = DATA / "raw"
EXTERNAL = DATA / "external"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
PREDICTIONS = DATA / "predictions"

PFF = EXTERNAL / "pff"
CACHE = EXTERNAL / "cache"
NFLVERSE = CACHE / "nflverse"


def pff_dir(report: str, season: int) -> Path:
    """Directory holding one report's weekly exports for one season."""
    return PFF / report / f"season={season}"


def pff_file(report: str, season: int, week: int) -> Path:
    """Canonical location of a single week's PFF export."""
    return pff_dir(report, season) / f"week={week:02d}.csv"


def nflverse_stats_file(season: int) -> Path:
    """Cached weekly player-stats export for one season."""
    return NFLVERSE / f"stats_player_week_{season}.csv"


def ensure_dirs() -> None:
    for p in (RAW, EXTERNAL, INTERIM, PROCESSED, PREDICTIONS, PFF, CACHE, NFLVERSE):
        p.mkdir(parents=True, exist_ok=True)
