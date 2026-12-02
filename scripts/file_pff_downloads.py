#!/usr/bin/env python3
"""File PFF exports from a download folder into the canonical data layout.

    ~/Downloads/receiving_summary_2023_w7.csv
      -> data/external/pff/receiving_summary/season=2023/week=07.csv

Filenames from a manual download session are inconsistent (``_w7``, ``_wk7``,
``2018wk1``, no separators at all), so the season/week parser is deliberately
permissive. Every file is schema-validated and week-span-checked BEFORE it is
filed — a mislabelled export is caught here rather than corrupting the feature
store later, which matters because the CSVs carry no week column of their own.

Usage:
    python scripts/file_pff_downloads.py ~/Downloads --report receiving_summary
    python scripts/file_pff_downloads.py ~/Downloads --apply      # actually move

An existing file is never replaced unless ``--overwrite`` is given: the week is
parsed from a filename, and a stale or mislabelled download silently replacing
a good export is exactly the failure this whole pipeline is built to prevent.
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from matchup_nightmares import paths  # noqa: E402
from matchup_nightmares.ingest.pff import (  # noqa: E402
    PFF_SCHEMAS,
    headline_columns,
    identify_schema,
    weeks_in_season,
)

# Season is a 4-digit year 2000-2099; week is 1-18 preceded by w/wk and
# optionally an underscore or hyphen. Tolerates the separator-free variants.
SEASON_RE = re.compile(r"(20\d{2})")
WEEK_RE = re.compile(r"[_\-]?wk?[_\-]?(\d{1,2})(?!\d)", re.IGNORECASE)


def parse_name(name: str) -> tuple[int, int] | None:
    """Extract (season, week) from a filename, or None if not a weekly export."""
    stem = Path(name).stem

    seasons = SEASON_RE.findall(stem)
    if len(seasons) != 1:
        return None
    season = int(seasons[0])

    # Strip the season before hunting for the week, so "2018wk1" doesn't let
    # the year's digits leak into the week match.
    rest = stem.replace(seasons[0], "|", 1)
    weeks = WEEK_RE.findall(rest)
    if len(weeks) != 1:
        return None
    week = int(weeks[0])

    if not (1 <= week <= weeks_in_season(season)):
        return None
    return season, week


def inspect(path: Path) -> tuple[int, int, list[str]]:
    """Return (rows, max_player_game_count, header) without pandas."""
    with path.open(newline="") as fh:
        rdr = csv.DictReader(fh)
        header = list(rdr.fieldnames or [])
        counts = [int(r["player_game_count"]) for r in rdr] if "player_game_count" in header else []
    return len(counts), (max(counts) if counts else 0), header


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path, help="folder holding the downloaded CSVs")
    ap.add_argument("--match", default="receiving", help="filename substring to consider")
    ap.add_argument("--apply", action="store_true", help="move files (default is a dry run)")
    ap.add_argument("--copy", action="store_true", help="copy instead of move")
    ap.add_argument("--overwrite", action="store_true",
                    help="replace a week that is already filed (default: skip it)")
    args = ap.parse_args()

    candidates = sorted(p for p in args.src.glob("*.csv") if args.match in p.name.lower())

    filed: list[tuple[Path, Path, str]] = []
    skipped: list[tuple[Path, str]] = []
    by_report: Counter[str] = Counter()

    for path in candidates:
        parsed = parse_name(path.name)
        if parsed is None:
            skipped.append((path, "no single (season, week) in filename"))
            continue
        season, week = parsed

        try:
            rows, max_gc, header = inspect(path)
        except Exception as exc:  # malformed CSV
            skipped.append((path, f"unreadable: {exc}"))
            continue

        report = identify_schema(header)
        if report is None:
            skipped.append((path, f"unrecognised schema ({len(header)} cols)"))
            continue

        if max_gc > 1:
            skipped.append((path, f"not a single week: player_game_count reaches {max_gc}"))
            continue
        if rows == 0:
            skipped.append((path, "empty"))
            continue

        dest = paths.pff_file(report, season, week)
        if dest.exists() and not args.overwrite:
            skipped.append((path, f"{season} week {week} is already filed — --overwrite to replace"))
            continue
        by_report[report] += 1
        filed.append((path, dest, report))

    # Report
    print(f"source     : {args.src}")
    print(f"candidates : {len(candidates)}")
    print(f"to file    : {len(filed)}")
    print(f"skipped    : {len(skipped)}")
    print("\n--- by report ---")
    for report, n in by_report.most_common():
        missing = sorted(headline_columns(report) - set(PFF_SCHEMAS[report]))
        note = f"  ⚠ MISSING HEADLINE COLS: {', '.join(missing)}" if missing else "  ✅ full"
        print(f"  {report:26s} {n:4d} files{note}")

    if skipped:
        print("\n--- skipped ---")
        for path, why in skipped:
            print(f"  {path.name:46s} {why}")

    if not args.apply:
        print("\nDRY RUN — nothing moved. Re-run with --apply to file these.")
        if filed:
            print("\n--- would file (first 5) ---")
            for src, dest, _r in filed[:5]:
                print(f"  {src.name:46s} -> {dest.relative_to(paths.ROOT)}")
        return 0

    print()
    for src, dest, _report in filed:
        dest.parent.mkdir(parents=True, exist_ok=True)
        replacing = " (REPLACED existing)" if dest.exists() else ""
        if args.copy:
            shutil.copy2(src, dest)
        else:
            shutil.move(str(src), str(dest))
        print(f"  {src.name:46s} -> {dest.relative_to(paths.ROOT)}{replacing}")
    print(f"\n{'Copied' if args.copy else 'Moved'} {len(filed)} files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
