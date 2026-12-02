#!/usr/bin/env python3
"""Verify a PFF export is the report you think it is, BEFORE bulk downloading.

    python scripts/check_pff_export.py ~/Downloads/receiving_summary_2025_w7.csv

Checks, in order of what has actually gone wrong:

1. **Which report is this?** The single-week view served to an unauthenticated
   session returns a 15-column box score, not the 47-column premium report.
   Both have the same filename and the same rows — only the columns differ.
   This cost a 141-file download on 2026-08-10.
2. **Does the week range match?** The CSVs carry no week column, so
   ``player_game_count`` is the only in-file evidence of what produced them.

Run this on the FIRST file of any batch. It takes one second and guards hours.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from matchup_nightmares.ingest.pff import (  # noqa: E402
    PFF_SCHEMAS,
    SKILL_POSITIONS,
    headline_columns,
    identify_schema,
)

SKILL_RAW = SKILL_POSITIONS | {"HB"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv_path", type=Path)
    ap.add_argument("weeks", nargs="?", type=int, default=1,
                    help="how many weeks the export should span (default 1)")
    args = ap.parse_args()

    rows = list(csv.DictReader(args.csv_path.open()))
    if not rows:
        print("❌ FAIL — file is empty")
        return 1
    header = list(rows[0].keys())

    print(f"file    : {args.csv_path.name}")
    print(f"rows    : {len(rows)}")
    print(f"columns : {len(header)}")

    # --- 1. schema ----------------------------------------------------------
    report = identify_schema(header)
    if report is None:
        known = {n: len(c) for n, c in PFF_SCHEMAS.items()}
        print(f"\n❌ FAIL — unrecognised schema. Known reports: {known}")
        full = set(PFF_SCHEMAS["receiving_summary"])
        missing = sorted(full - set(header))
        if missing:
            print(f"   missing vs receiving_summary ({len(missing)}): {', '.join(missing[:12])}…")
        return 1

    print(f"report  : {report}")
    absent = sorted(headline_columns(report) - set(header))
    if absent:
        print(f"\n❌ FAIL — this is the BASIC report, not the premium one.")
        print(f"   Missing headline columns: {', '.join(absent)}")
        print("   Everything it does contain is already free from nflverse.")
        print("\n   Almost certainly an unauthenticated session: check you are")
        print("   logged in to PFF premium *in the same browser* you're opening")
        print("   the download links from. Re-download after fixing.")
        return 1

    # --- 2. week span -------------------------------------------------------
    counts = [int(r["player_game_count"]) for r in rows]
    observed = max(counts)
    print(f"max game count : {observed} (expected ≤ {args.weeks})")
    if observed > args.weeks:
        print(f"\n❌ FAIL — export spans up to {observed} games but the label implies "
              f"{args.weeks}. Wrong week filter, or a misfiled download.")
        return 1

    # --- 3. content sanity --------------------------------------------------
    skill = [r for r in rows if r["position"] in SKILL_RAW]
    routes = sorted(int(r["routes"]) for r in skill)
    print(f"skill rows     : {len(skill)}")
    print(f"positions      : {dict(Counter(r['position'] for r in rows).most_common())}")
    if routes:
        print(f"routes         : min={routes[0]} median={routes[len(routes)//2]} max={routes[-1]}")

    print("\n✅ PASS — full premium report, correct week span. Safe to bulk download.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
