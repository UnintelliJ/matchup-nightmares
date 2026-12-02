# PFF ingest

Operational notes for the manual PFF export workflow.

---

## 🚩 An unauthenticated session silently returns a different, smaller report

**Cost a 141-file download on 2026-08-10.**

The same URL serves two different reports depending on session state. Rows, path,
and filename are identical — only the columns differ.

| Session | Columns |
|---|---|
| Authenticated PFF premium | **47** |
| **Unauthenticated / free tier** | **15** |

Single-week URLs *do* carry the full 47-column report — verified against
`?week=7`, `?week=7,8`, and `?position=...&week=7&minimum=50p`, all 47. The week
range was never the cause.

The 15-column version is a basic box score. It is missing every column that makes PFF worth having:

```
routes  yprr  route_rate  pass_plays
slot_rate  wide_rate  inline_rate  slot_snaps  wide_snaps  inline_snaps
grades_offense  grades_pass_route  grades_hands_drop  grades_hands_fumble  grades_pass_block
avg_depth_of_target  epa  positive_epa_percent  targeted_qb_rating
contested_targets  contested_receptions  contested_catch_rate
drops  drop_rate  avoided_tackles  yards_after_catch  …
```

What remains — targets, receptions, yards, touchdowns, first downs — **nflverse already provides for free**. A single-week PFF export carries no independent value.

Both headline features of the whole PFF workstream are in the missing set: `routes` (→ TPRR, YPRR) and the slot/wide/inline alignment split.

The loader treats these as two distinct reports so a basic export is recognised and quarantined rather than silently mistaken for the real thing:

```bash
mn pff-reports
#   receiving_summary        47 cols  ✅ full
#   receiving_weekly_basic   15 cols  ⚠ missing routes, yprr, slot_rate, …
```

---

## Which URL params reach the export

```
https://premium.pff.com/nfl/positions/{season}/CUSTOM/{report}?week={n}
```

| Param | Reaches the CSV? | Why |
|---|---|---|
| `season` (path) | ✅ | server-side — determines what is aggregated |
| `week` | ✅ | server-side — verified via `player_game_count` |
| `position` | ❌ | client-side display filter |
| `minimum` | ❌ | client-side display filter |

Exports are therefore always **unfiltered by row**. Filter in the pipeline, not in the browser — which is what we want anyway, since filtering on targets would filter on the outcome and remove the bust cases.

⚠️ **Session state changes the column set** — a separate axis from row filtering,
and why the 141-file batch came back thin. Always validate file one of a batch:

```bash
python scripts/check_pff_export.py ~/Downloads/<file>.csv 1
```

It identifies the schema before checking anything else, and a session can lapse
mid-batch — spot-check every ~20 files.

---

## The basic report is intermittent, not just "logged out"

On 2026-08-14 all 141 weeks (2018–2025, `receiving_summary`) were re-exported and
independently verified: exact 47-column schema, `player_game_count` ≤ 1, 33,791
rows in total. During that run one week came back as the 15-column basic report
on a session that returned 47 columns before and after it. So "check you're
logged in" is necessary but not sufficient: every file needs the schema check,
not just the first of a batch. `scripts/file_pff_downloads.py` runs it on every
file before filing it.

---

## There is no week column

A weeks-1-4 export and a full-season export have byte-identical headers. Nothing inside a file records which range produced it.

Consequences:

1. The week range comes from the **file path** (`season=2025/week=07.csv`) and is validated on load.
2. `player_game_count` is the only in-file evidence: a single-week export must have `max(player_game_count) == 1`. Enforced in `ingest/pff.py::_validate_week_span`.
3. ⛔ **A full-season export can never be used for features** — it is a season-long aggregate, so using it to predict any week within that season is textbook leakage. EDA only.

## Traded players are misattributed in multi-week exports

`team_name` reflects a player's *final* team for the range, so a mid-season trade attributes part of the production to the wrong team. Use nflverse for team attribution, never PFF.

---

## Filing downloads

```bash
python scripts/file_pff_downloads.py ~/Downloads            # dry run
python scripts/file_pff_downloads.py ~/Downloads --apply    # move
python scripts/file_pff_downloads.py ~/Downloads --apply --copy
```

The filename parser is deliberately permissive (`_w7`, `_wk7`, `2018wk1`, no separators) because a manual download session produces inconsistent names. Every file is schema-identified and week-span-checked **before** filing — provenance is captured at arrival, since the file itself carries none.

## Joining to nflverse

`player_id` is PFF's own ID. The DynastyProcess crosswalk maps it to `gsis_id`:

```
https://raw.githubusercontent.com/dynastyprocess/data/master/files/db_playerids.csv
```

Verified 478/478 skill-position players on the 2025 export. Deterministic join, no fuzzy matching. `clean/ids.py` caches the crosswalk and enforces a 98% coverage floor — unmatched rows are returned for inspection, never dropped.

## Licence

Personal use only. **Never commit PFF CSVs, including as test fixtures.** `data/` is gitignored; fixtures in `tests/` are synthetic frames matching the real schemas.
