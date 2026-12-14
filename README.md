# Matchup Nightmares

Predict which NFL skill players will **boom** or **bust** in a given week — measured against a baseline line for their fantasy points, not against their raw point total. The baseline is a self-built "house line" (a trailing-form estimate); a real market line is a planned swap, not built yet.

![Eight NFL players in 2026 week 6, each with the model's 10th to 90th percentile range, its projection and the actual score; six scores landed inside the range and two missed](docs/images/ranges-week6.gif)

Week 6 shows the two highest projections at each position. The 78% is the share of 2,082 player-weeks (2026 weeks 1–6) whose actual score landed inside the range. These are the author's local results, replayed after the games; they need PFF exports that are not in this repo, so they cannot be reproduced from a clone.

Where to look first:

- `src/matchup_nightmares/features/base.py`: `DataContext`, an as-of view whose only accessor, `as_of(season, week)`, returns rows strictly before that kickoff. It backs the rookie-fallback median; the trailing features get the same guarantee from `shift(1)` then `rolling`.
- `tests/test_leakage.py`: poisoned-future, scrambled-order and as-of tests. They decide whether any result is real.
- `src/matchup_nightmares/ingest/pff.py`: schema identification and week-span checks for exports that carry no week column.
- `src/matchup_nightmares/models/quantile.py`: the conditional-quantile model that boom and bust probabilities are read from.

---

## The core idea

The model does not predict fantasy points. It predicts the **residual** between a player's actual output and an existing projection:

```
y = actual_fantasy_points − line
```

Phase 1 uses a self-built "house line"; Phase 2 swaps in a real market line (not built yet). Because the target is a residual from the start, that swap changes one column rather than the architecture.

The terminal model predicts **conditional quantiles**, not a point estimate — boom/bust is a question about the tails of a distribution, and a point estimate has no tails. `P(over)`, boom probability, and bust probability are all read off the same fitted object.

---

## Setup

```bash
uv venv --python 3.12 && uv pip install -e ".[dev]"
```

LightGBM needs the OpenMP runtime on macOS, and `mn backtest` uses it:

```bash
brew install libomp
```

**The model commands need PFF exports, which are not in this repo.** The feature pipeline joins PFF weekly exports (`receiving_summary`, plus `rushing_summary` and `passing_summary` for RB and QB). They are licensed for personal use, so they are never committed. Without them, every command that builds features (`backtest`, `ablate`, `quantile`, `project`, `review`, `lineup-backtest`) stops with "no receiving_summary exports on disk". There is no `--skip-pff` flag yet.

What runs from a plain clone: `uv run pytest -q` (synthetic fixtures only), `mn ingest` (nflverse download) and `mn pff-reports`.

---

## Commands

```bash
uv run mn pff-reports                            # known PFF schemas + whether they're usable
uv run mn pff-status --report receiving_summary  # which weeks are on disk, which are missing
uv run mn pff-status --report rushing_summary
uv run mn ingest --seasons 2018-2025             # fetch + cache nflverse weekly player stats
uv run mn backtest --train 2018-2023 --test 2024-2025   # naive vs linear vs gbm
uv run mn ablate   --train 2018-2023 --test 2024-2025   # what each feature group is worth
uv run mn quantile --train 2018-2023 --test 2024-2025   # distributions + calibration

# Weekly workflow
uv run mn project --season 2025 --week 12 --roster config/roster_2025.yaml
uv run mn review  --season 2025 --week 12 --roster config/roster_2025.yaml
uv run mn review  --season 2025           --roster config/roster_2025.yaml   # season rollup
uv run mn lineup-backtest --roster config/roster_2025.yaml

uv run pytest -q
```

### Positions covered

**QB, RB, WR and TE** — 7 of 9 starting slots. K and DST are not modelled;
kicker scoring is close to noise and defences are usually streamed on matchup.

Each position needs its own PFF export, and each one earns its keep:

| position | needs | reported PFF gain vs nflverse alone |
|---|---|---|
| WR / TE | `receiving_summary` | +0.186 (leave-one-out, all positions) |
| RB | `+ rushing_summary` | **+0.10 on RBs** (receiving is only 38% of RB PPR) |
| QB | `+ passing_summary` | **+0.20 on QBs**, the largest single gain |

These gains are the author's figures from local runs on PFF data that is not in this repo. They cannot be reproduced from a clone, and the exact metric is not recorded here (`mn ablate` reports leave-one-out MAE in fantasy points). Treat them as unverified.

nflverse's `fantasy_points_ppr` already includes passing (checked once: r=0.9984 vs
hand-scored 0.04/4/−2; no test covers it), so QB needed no scoring rework — only the inputs.

⚠️ 13–17 column names are shared *between every pair* of the three PFF exports
while meaning different things — `attempts` is pass attempts in one and rush
attempts in another; `yards` is passing, rushing or receiving depending on the
file. Non-receiving reports are namespaced (`rush_`, `pass_`) at load time via
`REPORT_PREFIX`. Receiving stays bare deliberately: a collision only needs one
side prefixed to be impossible.

Developing inside an iCloud-synced folder on macOS? See `docs/dev-notes.md` for why the venv must live outside it.

Validate a PFF export **before** bulk downloading — an unauthenticated session
silently returns a 15-column basic report instead of the 47-column premium one:

```bash
uv run python scripts/check_pff_export.py ~/Downloads/<file>.csv 1
```

File a batch of manual PFF downloads into the canonical layout:

```bash
uv run python scripts/file_pff_downloads.py ~/Downloads --apply
```

---

## Layout

```
app/                    Streamlit dashboard
config/                 roster specs and scoring
data/                   gitignored, always (nflverse caches, PFF exports, ESPN snapshots)
docs/                   PFF export notes, dev notes
notebooks/              Monte Carlo lineup and matchup simulation
scripts/                PFF export checks and filing, tuning, plot layout
src/matchup_nightmares/
  ingest/               nflverse, schedules, participation, PFF, ESPN, All-Pro
  clean/                player ID crosswalk
  features/             base.py (as-of enforcement), defense, scheme, availability, future
  models/               naive, linear, gbm, quantile, ensemble, simulate, matchup, waiver
  backtest/             splits, ablation, calibration, lineup
  report/               terminal, plots, weekly review, retro, dashboard data
tests/                  test_leakage.py decides whether any result is real
```

---

## Three rules

1. **Never engineer a feature that can't be computed on game day.** No post-kickoff data, no discontinued feeds. Not even for "historical-only" experiments.
2. **Leakage prevention comes before any model.** Features aren't trusted to filter, they're built so they can't see. `DataContext.as_of()` returns only rows strictly before the prediction kickoff, and the trailing features use `shift(1)` then `rolling`, so a row never sees its own game or later ones. `tests/test_leakage.py` checks both. Every result produced before that machinery exists gets discarded.
3. **Ship a real prediction before optimising anything.**

---

## Data

- **nflverse** — play-by-play, weekly stats, schedules (including `spread_line` / `total_line`, so implied team totals are free), rosters, snap counts, injuries, NGS.
- **PFF** — personal subscription, manual CSV export. Currently required by the feature pipeline (see Setup). The goal is an additive layer the model can train and predict without; that is not built yet. See `docs/pff.md`.
- **ESPN fantasy API**: your own league's rosters and matchups (session cookies in `.env` for a private league).
- **Wikipedia**: All-Pro selections.
- **DynastyProcess**: the PFF-to-nflverse player ID crosswalk.
- **Weather**: not used yet. nflverse's recorded game-day weather would be a train/serve skew, so it stays out of the default features until a forecast-based ingest exists.

⚠️ **PFF data is licensed for personal use. It is never committed — including as test fixtures.** Fixtures are synthetic.
