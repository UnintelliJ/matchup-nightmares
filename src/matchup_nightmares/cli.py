"""Command-line surface. Every pipeline stage is exposed here."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import typer

from matchup_nightmares import paths
from matchup_nightmares.ingest import pff as pff_ingest

app = typer.Typer(add_completion=False, help="Matchup Nightmares — NFL boom/bust modelling")

DEFAULT_SEASONS = list(range(2018, 2026))


def _parse_seasons(spec: str) -> list[int]:
    """'2018-2025' or '2021,2023' -> [ints]"""
    if "-" in spec:
        lo, hi = spec.split("-", 1)
        return list(range(int(lo), int(hi) + 1))
    return [int(s) for s in spec.split(",") if s.strip()]


def _contiguous_span(*season_groups: list[int]) -> list[int]:
    """Every season from the earliest to the latest, with no holes.

    Loading only ``train | {target}`` leaves a gap — projecting 2025 from a
    2018-2023 model would skip 2024 entirely — and trailing features are built
    by rolling over whatever rows are present. A player whose recent history
    sits in the missing season silently falls back to the position median: for
    2025 week 1 that doubled the fallback rate from 15% to 30%, and put Jayden
    Daniels' house line at 14.1 instead of his real 23.5.

    The gap costs nothing to close, since the extra seasons are only used to
    build history, never to train.
    """
    seasons = [s for group in season_groups for s in group]
    return list(range(min(seasons), max(seasons) + 1))


def _played_weeks(season: int) -> set[int]:
    """Weeks of ``season`` that are COMPLETE.

    Not "has any results": a Thursday night game publishes stats for two teams
    while thirteen games are still to come, and treating that week as history
    builds no placeholder rows, so every player outside the Thursday game
    silently loses his projection — on Sunday morning, which is the one moment
    the projection is needed.

    A week is history only once every team scheduled in it has a stat line.
    Refreshed every call, because this is the check that decides whether a week
    is a result or a forecast.
    """
    from matchup_nightmares.ingest import nflverse, schedules

    try:
        stats = nflverse.load_stats_player_week([season], refresh=True)
        games = schedules.load_schedule_frame([season])
    except Exception:  # noqa: BLE001 - the season may not be published at all
        return set()

    done: set[int] = set()
    for week, fixtures in games.groupby("week"):
        scheduled = set(fixtures["home_team"]) | set(fixtures["away_team"])
        reported = set(stats.loc[stats["week"] == week, "team"])
        if scheduled and scheduled <= reported:
            done.add(int(week))
    return done


def _projection_frame(train_seasons: list[int], season: int, week: int, **kwargs):
    """Feature frame for projecting ``season`` week ``week``.

    The season being projected is loaded *even though the model is not trained
    on it*: week 5's projection is built from weeks 1-4, and leaving the
    current season out means projecting from last December — silently, since
    every trailing feature still computes, just from stale games. Only weeks
    that have not been played become placeholder rows.
    """
    from matchup_nightmares.features.base import assemble_player_week

    played = _played_weeks(season)
    seasons = (
        _contiguous_span(train_seasons, [season]) if played
        else _contiguous_span(train_seasons)
    )
    return assemble_player_week(
        seasons, project_week=None if week in played else (season, week), **kwargs
    )


@app.command("pff-status")
def pff_status(
    report: str = typer.Option("receiving_summary", help="PFF report name"),
    seasons: str = typer.Option("2018-2025", help="e.g. 2018-2025 or 2021,2022"),
) -> None:
    """Which PFF weeks are on disk, and which are missing.

    The PFF drop is a manual step, so a forgotten download has to surface as a
    visible gap rather than as quietly absent data.
    """
    if report not in pff_ingest.PFF_SCHEMAS:
        typer.echo(f"unknown report '{report}'. known: {', '.join(sorted(pff_ingest.PFF_SCHEMAS))}")
        raise typer.Exit(2)

    cov = pff_ingest.coverage(report, _parse_seasons(seasons))
    missing_headline = sorted(
        pff_ingest.headline_columns(report) - set(pff_ingest.PFF_SCHEMAS[report])
    )

    typer.echo(f"report: {report}")
    if missing_headline:
        typer.echo(
            f"  ⚠ this report LACKS headline columns: {', '.join(missing_headline)}\n"
            f"    It carries nothing beyond what nflverse already provides free."
        )
    typer.echo("")
    for row in cov.itertuples():
        mark = "✅" if row.complete else "  "
        miss = f"  missing: {row.missing}" if row.missing else ""
        typer.echo(f" {mark} {row.season}  {row.present:2d}/{row.expected:2d}{miss}")

    total_present = int(cov["present"].sum())
    total_expected = int(cov["expected"].sum())
    typer.echo(f"\n total: {total_present}/{total_expected}")


@app.command("pff-reports")
def pff_reports() -> None:
    """List known PFF report schemas and whether each carries the headline columns."""
    for name, cols in sorted(pff_ingest.PFF_SCHEMAS.items()):
        missing = sorted(pff_ingest.headline_columns(name) - set(cols))
        status = "✅ full" if not missing else f"⚠ missing {', '.join(missing)}"
        typer.echo(f"  {name:26s} {len(cols):3d} cols  {status}")


@app.command()
def ingest(
    seasons: str = typer.Option("2018-2021", help="e.g. 2018-2021 or 2021,2022"),
    refresh: bool = typer.Option(False, help="re-download even if cached"),
) -> None:
    """Fetch and cache nflverse weekly player stats."""
    from matchup_nightmares.ingest import nflverse

    df = nflverse.load_stats_player_week(_parse_seasons(seasons), refresh=refresh)
    typer.echo(nflverse.season_summary(df).to_string(index=False))
    typer.echo(f"\ntotal: {len(df):,} regular-season player-weeks")


@app.command("project")
def project(
    season: int = typer.Option(..., help="season to project"),
    week: int = typer.Option(..., help="week to project"),
    train: str = typer.Option("2018-2023", help="training seasons"),
    roster: Path = typer.Option(None, help="optional YAML roster to filter to"),
    top: int = typer.Option(25, help="how many players to show when no roster is given"),
    window: int = typer.Option(3, help="trailing feature window, in games"),
) -> None:
    """Show projections as distributions, with boom/bust and a lineup pick."""
    import yaml

    from matchup_nightmares.backtest import lineup as lineup_mod
    from matchup_nightmares.backtest import splits
    from matchup_nightmares.features.base import FEATURE_COLUMNS, assemble_player_week
    from matchup_nightmares.models import quantile
    from matchup_nightmares.report import terminal

    train_seasons = _parse_seasons(train)
    if season in train_seasons:
        typer.echo(f"refusing to project {season}: it is in the training seasons")
        raise typer.Exit(2)

    df = assemble_player_week(_contiguous_span(train_seasons, [season]), window=window)
    tr, te = splits.season_split(df, train_seasons, [season])

    models = quantile.fit(tr[FEATURE_COLUMNS], tr["y"])
    qpred = quantile.predict(models, te[FEATURE_COLUMNS])
    summary = quantile.summarise(qpred, te["house_line"].to_numpy())
    preds = pd.concat([te.reset_index(drop=True), summary.reset_index(drop=True)], axis=1)

    wk = preds[preds["week"] == week].copy()
    if wk.empty:
        typer.echo(f"no rows for {season} week {week}")
        raise typer.Exit(2)

    if roster is None:
        terminal.render(
            terminal.projection_table(wk, title=f"{season} week {week} — top {top}", limit=top)
        )
        return

    spec_raw = yaml.safe_load(roster.read_text())
    names = list(spec_raw["starters"]) + list(spec_raw.get("bench", []))
    mine = wk[wk["player_display_name"].str.lower().isin({n.lower() for n in names})].copy()
    if mine.empty:
        typer.echo(f"none of the roster played in {season} week {week}")
        raise typer.Exit(2)

    spec = lineup_mod.SlotSpec(
        counts=spec_raw["slots"]["counts"],
        flex=spec_raw["slots"].get("flex", 0),
        flex_positions=tuple(spec_raw["slots"].get("flex_positions", ("WR", "TE"))),
    )
    chosen, _ = lineup_mod.best_lineup(mine, spec, "proj_points")

    slot_map = lineup_mod.assign_slots(mine, spec, chosen)
    starters = mine[mine["gsis_id"].isin(chosen)].sort_values("proj_points", ascending=False)
    starters = starters.assign(slot=starters["gsis_id"].map(slot_map))
    bench = mine[~mine["gsis_id"].isin(chosen)].sort_values("proj_points", ascending=False)

    terminal.render(
        terminal.projection_table(mine, title=f"Your roster — {season} week {week}"),
        terminal.lineup_panel(starters, bench),
    )


@app.command("waivers")
def waivers_cmd(
    league_id: int = typer.Option(..., help="ESPN league id"),
    team_id: int = typer.Option(..., help="your team id"),
    week: int = typer.Option(..., help="fantasy week to value them for"),
    season: int = typer.Option(2026, help="season"),
    train: str = typer.Option("2018-2025", help="seasons to train on"),
    top: int = typer.Option(15, help="how many targets to show"),
    pool: int = typer.Option(300, help="how many available players to consider"),
) -> None:
    """Who on waivers would actually improve your starting lineup.

    Ranked by marginal lineup value, not by projection: a free agent is only
    worth a claim if he displaces someone you are currently starting.
    """
    from rich.console import Console

    from matchup_nightmares.backtest import lineup as lineup_mod
    from matchup_nightmares.features.base import FEATURE_COLUMNS
    from matchup_nightmares.ingest import espn
    from matchup_nightmares.models import quantile, waiver

    creds = espn.credentials_from_env()
    if not creds.present:
        typer.echo("ESPN_S2 / ESPN_SWID not set — see .env.example")
        raise typer.Exit(2)

    try:
        league = espn.fetch_league(
            league_id, season, views=("mRoster", "mTeam", "mSettings"), creds=creds
        )
        mine_espn, _ = espn.attach_gsis(espn.roster_frame(league, team_id))
        avail_espn = espn.free_agents(league_id, season, creds=creds, limit=pool)
    except espn.ESPNError as exc:
        typer.echo(str(exc))
        raise typer.Exit(2) from exc

    avail_espn, fa_unmatched = espn.attach_gsis(avail_espn)
    counts = espn.slot_counts(league)
    flex = counts.pop("FLEX", 0)
    spec = lineup_mod.SlotSpec(counts=counts, flex=flex, flex_positions=("RB", "WR", "TE"))

    train_seasons = _parse_seasons(train)
    df = _projection_frame(train_seasons, season, week)
    hist = df[df["season"].isin(train_seasons)]
    wk = df[(df["season"] == season) & (df["week"] == week)]
    models = quantile.fit(hist[FEATURE_COLUMNS], hist["y"])

    def project(gsis_ids: set[str], extra: pd.DataFrame | None = None) -> pd.DataFrame:
        sub = wk[wk["gsis_id"].isin(gsis_ids)].drop_duplicates("gsis_id").copy()
        if sub.empty:
            return sub
        q = quantile.predict(models, sub[FEATURE_COLUMNS])
        summ = quantile.summarise(q, sub["house_line"].to_numpy())
        out = pd.concat([sub.reset_index(drop=True), summ.reset_index(drop=True)], axis=1)
        if extra is not None:
            out = out.merge(extra, on="gsis_id", how="left")
        return out

    roster = project(espn.startable_ids(mine_espn))
    fa_ids = set(avail_espn.loc[avail_espn["gsis_id"].notna(), "gsis_id"])
    available = project(
        fa_ids, extra=avail_espn[["gsis_id", "percent_owned", "injury_status"]]
    )

    if roster.empty or available.empty:
        typer.echo("could not project the roster or the free-agent pool")
        raise typer.Exit(2)

    typer.echo(
        f"\n{len(roster)} rostered, {len(available)} available projected"
        f"  ({len(fa_unmatched)} unmatched: mostly K/DST)"
    )

    need = waiver.positional_need(roster, spec)
    typer.echo("\n--- where the lineup is weakest ---")
    typer.echo(
        need[["position", "n", "weakest_player", "weakest", "mean"]]
        .round(1).to_string(index=False)
    )

    targets = waiver.rank_waivers(roster, available, spec, limit=top)
    if not targets:
        typer.echo("\nno available player at a startable position")
        raise typer.Exit(0)

    # The rest-of-season view: the same marginal-gain calculation run on the
    # house line rather than this week's projection. A player is claimed for
    # the rest of the season, and the two rankings disagree exactly where it
    # matters — a good matchup this week is not a permanent role.
    ros = {
        t.name: t.lineup_gain
        for t in waiver.rank_waivers(
            roster, available, spec, value_col="house_line", limit=len(available)
        )
    }

    console = Console()
    rows = pd.DataFrame(
        [
            {
                "player": t.name,
                "pos": t.position,
                "tm": t.team,
                "proj": round(t.proj_points, 1),
                "floor": round(t.floor_p10, 1),
                "ceil": round(t.ceiling_p90, 1),
                "own%": round(t.percent_owned),
                "gain": round(t.lineup_gain, 1),
                "ros": round(ros.get(t.name, float("nan")), 1),
                "starts": "yes" if t.would_start else "",
                "inj": (t.injury_status or "")[:4],
            }
            for t in targets
        ]
    )
    worth = [t for t in targets if t.worth_a_claim or ros.get(t.name, 0.0) >= 0.5]
    header = (
        f"best claims (drop: {targets[0].drop_candidate})" if worth
        else "nothing gains your lineup half a point — best available, by projection"
    )
    typer.echo(f"\n--- {header} ---")
    console.print(rows.to_string(index=False))
    typer.echo(
        "  gain = this week's starting lineup; ros = the same, valued on the "
        "house line\n  (per-game form), which is what a rest-of-season claim "
        "actually buys."
    )

    real = [t for t in targets if t.worth_a_claim]
    ros_only = [
        t for t in targets
        if not t.worth_a_claim and ros.get(t.name, 0.0) >= 0.5
    ]
    if real:
        best = real[0]
        typer.echo(
            f"\n  Best claim: {best.name} ({best.position}) — "
            f"+{best.lineup_gain:.1f} pts/week to the starting lineup."
            f"\n  Drop {best.drop_candidate}."
        )
        _warn_injury(best)
    elif ros_only:
        best = ros_only[0]
        typer.echo(
            f"\n  Nothing helps THIS week, but {best.name} ({best.position}) is worth "
            f"+{ros.get(best.name, 0.0):.1f} pts/week on form."
            f"\n  A claim you hold for the season, not a streamer."
        )
        _warn_injury(best)
    else:
        typer.echo(
            "\n  Nothing on waivers beats what you have by more than half a point,"
            "\n  this week or on form. 'gain' is the change to your STARTING lineup,"
            "\n  so a high projection with zero gain means you already start someone"
            "\n  better at that slot."
        )


def _warn_injury(target) -> None:
    """Say so when the headline recommendation is hurt.

    Nothing in the projection knows about an injury designation — a player's
    value is built from the games he played — so a rest-of-season claim on
    somebody ESPN lists as INJURY or OUT is a stash, not a starter, and the
    difference has to be on screen.
    """
    status = (target.injury_status or "").upper()
    if status and status != "ACTIVE":
        typer.echo(
            f"  ⚠ ESPN lists him {status}. The projection does not know that — "
            f"it is built\n    from the games he did play. Treat this as a stash."
        )


@app.command("snapshot")
def snapshot_cmd(
    league_id: int = typer.Option(..., help="ESPN league id"),
    team_id: int = typer.Option(..., help="your team id"),
    week: int = typer.Option(..., help="fantasy week"),
    season: int = typer.Option(2026, help="season"),
    train: str = typer.Option("2018-2025", help="seasons to train on"),
) -> None:
    """Freeze roster, injuries and projections BEFORE a week is played.

    Run this every week before kickoff. Projections can be recomputed later,
    but roster state cannot: ESPN serves only the current roster, so a dropped
    player leaves no trace and a cleared injury designation is unrecoverable.
    Without a snapshot the retrospective silently rewrites its own history.
    """
    from matchup_nightmares.backtest import lineup as lineup_mod
    from matchup_nightmares.features.base import FEATURE_COLUMNS
    from matchup_nightmares.ingest import espn
    from matchup_nightmares.models import quantile
    from matchup_nightmares.report import retro

    creds = espn.credentials_from_env()
    if not creds.present:
        typer.echo("ESPN_S2 / ESPN_SWID not set — see .env.example")
        raise typer.Exit(2)

    league = espn.fetch_league(
        league_id, season, views=("mRoster", "mTeam", "mSettings", "mMatchup"), creds=creds
    )
    teams = espn.list_teams(league).set_index("team_id")["team_name"]
    try:
        opp_id = espn.opponent_for(league, team_id, week)
    except espn.ESPNError:
        opp_id = None

    roster, _unmatched = espn.attach_gsis(espn.roster_frame(league, team_id))
    counts = espn.slot_counts(league)
    flex = counts.pop("FLEX", 0)
    spec = lineup_mod.SlotSpec(counts=counts, flex=flex, flex_positions=("RB", "WR", "TE"))

    train_seasons = _parse_seasons(train)
    df = _projection_frame(train_seasons, season, week)
    hist = df[df["season"].isin(train_seasons)]
    wk = df[(df["season"] == season) & (df["week"] == week)]

    ids = set(roster.loc[roster["gsis_id"].notna(), "gsis_id"])
    pool = wk[wk["gsis_id"].isin(ids)].drop_duplicates("gsis_id").copy()
    models = quantile.fit(hist[FEATURE_COLUMNS], hist["y"])
    q = quantile.predict(models, pool[FEATURE_COLUMNS])
    summary = quantile.summarise(q, pool["house_line"].to_numpy())
    preds = pd.concat([pool.reset_index(drop=True), summary.reset_index(drop=True)], axis=1)

    # Everyone is projected and recorded; only healthy players may be chosen.
    healthy = preds[preds["gsis_id"].isin(espn.startable_ids(roster))]
    chosen, _ = lineup_mod.best_lineup(healthy, spec, "proj_points")

    snap = retro.build_snapshot(
        season, week, league_id, team_id, str(teams.get(team_id)),
        roster, preds, set(chosen),
        opponent_id=opp_id, opponent_name=str(teams.get(opp_id)) if opp_id else None,
    )
    path = snap.save()
    typer.echo(
        f"snapshot: {snap.team_name} week {week}"
        f"{f' vs {snap.opponent_name}' if snap.opponent_name else ''}"
        f"\n  {len(snap.players)} players, {len(chosen)} model starters"
        f"\n  -> {path}"
    )
    flagged = [
        f"{p['name']} ({p['injury_status']})" for p in snap.players
        if isinstance(p.get("injury_status"), str) and p["injury_status"] != "ACTIVE"
    ]
    if flagged:
        typer.echo(f"  injury designations recorded: {', '.join(flagged)}")


@app.command("retro")
def retro_cmd(
    week: int = typer.Option(..., help="week to review"),
    team_id: int = typer.Option(..., help="your team id"),
    season: int = typer.Option(2026, help="season"),
    compare_week: int = typer.Option(None, help="diff roster against this earlier week"),
    league_id: int = typer.Option(None, help="ESPN league id (team ids repeat across leagues)"),
) -> None:
    """After the games: what we said, what happened, and what changed."""
    from rich.console import Console

    from matchup_nightmares.ingest import nflverse
    from matchup_nightmares.report import retro

    try:
        snap = retro.load_snapshot(season, week, team_id, league_id)
    except FileNotFoundError as exc:
        typer.echo(str(exc))
        raise typer.Exit(2) from exc

    try:
        actuals = nflverse.load_stats_player_week([season], refresh=True)
    except Exception as exc:
        typer.echo(f"no {season} results published yet: {exc}")
        raise typer.Exit(2) from exc

    actuals = actuals[actuals["week"] == week]
    if actuals.empty:
        typer.echo(f"{season} week {week} has no results yet — check back after the games")
        raise typer.Exit(2)

    compared = retro.compare_to_actual(snap, actuals)
    v = retro.lineup_verdict(compared)
    console = Console()

    header = f"{snap.team_name} — {season} week {week}"
    if snap.opponent_name:
        header += f" vs {snap.opponent_name}"
    typer.echo(f"\n{header}\n")

    show = compared[
        ["name", "position", "espn_started", "model_started",
         "proj_points", "actual", "error", "verdict"]
    ].round(1)
    console.print(show.to_string(index=False))

    typer.echo(
        f"\n  ESPN lineup   {v['espn_lineup']:6.1f}"
        f"\n  model lineup  {v['model_lineup']:6.1f}   ({v['model_gain']:+.1f})"
        f"\n  MAE {v['mae']:.1f}   booms {v['booms']}   busts {v['busts']}"
        f"\n  inside the 80% band: {v['coverage']:.0%} of {v['n_played']} who played"
    )
    if not np.isnan(v["coverage"]) and abs(v["coverage"] - 0.8) > 0.25:
        direction = "too narrow" if v["coverage"] < 0.8 else "too wide"
        typer.echo(f"  ⚠ intervals look {direction} this week — one week is noisy, watch the trend")

    if compare_week is not None:
        try:
            prior = retro.load_snapshot(season, compare_week, team_id, league_id)
        except FileNotFoundError as exc:
            typer.echo(f"\n{exc}")
            raise typer.Exit(2) from exc
        changes = retro.diff_snapshots(prior, snap)
        typer.echo(f"\n--- changed since week {compare_week} ---")
        any_change = False
        for label, items in changes.items():
            if items:
                any_change = True
                typer.echo(f"  {label.replace('_', ' ')}: {', '.join(items)}")
        if not any_change:
            typer.echo("  nothing changed")


@app.command("week-review")
def week_review_cmd(
    week: int = typer.Option(..., help="the played week to review"),
    season: int = typer.Option(2026, help="season"),
    train: str = typer.Option("2018-2025", help="seasons the kickoff projections trained on"),
    sims: int = typer.Option(20000, help="simulation draws for pre-game P(win)"),
) -> None:
    """Every league at once: result, pre-game odds, and whether the lineup mattered.

    Works whether or not a snapshot was taken. Lineups and points come from
    ESPN's record of the locked week; projections are recomputed as of kickoff,
    which is leak-safe because the feature frame for a future week is built
    from earlier seasons only. Missing snapshots are rebuilt and saved, marked
    as reconstructed.
    """
    import httpx

    from matchup_nightmares.backtest import lineup as lineup_mod
    from matchup_nightmares.features.availability import _fetch_season as fetch_injuries
    from matchup_nightmares.features.base import FEATURE_COLUMNS, assemble_player_week
    from matchup_nightmares.ingest import espn, nflverse
    from matchup_nightmares.models import quantile, simulate
    from matchup_nightmares.report import retro
    from matchup_nightmares.report import week_review as wr

    creds = espn.credentials_from_env()
    if not creds.present:
        typer.echo("ESPN_S2 / ESPN_SWID not set — see .env.example")
        raise typer.Exit(2)

    actuals = nflverse.load_stats_player_week([season], refresh=True)
    actuals = actuals[actuals["week"] == week]
    if actuals.empty:
        typer.echo(f"{season} week {week} has no nflverse results yet")
        raise typer.Exit(2)

    # Ruled out on the final injury report — knowable before kickoff, so the
    # model's lineup is not allowed to start these players.
    ruled_out: set[str] = set()
    try:
        inj = fetch_injuries(season, refresh=True)
        inj = inj[(inj["week"] == week) & inj["report_status"].isin(["Out", "Doubtful"])]
        ruled_out = set(inj["gsis_id"].dropna())
    except (httpx.HTTPError, OSError, KeyError) as exc:  # published on its own schedule
        typer.echo(f"  (no {season} injury report available: {type(exc).__name__}; "
                   f"model lineup may start inactive players)")

    train_seasons = _parse_seasons(train)
    typer.echo(f"projecting {season} week {week} as of kickoff (train {train}) …")
    # Loaded through the reviewed season, then cut to strictly before this week
    # inside assemble_player_week — so week 1 informs a week-2 review, and week 2
    # itself cannot.
    df = assemble_player_week(
        _contiguous_span(train_seasons, [season]), project_week=(season, week)
    )
    hist = df[df["season"].isin(train_seasons)]
    wk = df[(df["season"] == season) & (df["week"] == week)].drop_duplicates("gsis_id")
    models = quantile.fit(hist[FEATURE_COLUMNS], hist["y"])
    qall = quantile.predict(models, wk[FEATURE_COLUMNS]).reset_index(drop=True)
    wk = wk.reset_index(drop=True)
    summ = quantile.summarise(qall, wk["house_line"].to_numpy())
    proj = pd.concat([wk, summ], axis=1).merge(
        actuals[["gsis_id", "fantasy_points_ppr"]].rename(columns={"fantasy_points_ppr": "actual"}),
        on="gsis_id", how="left",
    )
    proj_cols = ["proj_points", "floor_p10", "ceiling_p90", "house_line"]
    median_by_pos = proj.groupby("position")["proj_points"].median().to_dict()

    teams = espn.my_teams(season, creds)
    review_rows, summary = [], []

    def roster(payload: dict, tid: int) -> pd.DataFrame:
        lu = espn.week_lineup(payload, tid, week)
        lu, _unmatched = espn.attach_gsis(lu)
        lu = lu.merge(proj[["gsis_id", *proj_cols, "actual", "team", "opponent_team"]],
                      on="gsis_id", how="left")
        lu["ruled_out"] = lu["gsis_id"].isin(ruled_out)
        return lu

    def simulate_started(lu: pd.DataFrame, seed: int) -> np.ndarray:
        started = lu[lu["started"] & (lu["slot"] != "IR")]
        projected = started[started["gsis_id"].isin(wk["gsis_id"]) & started["proj_points"].notna()]
        fixed = sum(wr.placeholder_value(r, median_by_pos)
                    for _, r in started.drop(projected.index).iterrows())
        if projected.empty:
            return np.full(sims, fixed)
        idx = wk.index[wk["gsis_id"].isin(projected["gsis_id"])]
        rows = wk.loc[idx]
        return simulate.simulate_lineup(
            qall.loc[idx], rows["house_line"].to_numpy(), rows,
            rows["gsis_id"].tolist(), n_sims=sims, seed=seed,
        ) + fixed

    for _, t in teams.iterrows():
        league_id, team_id = int(t["league_id"]), int(t["team_id"])
        payload = espn.fetch_week(league_id, season, week, creds)
        names = espn.list_teams(payload).set_index("team_id")["team_name"]
        res = espn.week_result(payload, team_id, week)
        opp_id = res["opponent_id"]

        counts = espn.slot_counts(payload)
        flex = counts.pop("FLEX", 0)
        spec = lineup_mod.SlotSpec(counts=counts, flex=flex, flex_positions=("RB", "WR", "TE"))
        scoring, _ = espn.describe_scoring(payload)

        mine = roster(payload, team_id)
        theirs = roster(payload, opp_id) if opp_id is not None else None

        p_win = None
        if theirs is not None:
            p_win = wr.p_win_from_totals(simulate_started(mine, 0), simulate_started(theirs, 999))

        fielded = mine.loc[mine["started"], "espn_id"].tolist()
        model_ids = wr.model_lineup(mine, spec)
        best_ids = wr.hindsight_lineup(mine, spec)
        pts_fielded = wr.points(mine, fielded)
        pts_model = wr.points(mine, model_ids)
        pts_best = wr.points(mine, best_ids)
        opp_pts = res["opponent_points"] or 0.0
        margin = res["points"] - opp_pts
        margin_model = margin + (pts_model - pts_fielded)

        n_skill = int(mine["position"].isin(wr.SKILL).sum())
        n_unproj = int((mine["position"].isin(wr.SKILL) & mine["proj_points"].isna()).sum())

        outcome = {True: "WON", False: "LOST", None: "—"}[res["won"]]
        typer.echo(
            f"\n{'═' * 78}\n{t['team_name']}  {res['points']:.1f}  vs  "
            f"{names.get(opp_id, '?')}  {opp_pts:.1f}    {outcome} by {abs(margin):.1f}"
        )
        if "matches" not in scoring:
            typer.echo(f"  {scoring}")
        typer.echo(
            f"  pre-game P(win), lineups as fielded: "
            f"{'n/a' if p_win is None else f'{p_win:.0%}'}"
        )

        show = mine[mine["position"].isin(wr.SKILL)].copy()
        show["you"] = np.where(show["started"], show["slot"], "")
        show["model"] = np.where(show["espn_id"].isin(model_ids), "✓", "")
        show["best"] = np.where(show["espn_id"].isin(best_ids), "✓", "")
        show["band"] = np.select(
            [show["proj_points"].isna(), show["actual"].isna(),
             show["actual"] > show["ceiling_p90"], show["actual"] < show["floor_p10"]],
            ["no proj", "DNP", "BOOM", "BUST"], default="",
        )
        show.loc[show["ruled_out"], "band"] = "OUT"
        show = show.sort_values(["started", "espn_points"], ascending=[False, False])
        typer.echo(
            show[["name", "position", "you", "model", "best", "proj_points",
                  "floor_p10", "ceiling_p90", "espn_points", "band"]]
            .rename(columns={"position": "pos", "proj_points": "proj", "floor_p10": "p10",
                             "ceiling_p90": "p90", "espn_points": "scored"})
            .round(1).fillna("").to_string(index=False)
        )
        typer.echo(
            f"\n  your lineup      {pts_fielded:6.1f}"
            f"\n  model lineup     {pts_model:6.1f}  ({pts_model - pts_fielded:+.1f})"
            f"\n  hindsight best   {pts_best:6.1f}  ({pts_best - pts_fielded:+.1f} left on the bench)"
            f"\n  → {wr.verdict_for(margin, margin_model, p_win)}"
        )
        if n_unproj:
            typer.echo(f"  ({n_unproj} of {n_skill} skill players had no projection and "
                       f"kept your slot in the model lineup)")

        # Rebuild the snapshot if none was taken — the next retro diffs against it.
        try:
            retro.load_snapshot(season, week, team_id, league_id)
        except FileNotFoundError:
            snap_roster = mine.rename(columns={"started": "started"})
            snap_roster["injury_status"] = np.where(mine["ruled_out"], "OUT", None)
            snap_preds = mine.dropna(subset=["gsis_id", "proj_points"])
            snap = retro.build_snapshot(
                season, week, league_id, team_id, str(t["team_name"]),
                snap_roster, snap_preds,
                set(mine.loc[mine["espn_id"].isin(model_ids), "gsis_id"].dropna()),
                opponent_id=opp_id, opponent_name=str(names.get(opp_id)) if opp_id else None,
            )
            snap.reconstructed = True
            typer.echo(f"  snapshot rebuilt → {snap.save().name}")

        review_rows.append(mine.assign(league_id=league_id, team_name=t["team_name"],
                                       model_started=mine["espn_id"].isin(model_ids),
                                       best_started=mine["espn_id"].isin(best_ids)))
        summary.append({"team": t["team_name"], "result": outcome, "margin": margin,
                        "p_win": p_win, "model_gain": pts_model - pts_fielded,
                        "bench_left": pts_best - pts_fielded, "flips": (margin < 0) != (margin_model < 0)})

    typer.echo(f"\n{'═' * 78}\nACROSS ALL LEAGUES\n")
    s = pd.DataFrame(summary)
    s["p_win"] = s["p_win"].map(lambda p: "n/a" if p is None or pd.isna(p) else f"{p:.0%}")
    typer.echo(s.round(1).to_string(index=False))
    typer.echo(
        f"\n  model lineups vs yours: {s['model_gain'].sum():+.1f} pts total, "
        f"{int(s['flips'].sum())} result(s) would change"
    )

    cal = wr.calibration(proj)
    if cal["n"]:
        typer.echo(
            f"\n--- model report card: every projected player, week {week} (PPR) ---"
            f"\n  n={cal['n']}   MAE model {cal['mae_model']:.2f}  vs  naive {cal['mae_naive']:.2f}"
            f"\n  finished above the projection {cal['share_above']:.0%} (a median wants 50%)"
            f"   median error {cal['median_bias']:+.2f}"
            f"   [mean error {cal['bias']:+.2f}, positive by construction on skewed scoring]"
            f"\n  inside 80% band {cal['coverage_80']:.0%}   above p90 {cal['above_p90']:.0%}"
            f"   below p10 {cal['below_p10']:.0%}   (each should be ~10%)"
        )
        typer.echo(wr.calibration_by_position(proj).round(2).to_string(index=False))

    out_dir = paths.ROOT / "data" / "reviews"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{season}_wk{week:02d}.csv"
    pd.concat(review_rows, ignore_index=True).to_csv(out, index=False)
    proj.to_csv(out_dir / f"{season}_wk{week:02d}_all_players.csv", index=False)
    typer.echo(f"\n  saved → {out.relative_to(paths.ROOT)}")


@app.command("matchup")
def matchup_cmd(
    league_id: int = typer.Option(..., help="ESPN league id"),
    team_id: int = typer.Option(..., help="your team id"),
    week: int = typer.Option(..., help="fantasy week"),
    season: int = typer.Option(2026, help="season"),
    train: str = typer.Option("2018-2025", help="seasons to train on"),
    sims: int = typer.Option(20000, help="simulation draws"),
    swaps: int = typer.Option(2, help="how many bench swaps to consider"),
) -> None:
    """Simulate your real matchup, and rank lineup options by risk profile.

    Pulls both rosters from ESPN, simulates each side's total from its own
    fitted distributions, and reports P(win) — not against the opponent's
    average, which understates how open a matchup is, but against their whole
    distribution.
    """

    from matchup_nightmares.backtest import lineup as lineup_mod
    from matchup_nightmares.features.base import FEATURE_COLUMNS
    from matchup_nightmares.ingest import espn
    from matchup_nightmares.models import matchup as mu
    from matchup_nightmares.models import quantile

    creds = espn.credentials_from_env()
    if not creds.present:
        typer.echo("ESPN_S2 / ESPN_SWID not set — see .env.example")
        raise typer.Exit(2)

    try:
        league = espn.fetch_league(
            league_id, season, views=("mRoster", "mTeam", "mSettings", "mMatchup"), creds=creds
        )
        opp_id = espn.opponent_for(league, team_id, week)
    except espn.ESPNError as exc:
        typer.echo(str(exc))
        raise typer.Exit(2) from exc

    teams = espn.list_teams(league).set_index("team_id")["team_name"]
    typer.echo(f"\n{teams.get(team_id)}  vs  {teams.get(opp_id)}   (week {week})")

    verdict, _diffs = espn.describe_scoring(league)
    if "matches" not in verdict:
        typer.echo(f"  {verdict}")

    counts = espn.slot_counts(league)
    flex = counts.pop("FLEX", 0)
    spec = lineup_mod.SlotSpec(counts=counts, flex=flex, flex_positions=("RB", "WR", "TE"))

    train_seasons = _parse_seasons(train)
    df = _projection_frame(train_seasons, season, week)
    hist = df[df["season"].isin(train_seasons)]
    wk = df[(df["season"] == season) & (df["week"] == week)]
    models = quantile.fit(hist[FEATURE_COLUMNS], hist["y"])

    def side(tid: int):
        roster, _ = espn.attach_gsis(espn.roster_frame(league, tid))
        ids = espn.startable_ids(roster)
        pool = wk[wk["gsis_id"].isin(ids)].drop_duplicates("gsis_id").copy()
        if pool.empty:
            raise typer.Exit(2)
        q = quantile.predict(models, pool[FEATURE_COLUMNS])
        h = pool["house_line"].to_numpy()
        return pool.assign(proj_points=h + q["q50"].to_numpy()), q, h

    mine, q_mine, h_mine = side(team_id)
    theirs, q_theirs, h_theirs = side(opp_id)

    their_ids, _ = lineup_mod.best_lineup(theirs, spec, "proj_points")
    their_totals = mu.simulate_side(q_theirs, h_theirs, theirs, their_ids, sims, seed=999)

    options = mu.candidate_lineups(mine, spec, max_swaps=swaps)
    results = mu.compare_lineups(
        q_mine, h_mine, mine, options, opponent_totals=their_totals, n_sims=sims
    )

    base = results[0]
    my_totals = mu.simulate_side(
        q_mine, h_mine, mine, list(base.ids), sims, seed=0
    )
    h2h = mu.head_to_head(my_totals, their_totals)

    typer.echo(
        f"\n  you    {h2h['my_mean']:6.1f}  ± {h2h['my_std']:.1f}"
        f"\n  them   {h2h['their_mean']:6.1f}  ± {h2h['their_std']:.1f}"
        f"\n  margin {h2h['margin_mean']:+6.1f}  ± {h2h['margin_std']:.1f}"
        f"   (10th {h2h['margin_p10']:+.0f}, 90th {h2h['margin_p90']:+.0f})"
        f"\n\n  P(win) = {h2h['p_win']:.1%}"
    )
    typer.echo(
        f"  Note the margin spread ({h2h['margin_std']:.1f}) exceeds either side's — "
        f"both totals move,\n  so comparing against their average alone would overstate "
        f"how settled this is."
    )

    typer.echo(f"\n--- {len(results)} lineup options ---")
    rows = pd.DataFrame(
        [
            {
                "lineup": o.label,
                "mean": round(o.mean, 1),
                "floor": round(o.floor_p10, 1),
                "ceiling": round(o.ceiling_p90, 1),
                "P(win)": f"{o.p_win:.1%}" if o.p_win is not None else "-",
            }
            for o in results
        ]
    )
    typer.echo(rows.to_string(index=False))

    picks = mu.recommend(results)
    typer.echo("\n--- best lineup for each objective ---")
    for objective, opt in picks.items():
        typer.echo(f"  {objective:18s} {opt.label}")
    if len({id(o) for o in picks.values()}) == 1:
        typer.echo("\n  All objectives agree — no trade-off to make this week.")
    else:
        underdog = h2h["p_win"] < 0.5
        typer.echo(
            f"\n  You are the {'underdog' if underdog else 'favourite'}, so prefer the "
            f"{'higher ceiling' if underdog else 'higher floor'}:\n"
            f"  the median outcome {'loses' if underdog else 'wins'}, and variance is "
            f"{'your friend' if underdog else 'your enemy'}."
        )


@app.command("simulate")
def simulate_cmd(
    season: int = typer.Option(..., help="season"),
    week: int = typer.Option(..., help="week"),
    roster: Path = typer.Option(..., help="YAML roster spec"),
    train: str = typer.Option("2018-2025", help="seasons to train on"),
    vs: float = typer.Option(None, help="opponent's projected total, for P(win)"),
    sims: int = typer.Option(20000, help="simulation draws"),
    weeks_left: int = typer.Option(None, help="also project a season record over N weeks"),
) -> None:
    """Simulate the lineup TOTAL, not just each player.

    The quantile model gives every player a calibrated distribution, but a
    lineup total is a sum of correlated variables and cannot be read off the
    marginals. This samples the fitted curves through a Gaussian copula using
    measured correlations (QB + own pass-catcher is +0.20; everything else is
    near zero) and reports the distribution of what you would actually score.
    """
    import numpy as np
    import yaml

    from matchup_nightmares.backtest import lineup as lineup_mod
    from matchup_nightmares.features.base import FEATURE_COLUMNS, assemble_player_week
    from matchup_nightmares.models import quantile, simulate

    train_seasons = _parse_seasons(train)
    spec_raw = yaml.safe_load(roster.read_text())
    names = {n.lower() for n in list(spec_raw["starters"]) + list(spec_raw.get("bench", []))}
    spec = lineup_mod.SlotSpec(
        counts=spec_raw["slots"]["counts"],
        flex=spec_raw["slots"].get("flex", 0),
        flex_positions=tuple(spec_raw["slots"].get("flex_positions", ("WR", "TE"))),
    )

    future = season not in train_seasons and season > max(train_seasons)
    df = assemble_player_week(
        train_seasons if future else _contiguous_span(train_seasons, [season]),
        project_week=(season, week) if future else None,
        roster_overrides=(spec_raw.get("overrides") or {}) if future else None,
    )
    hist = df[df["season"].isin(train_seasons)]
    wk = df[(df["season"] == season) & (df["week"] == week)]
    mine = wk[wk["player_display_name"].str.lower().isin(names)].drop_duplicates("gsis_id")
    if mine.empty:
        typer.echo(f"no rostered players found for {season} week {week}")
        raise typer.Exit(2)

    models = quantile.fit(hist[FEATURE_COLUMNS], hist["y"])
    qpred = quantile.predict(models, mine[FEATURE_COLUMNS])
    house = mine["house_line"].to_numpy()
    mine = mine.assign(proj_points=house + qpred["q50"].to_numpy())

    chosen, _ = lineup_mod.best_lineup(mine, spec, "proj_points")
    starters = mine[mine["gsis_id"].isin(chosen)]

    corr_tot = simulate.simulate_lineup(qpred, house, mine, chosen, n_sims=sims)
    ind_tot = simulate.simulate_lineup(qpred, house, mine, chosen, n_sims=sims, correlated=False)
    s = simulate.summarise_total(corr_tot, opponent_mean=vs)

    stacked = [
        r["player_display_name"]
        for _, r in starters.iterrows()
        if r["position"] in ("WR", "TE")
        and r["team"] in set(starters.loc[starters.position == "QB", "team"])
    ]

    typer.echo(f"\n{season} week {week} — {len(chosen)} starters, {sims:,} sims\n")
    typer.echo(f"  mean total    {s['mean']:7.1f}")
    typer.echo(f"  median        {s['median']:7.1f}")
    typer.echo(f"  10th pct      {s['p10']:7.1f}   <- a bad week")
    typer.echo(f"  90th pct      {s['p90']:7.1f}   <- a good week")
    typer.echo(f"  std dev       {s['std']:7.1f}")
    typer.echo(
        f"\n  correlation effect on spread: {ind_tot.std():.2f} -> {corr_tot.std():.2f} "
        f"({100 * (corr_tot.std() / ind_tot.std() - 1):+.1f}%)"
    )
    if stacked:
        typer.echo(f"  QB stacked with: {', '.join(stacked)}")
    else:
        typer.echo("  no QB stack in this lineup")

    if vs is not None:
        p = s["p_beat_opponent"]
        verdict = "favourite" if p > 0.5 else "underdog"
        typer.echo(f"\n  P(beat {vs:.0f}) = {p:.1%}  — you are the {verdict}")
        typer.echo(
            "  As a favourite, prefer the higher floor; as an underdog, prefer the\n"
            "  higher ceiling — the same expected points can be the wrong bet."
        )

    if weeks_left:
        opp = np.full((sims, weeks_left), vs if vs is not None else s["mean"])
        weekly = np.column_stack([
            simulate.simulate_lineup(qpred, house, mine, chosen, n_sims=sims, seed=w)
            for w in range(weeks_left)
        ])
        rec = simulate.simulate_season(weekly, opp)
        typer.echo(
            f"\n  over {weeks_left} weeks vs a {opp[0, 0]:.0f}-point opponent:"
            f"\n    expected wins {rec['mean_wins']:.1f}"
            f"  (10th {rec['p10_wins']:.0f}, 90th {rec['p90_wins']:.0f})"
            f"\n    P(winning record) {rec['p_winning_record']:.1%}"
        )
        typer.echo(
            "\n  Weeks are simulated independently. That is defensible here: a player's\n"
            "  residual is NEGATIVELY autocorrelated (-0.28), so assuming streaks persist\n"
            "  would overstate a hot run, not understate it."
        )


@app.command("espn-leagues")
def espn_leagues(
    season: int = typer.Option(2026, help="fantasy season"),
) -> None:
    """List every ESPN league this account is in.

    One account is one set of cookies, and they reach every league — a second
    league does not need a second credential.
    """
    from matchup_nightmares.ingest import espn

    creds = espn.credentials_from_env()
    if not creds.present:
        typer.echo("ESPN_S2 / ESPN_SWID not set — see .env.example")
        raise typer.Exit(2)

    try:
        teams = espn.my_teams(season, creds=creds)
    except espn.ESPNError as exc:
        typer.echo(str(exc))
        raise typer.Exit(2) from exc

    typer.echo(f"{len(teams)} team(s) on this account in {season}:\n")
    typer.echo(teams[["team_name", "league_id", "team_id"]].to_string(index=False))
    typer.echo("\nsync them all with:  mn espn-sync --all")


@app.command("espn-sync")
def espn_sync(
    league_id: int = typer.Option(None, help="from your league URL; not a secret"),
    season: int = typer.Option(2026, help="fantasy season"),
    team_id: int = typer.Option(None, help="your team; omit to list the league's teams"),
    out: Path = typer.Option(None, help="write a roster YAML here"),
    all_leagues: bool = typer.Option(
        False, "--all", help="sync every league on this account to its own file"
    ),
    out_dir: Path = typer.Option(Path("config"), help="where --all writes roster files"),
) -> None:
    """Pull your ESPN roster into a roster file.

    Private leagues need ESPN_S2 and ESPN_SWID in the environment. They are
    account cookies: put them in a gitignored .env, never on the command line
    (shell history) and never in the roster file.
    """
    from matchup_nightmares.ingest import espn

    creds = espn.credentials_from_env()
    typer.echo(
        f"credentials: {'found in environment' if creds.present else 'NOT SET (public leagues only)'}"
    )

    if all_leagues:
        _sync_all_leagues(typer, espn, season, creds, out_dir)
        return

    if league_id is None:
        typer.echo("give --league-id, or --all to sync every league on the account")
        raise typer.Exit(2)

    try:
        league = espn.fetch_league(league_id, season, creds=creds)
    except espn.ESPNError as exc:
        typer.echo(f"\n{exc}")
        if not creds.present:
            typer.echo(
                "\nTo read a private league, add to a gitignored .env and re-run:\n"
                "  ESPN_S2=...\n  ESPN_SWID={...}\n"
                "Both are cookies on fantasy.espn.com while logged in."
            )
        raise typer.Exit(2) from exc

    teams = espn.list_teams(league)
    if team_id is None:
        typer.echo("\nteams in this league — re-run with --team-id:")
        typer.echo(teams.to_string(index=False))
        return

    roster, unmatched = espn.attach_gsis(espn.roster_frame(league, team_id))
    verdict, diffs = espn.describe_scoring(league)
    counts = espn.slot_counts(league)

    typer.echo(f"\n{verdict}")
    for d in diffs:
        typer.echo(f"    {d}")
    typer.echo(f"\nstarting lineup: {counts or 'unavailable'}")

    modelled = roster[roster["position"].isin(("QB", "RB", "WR", "TE"))]
    typer.echo(
        f"\nroster: {len(roster)} players, {len(modelled)} modelled "
        f"(K and DST are not)"
    )
    typer.echo(roster[["name", "position", "started", "injury_status"]].to_string(index=False))
    if unmatched:
        typer.echo(f"\nno gsis_id for: {unmatched}  (usually K/DST or an uncrosswalked rookie)")

    if out is None:
        typer.echo("\nre-run with --out config/roster_2026.yaml to write a roster file")
        return

    # Write the name `predict` will match, not ESPN's. Three sources spell the
    # same player three ways — ESPN and nflverse's stats say "Kenny Gainwell"
    # while nflverse's own 2026 roster says "Kenneth Gainwell", and it is the
    # roster that future rows are built from. Resolving through gsis_id keeps
    # the file readable and matchable at once.
    from matchup_nightmares.features.future import load_roster

    canonical = load_roster(season).set_index("gsis_id")["full_name"]
    modelled = modelled.assign(
        canonical_name=modelled["gsis_id"].map(canonical).fillna(modelled["name"])
    )

    renamed = modelled[modelled["canonical_name"] != modelled["name"]]
    if not renamed.empty:
        typer.echo("\nnames rewritten to match nflverse's roster:")
        for _, r in renamed.iterrows():
            typer.echo(f"    {r['name']!r} -> {r['canonical_name']!r}")

    off_roster = modelled[modelled["gsis_id"].isna() | ~modelled["gsis_id"].isin(canonical.index)]
    if not off_roster.empty:
        typer.echo(
            f"\n⚠ on your ESPN team but not on an active {season} NFL roster: "
            f"{off_roster['name'].tolist()}"
        )
        typer.echo("  They will not project until nflverse lists them; add an override if signed.")

    _write_roster_yaml(out, season, counts, modelled)
    typer.echo(f"\nwrote {out}")
    typer.echo(f"  uv run mn predict --season {season} --week 1 --roster {out}")


def _sync_all_leagues(typer_mod, espn, season: int, creds, out_dir: Path) -> None:
    """Write one roster file per league this account is in.

    Each league gets its own file named from the team, because leagues differ
    in scoring and lineup shape — collapsing them into one roster would apply
    one league's rules to another's players.
    """
    teams = espn.my_teams(season, creds=creds)
    out_dir.mkdir(parents=True, exist_ok=True)
    typer_mod.echo(f"\n{len(teams)} league(s) to sync\n")

    written = []
    for _, t in teams.iterrows():
        label = f"{t['team_name']} (league {t['league_id']})"
        try:
            league = espn.fetch_league(int(t["league_id"]), season, creds=creds)
            roster, unmatched = espn.attach_gsis(
                espn.roster_frame(league, int(t["team_id"]))
            )
        except espn.ESPNError as exc:
            typer_mod.echo(f"  ✗ {label}: {exc}")
            continue

        verdict, diffs = espn.describe_scoring(league)
        counts = espn.slot_counts(league)
        modelled = roster[roster["position"].isin(("QB", "RB", "WR", "TE"))]

        from matchup_nightmares.features.future import load_roster

        canonical = load_roster(season).set_index("gsis_id")["full_name"]
        modelled = modelled.assign(
            canonical_name=modelled["gsis_id"].map(canonical).fillna(modelled["name"])
        )

        path = out_dir / f"roster_{season}_{espn.slugify(t['team_name'])}.yaml"
        _write_roster_yaml(path, season, dict(counts), modelled)
        written.append((label, path, verdict, counts, len(modelled), unmatched))

        mark = "✅" if "matches" in verdict else "⚠️"
        typer_mod.echo(f"  {mark} {label}")
        typer_mod.echo(f"       {verdict}")
        typer_mod.echo(f"       lineup {counts}   {len(modelled)} modelled players")
        for d in diffs:
            typer_mod.echo(f"       {d}")
        typer_mod.echo(f"       -> {path}")

    if written:
        typer_mod.echo("\nproject each with:")
        for _label, path, *_ in written:
            typer_mod.echo(f"  uv run mn predict --season {season} --week 1 --roster {path}")


def _write_roster_yaml(out: Path, season: int, counts: dict, modelled) -> None:
    """Render a roster file from an ESPN pull.

    Written by hand rather than via yaml.dump so the comments survive — the
    caveats about K/DST and about overrides are the parts a reader needs.
    """
    flex = counts.pop("FLEX", 0) if counts else 0
    col = "canonical_name" if "canonical_name" in modelled else "name"
    starters = modelled[modelled["started"]][col].tolist()
    bench = modelled[~modelled["started"]][col].tolist()

    lines = [
        f"# Synced from ESPN league on {pd.Timestamp.now():%Y-%m-%d}.",
        "#",
        "# K and DST are omitted — the model does not cover them.",
        "# Re-running espn-sync overwrites this file, including any overrides.",
        "",
        f"season: {season}",
        "",
        "slots:",
        "  counts:",
    ]
    for pos, n in (counts or {"QB": 1, "RB": 2, "WR": 2, "TE": 1}).items():
        lines.append(f"    {pos}: {n}")
    lines += [
        f"  flex: {flex}",
        "  flex_positions: [RB, WR, TE]",
        "",
        "starters:",
        *[f"  - {n}" for n in starters],
        "",
        "bench:",
        *[f"  - {n}" for n in bench],
        "",
        "# Teams nflverse has not published yet (late signings, trades):",
        "# overrides:",
        "#   Some Player: NYG",
        "",
    ]
    out.write_text("\n".join(lines))


@app.command("predict")
def predict(
    season: int = typer.Option(..., help="season to predict (must be unplayed)"),
    week: int = typer.Option(..., help="week to predict"),
    roster: Path = typer.Option(None, help="optional YAML roster to filter to"),
    train: str = typer.Option("2018-2025", help="seasons to train on"),
    top: int = typer.Option(30, help="players to show when no roster is given"),
    window: int = typer.Option(3, help="trailing feature window, in games"),
) -> None:
    """Project a week that has NOT been played yet.

    Unlike `project`, which replays a completed week, this builds placeholder
    rows from the published roster and schedule. Trailing form carries across
    the offseason, so a season opener is projectable for veterans — but every
    rookie falls back to the position median and is flagged NO HISTORY.
    """
    import yaml

    from matchup_nightmares.backtest import lineup as lineup_mod
    from matchup_nightmares.features.base import FEATURE_COLUMNS, assemble_player_week
    from matchup_nightmares.features.future import FutureDataError
    from matchup_nightmares.models import quantile
    from matchup_nightmares.report import terminal

    train_seasons = _parse_seasons(train)
    if season in train_seasons:
        typer.echo(f"refusing to predict {season}: it is in the training seasons")
        raise typer.Exit(2)

    overrides = {}
    if roster is not None:
        overrides = yaml.safe_load(roster.read_text()).get("overrides") or {}

    try:
        df = assemble_player_week(
            train_seasons, window=window, project_week=(season, week),
            roster_overrides=overrides,
        )
    except FutureDataError as exc:
        typer.echo(f"cannot predict {season} week {week}: {exc}")
        raise typer.Exit(2) from exc

    hist = df[df["season"].isin(train_seasons)]
    fut = df[(df["season"] == season) & (df["week"] == week)].copy()
    typer.echo(f"train: {len(hist):,} played rows   predicting: {len(fut):,} rows")

    models = quantile.fit(hist[FEATURE_COLUMNS], hist["y"])
    qpred = quantile.predict(models, fut[FEATURE_COLUMNS])
    summary = quantile.summarise(qpred, fut["house_line"].to_numpy())
    preds = pd.concat([fut.reset_index(drop=True), summary.reset_index(drop=True)], axis=1)

    if roster is None:
        terminal.render(
            terminal.projection_table(
                preds, title=f"{season} week {week} — projected, top {top}", limit=top
            )
        )
        _predict_caveats(typer, preds)
        return

    spec_raw = yaml.safe_load(roster.read_text())
    names = list(spec_raw["starters"]) + list(spec_raw.get("bench", []))
    wanted = {n.lower() for n in names}
    mine = preds[preds["player_display_name"].str.lower().isin(wanted)].copy()

    found = {n.lower() for n in mine["player_display_name"]}
    missing = sorted(n for n in names if n.lower() not in found)
    if missing:
        typer.echo(f"\n⚠ {len(missing)} name(s) did not resolve on the {season} roster:")
        for name, suggestions in _suggest_names(missing, preds["player_display_name"]):
            hint = f"  did you mean: {', '.join(suggestions)}" if suggestions else "  (no close match)"
            typer.echo(f"    {name!r}{hint}")
        typer.echo("  Fix the roster file and re-run — these players are NOT in the lineup below.\n")
    if mine.empty:
        typer.echo("no rostered players could be resolved")
        raise typer.Exit(2)

    spec = lineup_mod.SlotSpec(
        counts=spec_raw["slots"]["counts"],
        flex=spec_raw["slots"].get("flex", 0),
        flex_positions=tuple(spec_raw["slots"].get("flex_positions", ("WR", "TE"))),
    )
    chosen, _ = lineup_mod.best_lineup(mine, spec, "proj_points")
    slot_map = lineup_mod.assign_slots(mine, spec, chosen)
    starters = mine[mine["gsis_id"].isin(chosen)].sort_values("proj_points", ascending=False)
    starters = starters.assign(slot=starters["gsis_id"].map(slot_map))
    bench = mine[~mine["gsis_id"].isin(chosen)].sort_values("proj_points", ascending=False)

    terminal.render(
        terminal.projection_table(mine, title=f"Your roster — {season} week {week} (projected)"),
        terminal.lineup_panel(starters, bench),
    )
    _predict_caveats(typer, mine)


def _suggest_names(missing: list[str], candidates) -> list[tuple[str, list[str]]]:
    """Closest roster names for entries that did not resolve.

    Roster files are typed by hand, and the failures are almost always
    punctuation or a suffix — 'AJ Brown' for 'A.J. Brown', 'Kenneth Walker' for
    'Kenneth Walker III'. Listing the name as missing without a suggestion
    leaves the user to guess nflverse's exact spelling.
    """
    import difflib

    pool = sorted(set(candidates))
    # Match on surname-ish tokens too, so a suffix or initial-dot does not hide
    # an otherwise obvious hit.
    normalised = {c: c.lower().replace(".", "").replace("'", "") for c in pool}

    out = []
    for name in missing:
        key = name.lower().replace(".", "").replace("'", "")
        close = difflib.get_close_matches(key, list(normalised.values()), n=3, cutoff=0.72)
        hits = [c for c, norm in normalised.items() if norm in close]
        if not hits:
            surname = key.split()[-1] if key.split() else key
            hits = [c for c, norm in normalised.items() if surname and surname in norm][:3]
        out.append((name, hits[:3]))
    return out


def _predict_caveats(typer_mod, preds) -> None:
    """State plainly what a future projection cannot know."""
    n_fallback = int(preds["used_position_fallback"].sum())
    typer_mod.echo(
        f"\n{n_fallback} of {len(preds)} players have no NFL history and are projected at the\n"
        f"position median — rookies are guesses, not reads. Trailing form comes from last\n"
        f"season, so a player who changed teams carries usage earned in a different offence."
    )


@app.command("review")
def review(
    season: int = typer.Option(..., help="season to review"),
    roster: Path = typer.Option(..., help="YAML roster spec"),
    week: int = typer.Option(None, help="one week; omit for a season rollup"),
    train: str = typer.Option("2018-2023", help="training seasons"),
    with_scheme: bool = typer.Option(False, help="attach opponent coverage (large download)"),
    window: int = typer.Option(3, help="trailing feature window, in games"),
) -> None:
    """Look back: what we projected, what happened, and against whom."""
    import yaml
    from rich.console import Console

    from matchup_nightmares.backtest import lineup as lineup_mod
    from matchup_nightmares.backtest import splits
    from matchup_nightmares.features.base import FEATURE_COLUMNS, assemble_player_week
    from matchup_nightmares.models import quantile
    from matchup_nightmares.report import review as review_mod

    train_seasons = _parse_seasons(train)
    if season in train_seasons:
        typer.echo(f"refusing to review {season}: it is in the training seasons")
        raise typer.Exit(2)

    spec_raw = yaml.safe_load(roster.read_text())
    names = {n.lower() for n in list(spec_raw["starters"]) + list(spec_raw.get("bench", []))}
    spec = lineup_mod.SlotSpec(
        counts=spec_raw["slots"]["counts"],
        flex=spec_raw["slots"].get("flex", 0),
        flex_positions=tuple(spec_raw["slots"].get("flex_positions", ("WR", "TE"))),
    )

    df = assemble_player_week(
        _contiguous_span(train_seasons, [season]), window=window, with_scheme=with_scheme
    )
    tr, te = splits.season_split(df, train_seasons, [season])

    models = quantile.fit(tr[FEATURE_COLUMNS], tr["y"])
    qpred = quantile.predict(models, te[FEATURE_COLUMNS])
    summary = quantile.summarise(qpred, te["house_line"].to_numpy())
    preds = pd.concat([te.reset_index(drop=True), summary.reset_index(drop=True)], axis=1)

    mine = preds[preds["player_display_name"].str.lower().isin(names)].copy()
    if mine.empty:
        typer.echo(f"no rostered players found in {season}")
        raise typer.Exit(2)

    console = Console()

    if week is not None:
        wk = mine[mine["week"] == week]
        if wk.empty:
            typer.echo(f"no rostered players played in {season} week {week}")
            raise typer.Exit(2)
        started, _ = lineup_mod.best_lineup(wk, spec, "proj_points")
        console.print(review_mod.weekly_review(wk, set(started), show_scheme=with_scheme))
        console.print()
        console.print(review_mod.bench_summary(wk, set(started), spec))
        return

    console.print(review_mod.season_review(mine))
    console.print()
    if with_scheme:
        console.print(review_mod.scheme_diagnostic(mine))


@app.command("lineup-backtest")
def lineup_backtest(
    roster: Path = typer.Option(..., help="YAML roster spec (see config/roster_2025.yaml)"),
    train: str = typer.Option("2018-2023", help="training seasons"),
    window: int = typer.Option(3, help="trailing feature window, in games"),
) -> None:
    """Replay a real roster: would the model have set a better lineup?"""
    import yaml

    from matchup_nightmares.backtest import lineup, splits
    from matchup_nightmares.features.base import FEATURE_COLUMNS, assemble_player_week
    from matchup_nightmares.models import quantile

    spec_raw = yaml.safe_load(roster.read_text())
    season = int(spec_raw["season"])
    train_seasons = _parse_seasons(train)
    if season in train_seasons:
        typer.echo(f"refusing to replay {season}: it is in the training seasons {train_seasons}")
        raise typer.Exit(2)

    spec = lineup.SlotSpec(
        counts=spec_raw["slots"]["counts"],
        flex=spec_raw["slots"].get("flex", 0),
        flex_positions=tuple(spec_raw["slots"].get("flex_positions", ("WR", "TE"))),
    )
    starter_names = list(spec_raw["starters"])
    all_names = starter_names + list(spec_raw.get("bench", []))

    df = assemble_player_week(_contiguous_span(train_seasons, [season]), window=window)

    # Resolve names once, against the season being replayed.
    season_rows = df[df["season"] == season]
    name_to_id, missing = {}, []
    for name in all_names:
        hit = season_rows[season_rows["player_display_name"].str.lower() == name.lower()]
        if hit.empty:
            missing.append(name)
        else:
            name_to_id[name] = hit["gsis_id"].iloc[0]
    if missing:
        typer.echo(f"could not resolve in {season}: {missing}")
        raise typer.Exit(2)

    roster_ids = {gid: nm for nm, gid in name_to_id.items()}
    starter_ids = [name_to_id[n] for n in starter_names]

    tr, te = splits.season_split(df, train_seasons, [season])
    models = quantile.fit(tr[FEATURE_COLUMNS], tr["y"])
    qpred = quantile.predict(models, te[FEATURE_COLUMNS])
    summary = quantile.summarise(qpred, te["house_line"].to_numpy())

    preds = pd.concat([te.reset_index(drop=True), summary.reset_index(drop=True)], axis=1)

    report = lineup.run_lineup_backtest(preds, roster_ids, starter_ids, spec, season)
    stats = lineup.summarise_lineup_backtest(report)

    typer.echo(f"\n--- {season}: {', '.join(starter_names)} ---")
    typer.echo(
        report[
            ["week", "avail", "slots", "starters_up", "literal_pts", "naive_pts",
             "model_pts", "hindsight_pts", "model_vs_naive"]
        ].to_string(index=False)
    )
    typer.echo(
        f"\nliteral   {stats['literal_total']:8.1f}   (named starters only; under-fills on byes)"
        f"\nnaive     {stats['naive_total']:8.1f}   <- the honest baseline"
        f"\nmodel     {stats['model_total']:8.1f}   ({stats['model_gain']:+.1f} vs naive)"
        f"\nhindsight {stats['hindsight_total']:8.1f}   ({stats['winnable_gain']:+.1f} was winnable)"
    )
    if stats["winnable_gain"] > 0:
        typer.echo(f"\nmodel captured {stats['pct_of_winnable']:.0%} of the winnable gap")
    typer.echo(
        f"weeks better/worse/tied vs naive: "
        f"{stats['weeks_model_better']}/{stats['weeks_model_worse']}/{stats['weeks_tied']}"
    )


@app.command("quantile")
def quantile_cmd(
    train: str = typer.Option("2018-2023", help="training seasons"),
    test: str = typer.Option("2024-2025", help="test seasons"),
    window: int = typer.Option(3, help="trailing feature window, in games"),
    boom: float = typer.Option(5.0, help="points above the line that counts as a boom"),
    bust: float = typer.Option(-5.0, help="points below the line that counts as a bust"),
) -> None:
    """Fit conditional quantiles and check whether the distribution is honest."""
    from matchup_nightmares.backtest import calibration, splits
    from matchup_nightmares.features.base import FEATURE_COLUMNS, assemble_player_week
    from matchup_nightmares.models import quantile

    train_seasons, test_seasons = _parse_seasons(train), _parse_seasons(test)
    df = assemble_player_week(_contiguous_span(train_seasons, test_seasons), window=window)
    tr, te = splits.season_split(df, train_seasons, test_seasons)
    typer.echo(f"train: {len(tr):,} rows   test: {len(te):,} rows")

    models = quantile.fit(tr[FEATURE_COLUMNS], tr["y"])
    qpred = quantile.predict(models, te[FEATURE_COLUMNS])
    actual = te["y"].to_numpy()

    crossed = quantile.crossing_rate(models, te[FEATURE_COLUMNS])
    typer.echo(f"quantile crossing before repair: {crossed:.1%} of rows")

    report = calibration.calibration_report(actual, qpred)
    typer.echo("\n--- calibration (empirical should track nominal) ---")
    typer.echo(report["coverage"].to_string(index=False))
    typer.echo("\n--- central intervals ---")
    typer.echo(report["intervals"].to_string(index=False))
    typer.echo("\n--- pinball loss (lower is better) ---")
    typer.echo(report["pinball"].to_string(index=False))

    # The median quantile doubles as a point predictor, so it can be scored
    # against the same baseline as the other models.
    line = te["house_line"].to_numpy()
    pts = te["fantasy_points_ppr"].to_numpy()
    import numpy as np

    med_mae = float(np.mean(np.abs(line + qpred["q50"].to_numpy() - pts)))
    typer.echo(
        f"\nmedian-as-point-estimate MAE: {med_mae:.4f}"
        f"   (naive {float(np.mean(np.abs(line - pts))):.4f})"
    )

    summary = quantile.summarise(qpred, line, boom=boom, bust=bust)
    typer.echo(f"\nmean P(over line) {summary.p_over_line.mean():.3f}"
               f"   mean P(boom>+{boom:g}) {summary.p_boom.mean():.3f}"
               f"   mean P(bust<{bust:g}) {summary.p_bust.mean():.3f}")


@app.command()
def ablate(
    train: str = typer.Option("2018-2023", help="training seasons"),
    test: str = typer.Option("2024-2025", help="test seasons"),
    window: int = typer.Option(3, help="trailing feature window, in games"),
) -> None:
    """Measure what each feature group is actually contributing."""
    from matchup_nightmares.backtest import ablation
    from matchup_nightmares.features import availability, base, defense
    from matchup_nightmares.models import gbm, linear

    train_seasons, test_seasons = _parse_seasons(train), _parse_seasons(test)
    df = base.assemble_player_week(_contiguous_span(train_seasons, test_seasons), window=window)

    groups = {
        "nflverse_trail": list(base.NFLVERSE_TRAILING.values()),
        "pff": list(base.PFF_TRAILING.values()),
        "pff_rush": list(base.PFF_RUSH_TRAILING.values()),
        "pff_pass": list(base.PFF_PASS_TRAILING.values()),
        "nflverse_pass": list(base.NFLVERSE_PASSING_TRAILING.values()),
        "vegas": list(base.GAME_CONTEXT),
        "defense": list(defense.DEFENSE_FEATURES),
        "availability": list(availability.AVAILABILITY_FEATURES),
        "residual_momentum": list(base.RESIDUAL_MOMENTUM),

    }
    core = [c for c in base.FEATURE_COLUMNS if not any(c in g for g in groups.values())]

    result = ablation.run_ablation(
        df, train_seasons, test_seasons, base.FEATURE_COLUMNS, groups, core, [linear, gbm]
    )

    for variant in ["naive", "all_features", "core_only", "leave_one_out", "core_plus_one"]:
        chunk = result[result["variant"] == variant]
        if chunk.empty:
            continue
        typer.echo(f"\n--- {variant} ---")
        typer.echo(chunk.drop(columns=["variant"]).to_string(index=False))

    typer.echo(
        "\nleave_one_out: positive delta = removing it HURT, so the group was earning its place."
        "\ncore_plus_one: lower mae = the group stands on its own."
    )


@app.command()
def backtest(
    train: str = typer.Option("2018-2020", help="training seasons"),
    test: str = typer.Option("2021", help="test seasons, scored week by week"),
    report: str = typer.Option("receiving_summary", help="PFF report to join"),
    window: int = typer.Option(3, help="trailing feature window, in games"),
    house_window: int = typer.Option(None, help="house-line window (default: 8)"),
    prev_decay: int = typer.Option(None, help="games until last season stops counting (default: 5)"),
    metric: str = typer.Option("mae", help="metric to show in the weekly table"),
) -> None:
    """Train naive/linear/gbm on the residual and score each test week."""
    from matchup_nightmares.backtest import splits
    from matchup_nightmares.features.base import FEATURE_COLUMNS, assemble_player_week
    from matchup_nightmares.models import gbm, linear, naive

    train_seasons = _parse_seasons(train)
    test_seasons = _parse_seasons(test)

    from matchup_nightmares.features.base import PREV_SEASON_DECAY

    df = assemble_player_week(
        _contiguous_span(train_seasons, test_seasons), report=report, window=window,
        house_window=house_window,
        prev_decay=PREV_SEASON_DECAY if prev_decay is None else prev_decay,
    )
    dropped = df.attrs.get("dropped_undefined_house_line", 0)
    if dropped:
        typer.echo(
            f"dropped {dropped} rows with no computable house line "
            f"(first week of the earliest season has no prior games)\n"
        )

    tr, te = splits.season_split(df, train_seasons, test_seasons)
    typer.echo(f"train: {len(tr):,} rows {train_seasons}   test: {len(te):,} rows {test_seasons}")

    X_tr, y_tr = tr[FEATURE_COLUMNS], tr["y"]
    X_te = te[FEATURE_COLUMNS]

    predictions = {}
    for mod in (naive, linear, gbm):
        predictions[mod.NAME] = mod.predict(mod.fit(X_tr, y_tr), X_te)

    result = splits.weekly_report(te, predictions)

    typer.echo(f"\n--- {metric.upper()} by week (points space; lower is better) ---")
    typer.echo(splits.pivot_for_display(result, metric=metric).to_string(index=False))

    typer.echo("\n--- pooled ---")
    pooled = result[result["week"] == "ALL"]
    typer.echo(pooled.to_string(index=False))

    best = pooled.loc[pooled["mae"].idxmin(), "model"]
    base = float(pooled.loc[pooled["model"] == "naive", "mae"].iloc[0])
    lift = base - float(pooled["mae"].min())
    typer.echo(
        f"\nbest by MAE: {best}"
        + (f" ({lift:+.3f} pts vs naive)" if best != "naive" else " — nothing beat the house line")
    )


if __name__ == "__main__":
    app()
