"""Matchup Nightmares — weekly dashboard.

    uv run --extra gui streamlit run app/dashboard.py

Four panes, in the order a Sunday morning actually goes:

1. **Matchup**    who you play, both sides simulated, honest win probability
2. **Lineup**     candidate lineups ranked by floor, ceiling and P(win)
3. **Models**     what each model says about the same lineup, and where they disagree
4. **Waivers**    who would actually improve the starting lineup

Everything expensive is cached. Streamlit re-runs this script top to bottom on
every widget change, and assembling eight seasons of features takes far too long
to do that.
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from matchup_nightmares.backtest.lineup import assign_slots, best_lineup
from matchup_nightmares.features.base import FEATURE_COLUMNS
from matchup_nightmares.ingest import espn
from matchup_nightmares.models import ensemble, waiver
from matchup_nightmares.models import matchup as mu
from matchup_nightmares.report import appdata

st.set_page_config(page_title="Matchup Nightmares", page_icon="🏈", layout="wide")

TRAIN = tuple(range(2018, 2026))
SIMS = 10_000


# --- cached loaders ----------------------------------------------------------

@st.cache_data(show_spinner="Reading your leagues…")
def _my_teams(season: int) -> pd.DataFrame:
    return espn.my_teams(season)


@st.cache_data(show_spinner="Loading league settings…")
def _context(league_id: int, team_id: int, season: int, week: int):
    return appdata.load_league_context(league_id, team_id, season, week)


@st.cache_resource(show_spinner="Building features and fitting models (one-off, ~1 min)…")
def _frame(season: int, week: int):
    return appdata.load_frame(season, week, TRAIN)


@st.cache_data(show_spinner="Projecting rosters…")
def _roster(
    _league: dict, league_id: int, team_id: int, season: int, week: int, _models
) -> pd.DataFrame:
    """Project one team's roster.

    ``league_id`` is passed explicitly even though ``_league`` already contains
    it, because Streamlit does not hash underscore-prefixed arguments. Without
    it the cache key was (team_id, season, week) with no league in it at all —
    and team ids repeat across leagues. Two of these leagues have a week-1
    opponent with team id 7, which is also the id of one of the owned teams, so
    whichever league loaded first won and the other silently showed its roster.
    """
    got = _league.get("id")
    if got is not None and int(got) != int(league_id):
        raise ValueError(
            f"league payload is for {got}, not {league_id} — the cache key and "
            f"the data have diverged."
        )
    _hist, wk, _m = _frame(season, week)
    return appdata.project_roster(_league, team_id, wk, _models)


@st.cache_data(show_spinner="Projecting the waiver wire…")
def _free_agents(league_id: int, season: int, week: int, _models) -> pd.DataFrame:
    _hist, wk, _m = _frame(season, week)
    return appdata.project_free_agents(league_id, season, wk, _models)


# --- sidebar -----------------------------------------------------------------

st.sidebar.title("🏈 Matchup Nightmares")

if not espn.credentials_from_env().present:
    st.error(
        "ESPN_S2 / ESPN_SWID are not set. Copy `.env.example` to `.env` and fill "
        "them in — see the README for where to find the cookies."
    )
    st.stop()

season = st.sidebar.number_input("Season", 2024, 2030, 2026, step=1)

try:
    teams = _my_teams(season)
except espn.ESPNError as exc:
    st.error(f"Could not list your leagues: {exc}")
    st.stop()

label = st.sidebar.selectbox(
    "League", teams["team_name"].tolist(),
    help="Every league on your ESPN account. The same claim can be worth far "
         "more in one than another.",
)
row = teams[teams["team_name"] == label].iloc[0]
league_id, team_id = int(row["league_id"]), int(row["team_id"])

@st.cache_data(ttl=3600, show_spinner=False)
def _next_week(season: int) -> int:
    """The first week nflverse has no results for — the one you are setting."""
    played = appdata.played_weeks(season)
    return min(max(played) + 1, 18) if played else 1


week = st.sidebar.number_input(
    "Week", 1, 18, _next_week(season), step=1,
    help="Defaults to the next unplayed week. Past weeks show what the model "
         "would have said, not what you did.",
)
sims = st.sidebar.select_slider("Simulations", [2000, 5000, 10000, 20000, 50000], SIMS)

ctx = _context(league_id, team_id, season, week)
hist, wk_rows, models = _frame(season, week)

st.sidebar.divider()
if "matches" in ctx.scoring_verdict:
    st.sidebar.success("Scoring matches the model (full PPR)")
else:
    st.sidebar.warning(ctx.scoring_verdict)
    for d in ctx.scoring_diffs:
        st.sidebar.caption(d)
st.sidebar.caption(f"Lineup: {ctx.spec.counts} + {ctx.spec.flex} FLEX")

mine_all = _roster(ctx.raw, league_id, team_id, season, week, models)
# Out, doubtful, suspended and IR players cannot be started, and the projection
# has no idea they are hurt — so they leave the pool before anything is chosen.
out_now = mine_all[mine_all["unavailable"]]
mine = mine_all[~mine_all["unavailable"]].reset_index(drop=True)
if mine.empty:
    st.error("None of your rostered players have a projection for this week.")
    st.stop()

my_ids, _ = best_lineup(mine, ctx.spec, "proj_points")
my_feats, my_line = mine[FEATURE_COLUMNS], mine["house_line"].to_numpy()

opp = pd.DataFrame()
opp_totals = None
if ctx.opponent_id is not None:
    opp = _roster(ctx.raw, league_id, ctx.opponent_id, season, week, models)
    opp = opp[~opp["unavailable"]].reset_index(drop=True)
    if not opp.empty:
        opp_ids, _ = best_lineup(opp, ctx.spec, "proj_points")
        opp_totals = mu.simulate_side(
            ensemble.quantile.predict(models["quantile"].fitted, opp[FEATURE_COLUMNS]),
            opp["house_line"].to_numpy(), opp, opp_ids, sims, seed=999,
        )

my_totals = mu.simulate_side(
    ensemble.quantile.predict(models["quantile"].fitted, my_feats),
    my_line, mine, my_ids, sims, seed=0,
)

tab_matchup, tab_lineup, tab_models, tab_waivers = st.tabs(
    ["⚔️ Matchup", "📋 Lineup", "🔬 Models", "🔁 Waivers"]
)


# --- 1. matchup --------------------------------------------------------------

with tab_matchup:
    st.header(f"{ctx.team_name}  vs  {ctx.opponent_name or '—'}")

    if opp_totals is None:
        st.info("No opponent scheduled for this week, so only your own total is shown.")
        st.metric("Projected total", f"{my_totals.mean():.1f}")
    else:
        h2h = mu.head_to_head(my_totals, opp_totals)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("P(win)", f"{h2h['p_win']:.1%}")
        c2.metric("You", f"{h2h['my_mean']:.1f}", f"± {h2h['my_std']:.1f}")
        c3.metric("Them", f"{h2h['their_mean']:.1f}", f"± {h2h['their_std']:.1f}")
        c4.metric("Margin", f"{h2h['margin_mean']:+.1f}", f"± {h2h['margin_std']:.1f}")

        st.caption(
            f"The margin's spread (±{h2h['margin_std']:.1f}) is wider than either side's — "
            f"both totals move. Comparing against their average alone would make this look "
            f"more settled than it is."
        )

        both = pd.concat([
            pd.DataFrame({"points": my_totals, "side": ctx.team_name}),
            pd.DataFrame({"points": opp_totals, "side": ctx.opponent_name}),
        ])
        st.altair_chart(
            alt.Chart(both).transform_density(
                "points", as_=["points", "density"], groupby=["side"],
            ).mark_area(opacity=0.45).encode(
                x=alt.X("points:Q", title="team total"),
                y=alt.Y("density:Q", title=None),
                color=alt.Color("side:N", title=None),
            ).properties(height=260),
            use_container_width=True,
        )

        margin = my_totals - opp_totals
        st.altair_chart(
            alt.Chart(pd.DataFrame({"margin": margin})).mark_bar().encode(
                x=alt.X("margin:Q", bin=alt.Bin(maxbins=60), title="your points minus theirs"),
                y=alt.Y("count()", title="simulations"),
                color=alt.condition(
                    alt.datum.margin > 0, alt.value("#55A868"), alt.value("#C44E52")
                ),
            ).properties(height=220),
            use_container_width=True,
        )

    st.subheader("Your starters")
    slots = assign_slots(mine, ctx.spec, my_ids)
    starters = mine[mine["gsis_id"].isin(my_ids)].assign(
        slot=lambda d: d["gsis_id"].map(slots)
    ).sort_values("proj_points", ascending=False)
    st.dataframe(
        starters[["slot", "player_display_name", "position", "team",
                  "opponent_team", "proj_points", "injury_status"]]
        .rename(columns={"player_display_name": "player", "proj_points": "proj"})
        .round(1),
        hide_index=True, use_container_width=True,
    )


# --- 2. lineup ---------------------------------------------------------------

@st.cache_data(ttl=3600, show_spinner=False)
def _kickoffs(season: int, week: int) -> dict[str, str]:
    return appdata.kickoffs(season, week)


SLOT_ORDER = {"QB": 0, "RB": 1, "WR": 2, "TE": 3, "FLEX": 4}

with tab_lineup:
    st.header("Start / sit")
    slots = assign_slots(mine, ctx.spec, my_ids)
    kick = _kickoffs(season, week)
    band = ensemble.quantile.summarise(
        ensemble.quantile.predict(models["quantile"].fitted, my_feats), my_line
    )
    board = mine.drop(columns=["floor_p10", "ceiling_p90"], errors="ignore").assign(
        floor_p10=band["floor_p10"].to_numpy(),
        ceiling_p90=band["ceiling_p90"].to_numpy(),
    )
    board = board.assign(
        slot=mine["gsis_id"].map(slots).fillna("BENCH"),
        kickoff=mine["team"].map(kick).fillna(""),
    )
    board["start"] = board["slot"] != "BENCH"
    espn_start = board.get("espn_started", pd.Series(False, index=board.index)).fillna(False)
    board["action"] = ""
    board.loc[board["start"] & ~espn_start, "action"] = "▲ START"
    board.loc[~board["start"] & espn_start, "action"] = "▼ SIT"
    board["_order"] = board["slot"].map(SLOT_ORDER).fillna(9)
    board = board.sort_values(["_order", "proj_points"], ascending=[True, False])

    changes = int((board["action"] != "").sum())
    thursday = board[board["kickoff"].str.startswith("Thu") & board["start"]]
    c1, c2 = st.columns(2)
    c1.metric("Changes vs your ESPN lineup", changes)
    c2.metric("Starters who lock Thursday", len(thursday))
    if len(thursday):
        st.warning(
            "**Decide these first — they lock at Thursday kickoff:** "
            + ", ".join(f"{r.player_display_name} ({r.team})" for r in thursday.itertuples())
        )

    if len(out_now):
        st.error(
            "**Cannot start — ruled out:** "
            + ", ".join(f"{r.player_display_name} ({r.injury_status})" for r in out_now.itertuples())
            + ". Removed from every lineup and simulation on this page."
        )

    injured = board[board["start"] & board["injury_status"].fillna("ACTIVE").ne("ACTIVE")]
    if len(injured):
        st.error(
            "**Starting a questionable player** — the projection does not know "
            "about it, so check the news before kickoff: "
            + ", ".join(f"{r.player_display_name} ({r.injury_status})" for r in injured.itertuples())
        )

    st.dataframe(
        board[["action", "slot", "player_display_name", "position", "team", "kickoff",
               "proj_points", "floor_p10", "ceiling_p90", "injury_status"]]
        .rename(columns={"player_display_name": "player", "position": "pos",
                         "proj_points": "proj", "floor_p10": "floor",
                         "ceiling_p90": "ceiling", "injury_status": "injury"}),
        hide_index=True, use_container_width=True,
        column_config={c: st.column_config.NumberColumn(format="%.1f")
                       for c in ("proj", "floor", "ceiling")},
    )
    st.caption(
        "▲ START / ▼ SIT mark where the model's lineup differs from what ESPN "
        "currently has set. Kickers, defences and players with no projection "
        "(rookies without NFL snaps) are not shown — set those yourself."
    )

    st.divider()
    st.header("Lineup options")
    st.caption(
        "Ordered by how little projection each swap gives up — a decision is only "
        "live when two players project similarly."
    )

    swaps = st.slider("Bench swaps to consider", 1, 3, 2)
    options = mu.candidate_lineups(mine, ctx.spec, max_swaps=swaps, limit=12)
    results = mu.compare_lineups(
        ensemble.quantile.predict(models["quantile"].fitted, my_feats),
        my_line, mine, options, opponent_totals=opp_totals, n_sims=sims,
    )

    # P(win) is carried as a percentage, not a fraction: the column format
    # appends "%", so a 0.47 rendered as "0.5%" and read as a hopeless week.
    tbl = pd.DataFrame([{
        "lineup": o.label, "mean": o.mean, "floor": o.floor_p10,
        "ceiling": o.ceiling_p90,
        "P(win)": None if o.p_win is None else 100 * o.p_win,
    } for o in results])

    st.dataframe(
        tbl.round(3), hide_index=True, use_container_width=True,
        column_config={"P(win)": st.column_config.NumberColumn(format="%.1f%%")}
        if tbl["P(win)"].notna().any() else None,
    )

    st.altair_chart(
        alt.Chart(tbl).mark_circle(size=180, opacity=0.85).encode(
            x=alt.X("floor:Q", title="floor (10th percentile)",
                    scale=alt.Scale(zero=False)),
            y=alt.Y("ceiling:Q", title="ceiling (90th percentile)",
                    scale=alt.Scale(zero=False)),
            color=alt.Color("P(win):Q", scale=alt.Scale(scheme="viridis"))
            if tbl["P(win)"].notna().any() else alt.Color("mean:Q"),
            tooltip=["lineup", "mean", "floor", "ceiling", "P(win)"],
        ).properties(height=340),
        use_container_width=True,
    )

    picks = mu.recommend(results)
    cols = st.columns(len(picks))
    for col, (objective, opt) in zip(cols, picks.items(), strict=True):
        col.metric(objective, opt.label.split("  (")[0])

    if len({id(o) for o in picks.values()}) == 1:
        st.success("Every objective agrees — no trade-off to make this week.")
    elif opp_totals is not None:
        underdog = mu.head_to_head(my_totals, opp_totals)["p_win"] < 0.5
        st.info(
            f"You are the **{'underdog' if underdog else 'favourite'}**, so prefer the "
            f"**{'higher ceiling' if underdog else 'higher floor'}**: the median outcome "
            f"{'loses' if underdog else 'wins'}, and variance is "
            f"{'your friend' if underdog else 'your enemy'}."
        )


# --- 3. models ---------------------------------------------------------------

with tab_models:
    st.header("What each model says")
    st.caption(
        "Only the quantile model fits a distribution. Linear and GBM are point "
        "predictors, given a distribution here by bootstrapping their own training "
        "residuals — the same spread for every player, which is exactly the "
        "limitation worth seeing."
    )

    comp = ensemble.compare_models(
        models, my_feats, my_line, mine, my_ids,
        opponent_totals=opp_totals, n_sims=sims,
    )
    st.dataframe(comp.round(3), hide_index=True, use_container_width=True)

    melted = comp.melt(
        id_vars=["model"], value_vars=["floor_p10", "median", "ceiling_p90"],
        var_name="statistic", value_name="points",
    )
    st.altair_chart(
        alt.Chart(melted).mark_bar().encode(
            x=alt.X("points:Q", scale=alt.Scale(zero=False)),
            y=alt.Y("model:N", title=None),
            color=alt.Color("statistic:N", title=None),
            yOffset="statistic:N",
            tooltip=["model", "statistic", "points"],
        ).properties(height=240),
        use_container_width=True,
    )

    spread = comp.set_index("model")["std"]
    if "quantile" in spread and len(spread) > 1:
        others = spread.drop("quantile").mean()
        delta = 100 * (spread["quantile"] / others - 1)
        st.metric(
            "Quantile spread vs bootstrapped",
            f"{spread['quantile']:.1f}",
            f"{delta:+.1f}% vs {others:.1f}",
            help="A fitted per-player spread against one constant empirical spread.",
        )

    st.subheader("Where the models disagree on who to start")
    picks = ensemble.model_lineups(models, my_feats, my_line, mine, ctx.spec)
    contested = picks[~picks["unanimous"]]
    if contested.empty:
        st.success("All models start the same players — this lineup is not close.")
    else:
        st.warning(f"{len(contested)} player(s) contested. Those are the live decisions.")
        st.dataframe(contested, hide_index=True, use_container_width=True)
    with st.expander("Full comparison"):
        st.dataframe(picks, hide_index=True, use_container_width=True)


# --- 4. waivers --------------------------------------------------------------

with tab_waivers:
    st.header("Waiver targets")
    st.caption(
        "Ranked by how much each would improve your **starting lineup**, net of the "
        "player you would drop — not by projection. A high projection behind a "
        "better starter is worth nothing."
    )

    need = waiver.positional_need(mine, ctx.spec)
    st.subheader("Where the lineup is weakest")
    st.dataframe(
        need[["position", "n", "weakest_player", "weakest", "mean"]].round(1),
        hide_index=True, use_container_width=True,
    )

    with st.spinner("Valuing the waiver wire…"):
        fa = _free_agents(league_id, season, week, models)

    if fa.empty:
        st.info("No available players could be projected for this week.")
    else:
        targets = waiver.rank_waivers(mine, fa, ctx.spec, limit=25)
        rows = pd.DataFrame([{
            "player": t.name, "pos": t.position, "team": t.team,
            "proj": t.proj_points, "floor": t.floor_p10, "ceiling": t.ceiling_p90,
            "owned %": t.percent_owned, "lineup gain": t.lineup_gain,
            "would start": t.would_start, "injury": t.injury_status,
        } for t in targets])

        st.dataframe(
            rows.round(1), hide_index=True, use_container_width=True,
            column_config={
                "lineup gain": st.column_config.ProgressColumn(
                    "lineup gain", min_value=0.0,
                    max_value=float(max(rows["lineup gain"].max(), 1.0)),
                    format="%.1f",
                )
            },
        )

        real = [t for t in targets if t.worth_a_claim]
        if real:
            best = real[0]
            st.success(
                f"**Claim {best.name}** ({best.position}) — "
                f"+{best.lineup_gain:.1f} points a week to your starting lineup. "
                f"Drop **{best.drop_candidate}**."
            )
            if best.injury_status and best.injury_status != "ACTIVE":
                st.warning(
                    f"{best.name} is listed **{best.injury_status}** — the projection "
                    f"does not know that."
                )
        else:
            st.info(
                "Nothing on waivers beats what you have by more than half a point. "
                "A high projection with zero gain means you already start someone "
                "better at that slot."
            )
