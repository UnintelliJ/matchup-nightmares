"""Weekly retrospective: what we said, what happened, what changed.

Projections are reproducible after the fact — the model trains on prior seasons
and can be re-run for any past week. **Roster state is not.** ESPN serves only
the current roster, so once you drop a player he was never there, and once an
injury designation clears there is no record it existed. A retrospective built
purely from live data would quietly rewrite its own history.

So this keeps two halves:

``snapshot``  taken BEFORE kickoff. Who was rostered, who was starting, what
              the injury report said, and what we projected. Written to disk
              and never modified.

``compare``   taken AFTER. Joins the snapshot to what actually happened, and
              diffs consecutive snapshots to surface the material changes —
              adds, drops, and injury designations — that a points table alone
              cannot show.

The point of the diff is that a projection miss and a roster change are
different problems. A receiver who busted needs no action; a receiver who
busted because his quarterback got hurt on Wednesday needs the model to know
about quarterbacks.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from matchup_nightmares import paths

SNAPSHOT_DIR = paths.ROOT / "data" / "snapshots"


@dataclass
class Snapshot:
    """Roster state and projections, frozen before a week is played."""

    season: int
    week: int
    league_id: int
    team_id: int
    team_name: str
    taken_at: str
    opponent_id: int | None = None
    opponent_name: str | None = None
    players: list[dict] = field(default_factory=list)
    # True when rebuilt after the games from ESPN's locked lineup. Projections
    # are recomputed leak-safely and match what a live snapshot would have said;
    # pre-kickoff injury designations are not recoverable and are left empty.
    reconstructed: bool = False

    def path(self, root: Path = SNAPSHOT_DIR) -> Path:
        return snapshot_path(self.season, self.week, self.league_id, self.team_id, root)

    def save(self, root: Path = SNAPSHOT_DIR) -> Path:
        dest = self.path(root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(asdict(self), indent=2))
        return dest

    @property
    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.players)


def snapshot_path(
    season: int, week: int, league_id: int, team_id: int, root: Path = SNAPSHOT_DIR
) -> Path:
    """Where a snapshot lives.

    Keyed by league as well as team: ESPN team ids are small integers assigned
    per league, so "team 7" names a different team in each league this account
    is in. Keying on team alone lets one league's snapshot silently overwrite
    another's — the same collision that once put the wrong roster in the GUI.
    """
    return root / f"{season}_wk{week:02d}_L{league_id}_team{team_id}.json"


def load_snapshot(
    season: int, week: int, team_id: int, league_id: int | None = None,
    root: Path = SNAPSHOT_DIR,
) -> Snapshot:
    """A saved snapshot, preferring the league-keyed file.

    Files written before the key included the league are still read, but only
    when their recorded league matches — otherwise a legacy "team 7" file from
    one league would be handed back for another.
    """
    candidates = []
    if league_id is not None:
        candidates.append(snapshot_path(season, week, league_id, team_id, root))
    else:
        keyed = sorted(root.glob(f"{season}_wk{week:02d}_L*_team{team_id}.json"))
        if len(keyed) > 1:
            leagues = ", ".join(p.name.split("_")[2][1:] for p in keyed)
            raise ValueError(
                f"team {team_id} has week {week} snapshots in several leagues ({leagues}) "
                f"— pass the league id"
            )
        candidates.extend(keyed)
    candidates.append(root / f"{season}_wk{week:02d}_team{team_id}.json")  # legacy

    for path in candidates:
        if not path.exists():
            continue
        snap = Snapshot(**json.loads(path.read_text()))
        if league_id is None or int(snap.league_id) == int(league_id):
            return snap

    raise FileNotFoundError(
        f"no snapshot for {season} week {week} team {team_id}"
        f"{f' in league {league_id}' if league_id is not None else ''}. "
        f"Take one BEFORE kickoff with `mn snapshot`; after the games, "
        f"`mn week-review` rebuilds one from ESPN's locked lineup."
    )


def build_snapshot(
    season: int,
    week: int,
    league_id: int,
    team_id: int,
    team_name: str,
    roster: pd.DataFrame,
    predictions: pd.DataFrame,
    started_ids: set[str],
    opponent_id: int | None = None,
    opponent_name: str | None = None,
) -> Snapshot:
    """Freeze roster, injury state and projections for one team-week."""
    preds = predictions.set_index("gsis_id")
    players = []
    for _, r in roster.iterrows():
        gid = r.get("gsis_id")
        p = preds.loc[gid] if gid in preds.index else None
        players.append(
            {
                "gsis_id": gid,
                "name": r.get("name") or r.get("player_display_name"),
                "position": r.get("position"),
                "espn_started": bool(r.get("started", False)),
                "injury_status": r.get("injury_status"),
                "model_started": gid in started_ids,
                "proj_points": float(p["proj_points"]) if p is not None else None,
                "floor_p10": float(p["floor_p10"]) if p is not None else None,
                "ceiling_p90": float(p["ceiling_p90"]) if p is not None else None,
            }
        )
    return Snapshot(
        season=season,
        week=week,
        league_id=league_id,
        team_id=team_id,
        team_name=team_name,
        taken_at=datetime.now(UTC).isoformat(timespec="seconds"),
        opponent_id=opponent_id,
        opponent_name=opponent_name,
        players=players,
    )


def compare_to_actual(snap: Snapshot, actuals: pd.DataFrame) -> pd.DataFrame:
    """Join a snapshot to what actually happened.

    ``actuals`` needs gsis_id and fantasy_points_ppr. A player with no row did
    not record a stat line — inactive or on a bye — which is reported as such
    rather than as a zero, because "did not play" and "played and scored zero"
    call for different responses.
    """
    df = snap.frame.merge(
        actuals[["gsis_id", "fantasy_points_ppr"]].rename(
            columns={"fantasy_points_ppr": "actual"}
        ),
        on="gsis_id",
        how="left",
    )
    df["played"] = df["actual"].notna()
    df["error"] = df["actual"] - df["proj_points"]
    df["inside_band"] = (
        df["actual"].between(df["floor_p10"], df["ceiling_p90"])
        & df["played"]
    )

    def verdict(r):
        if not r["played"]:
            return "DID NOT PLAY"
        if pd.isna(r["error"]):
            return "no projection"
        if r["actual"] > r["ceiling_p90"]:
            return "BOOM"
        if r["actual"] < r["floor_p10"]:
            return "BUST"
        return "as expected"

    df["verdict"] = df.apply(verdict, axis=1)
    return df.sort_values("actual", ascending=False, na_position="last")


def diff_snapshots(before: Snapshot, after: Snapshot) -> dict[str, list[str]]:
    """Material changes between two weeks: adds, drops, injury designations.

    This is the half that cannot be reconstructed later, and the half that
    explains misses a points table cannot.
    """
    b = {p["gsis_id"]: p for p in before.players if p.get("gsis_id")}
    a = {p["gsis_id"]: p for p in after.players if p.get("gsis_id")}

    added = [a[g]["name"] for g in a.keys() - b.keys()]
    dropped = [b[g]["name"] for g in b.keys() - a.keys()]

    injury, role = [], []
    for gid in b.keys() & a.keys():
        was, now = b[gid].get("injury_status"), a[gid].get("injury_status")
        if was != now:
            injury.append(f"{a[gid]['name']}: {was or 'ACTIVE'} -> {now or 'ACTIVE'}")
        if b[gid].get("espn_started") != a[gid].get("espn_started"):
            moved = "benched" if b[gid]["espn_started"] else "promoted to starter"
            role.append(f"{a[gid]['name']}: {moved}")

    return {
        "added": sorted(added),
        "dropped": sorted(dropped),
        "injury_changes": sorted(injury),
        "role_changes": sorted(role),
    }


def lineup_verdict(compared: pd.DataFrame) -> dict:
    """Did following the model beat what ESPN had you starting?"""
    played = compared[compared["played"]]
    espn_pts = float(played.loc[played["espn_started"], "actual"].sum())
    model_pts = float(played.loc[played["model_started"], "actual"].sum())

    n_band = int(played["inside_band"].sum())
    n_played = len(played)
    return {
        "espn_lineup": espn_pts,
        "model_lineup": model_pts,
        "model_gain": model_pts - espn_pts,
        "coverage": n_band / n_played if n_played else float("nan"),
        "n_played": n_played,
        "booms": int((played["verdict"] == "BOOM").sum()),
        "busts": int((played["verdict"] == "BUST").sum()),
        "mae": float(np.abs(played["error"].dropna()).mean()) if n_played else float("nan"),
    }
