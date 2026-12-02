"""The All-Pro co-selection graph.

Nodes are players who made an AP All-Pro team; an edge joins two players who
were All-Pro **for the same team in the same season**. Great sides therefore
show up as dense knots — the 1970s Steelers, the 1990s Cowboys, the Legion of
Boom — while a lone superstar on a bad team sits out at the rim with few or no
edges. That contrast is the whole point of drawing it.

Two decisions shape what the picture says:

*Edges are weighted by how often it happened.* Two players who were All-Pro
together six times is a different fact from two who overlapped once, so the
count is kept and drawn as thickness rather than collapsed to a boolean.

*Components are found on the unweighted graph.* A "constellation" is any set of
players reachable through shared All-Pro seasons, which chains across eras when
a long career overlaps two dynasties — and those bridges are the interesting
part, not noise to be filtered out.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import pandas as pd


@dataclass
class Graph:
    nodes: list[dict]
    edges: list[dict]
    components: dict[str, int] = field(default_factory=dict)

    @property
    def n_components(self) -> int:
        return len(set(self.components.values())) if self.components else 0


def build_graph(picks: pd.DataFrame, min_season: int | None = None) -> Graph:
    """Co-selection graph from a table of All-Pro selections.

    ``picks`` needs season, player, team, position, team_designation. Rows with
    no resolved team are dropped: without a team there is no way to know who a
    player was alongside, and guessing would invent edges.
    """
    df = picks.dropna(subset=["team"]).copy()
    if min_season is not None:
        df = df[df["season"] >= min_season]
    if df.empty:
        raise ValueError("no selections with a resolved team")

    # --- nodes ---------------------------------------------------------------
    agg = (
        df.groupby("player")
        .agg(
            selections=("season", "size"),
            first_team=("team_designation", lambda s: int((s == 1).sum())),
            first_season=("season", "min"),
            last_season=("season", "max"),
            position=("position", lambda s: s.mode().iat[0] if len(s.mode()) else s.iat[0]),
            teams=("team", lambda s: sorted(set(s))),
        )
        .reset_index()
    )
    nodes = [
        {
            "id": r["player"],
            "selections": int(r["selections"]),
            "first_team": int(r["first_team"]),
            "span": [int(r["first_season"]), int(r["last_season"])],
            "position": r["position"],
            "teams": r["teams"],
            "primary_team": max(set(r["teams"]), key=r["teams"].count),
        }
        for _, r in agg.iterrows()
    ]

    # --- edges ---------------------------------------------------------------
    pair_seasons: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for (season, team), grp in df.groupby(["season", "team"]):
        players = sorted(grp["player"].unique())
        for i, a in enumerate(players):
            for b in players[i + 1:]:
                pair_seasons[(a, b)].append({"season": int(season), "team": team})

    edges = [
        {
            "source": a,
            "target": b,
            "weight": len(shared),
            "seasons": sorted(s["season"] for s in shared),
            "teams": sorted({s["team"] for s in shared}),
        }
        for (a, b), shared in pair_seasons.items()
    ]

    graph = Graph(nodes=nodes, edges=edges)
    graph.components = _components(nodes, edges)
    return graph


def _components(nodes: list[dict], edges: list[dict]) -> dict[str, int]:
    """Connected components, by union-find over the unweighted graph."""
    parent = {n["id"]: n["id"] for n in nodes}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for e in edges:
        ra, rb = find(e["source"]), find(e["target"])
        if ra != rb:
            parent[ra] = rb

    # Number components by size, so component 0 is always the largest.
    groups: dict[str, list[str]] = defaultdict(list)
    for node in parent:
        groups[find(node)].append(node)
    order = sorted(groups.values(), key=len, reverse=True)
    return {member: i for i, members in enumerate(order) for member in members}


def team_seasons(picks: pd.DataFrame, min_players: int = 3) -> pd.DataFrame:
    """The team-seasons dense enough to look like a constellation.

    A side with several All-Pros in one year is what produces a visible knot,
    and this is the index into them.
    """
    df = picks.dropna(subset=["team"])
    out = (
        df.groupby(["season", "team"])
        .agg(
            n=("player", "size"),
            first_team=("team_designation", lambda s: int((s == 1).sum())),
            players=("player", lambda s: sorted(s)),
        )
        .reset_index()
    )
    return out[out["n"] >= min_players].sort_values(
        ["n", "first_team"], ascending=False
    ).reset_index(drop=True)


def to_payload(graph: Graph, picks: pd.DataFrame) -> dict:
    """Everything the visualisation needs, as one JSON-serialisable dict."""
    for node in graph.nodes:
        node["component"] = graph.components.get(node["id"], -1)

    sizes: dict[int, int] = defaultdict(int)
    for node in graph.nodes:
        sizes[node["component"]] += 1

    return {
        "nodes": graph.nodes,
        "edges": graph.edges,
        "component_sizes": dict(sizes),
        "seasons": [int(picks["season"].min()), int(picks["season"].max())],
        "dense_team_seasons": team_seasons(picks).head(40).to_dict("records"),
    }
