"""Lay the All-Pro co-selection graph out on a plane and write it as JSON.

The visualisation is a static page, so the layout is computed once here rather
than solved in the browser: a force simulation over 1,260 nodes is a second of
numpy but several seconds of watching a page thrash.

Each component is laid out **in its own frame** and only then packed onto a
spiral, biggest first. Running one simulation over the whole graph would let
185 disconnected pieces drift apart on repulsion alone, spending all the space
on emptiness; laying them out separately means each constellation is drawn at
the size its own structure needs.

Usage::

    uv run --with lxml python scripts/allpro_layout.py [--out PATH]
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
import pandas as pd

from matchup_nightmares.ingest import allpro
from matchup_nightmares.report import constellations as C

SEASONS = range(1970, 2026)


def layout(ids, edges, iters: int = 340, seed: int = 0) -> np.ndarray:
    """Fruchterman-Reingold. O(n²) repulsion, which is fine at these sizes.

    ``edges`` are (a, b, weight) triples; attraction scales with weight, so a
    pair who were All-Pro together six times is drawn tighter than a pair who
    managed it once. That is the difference between a dynasty and a coincidence
    and it should be visible without reading a single label.
    """
    rng = np.random.default_rng(seed)
    n = len(ids)
    if n == 1:
        return np.zeros((1, 2))

    local = {p: i for i, p in enumerate(ids)}
    pos = rng.normal(0, math.sqrt(n), (n, 2))
    E = np.array([[local[a], local[b]] for a, b, _ in edges], dtype=int)
    W = np.array([[w] for _, _, w in edges], dtype=float)
    W = 1.0 + np.log2(W)  # 6× pulls ~3.6× harder than 1×, not 6×
    k = math.sqrt(1.0 / n) * 30

    for it in range(iters):
        d = pos[:, None, :] - pos[None, :, :]
        dist = np.linalg.norm(d, axis=-1) + 1e-6
        rep = (k * k / dist**2)[..., None] * d
        np.einsum("iij->ij", rep)[...] = 0  # no self-repulsion
        force = rep.sum(axis=1)

        if len(E):
            dv = pos[E[:, 0]] - pos[E[:, 1]]
            dl = np.linalg.norm(dv, axis=-1, keepdims=True) + 1e-6
            att = (dl / k) * dv * W
            np.add.at(force, E[:, 0], -att)
            np.add.at(force, E[:, 1], att)

        force -= pos * 0.012  # gentle gravity keeps a component compact
        step = np.linalg.norm(force, axis=-1, keepdims=True) + 1e-9
        temp = 0.10 * (1 - it / iters) + 0.006  # cools to a stop
        pos += force / step * np.minimum(step, temp * 60)

    return pos


def build(picks: pd.DataFrame) -> dict:
    graph = C.build_graph(picks)
    payload = C.to_payload(graph, picks)

    index = {n["id"]: i for i, n in enumerate(payload["nodes"])}
    comp_of = {n["id"]: n["component"] for n in payload["nodes"]}

    # Per-node selection history, for the detail card: [season, team, 1|2].
    history: dict[str, list] = {}
    for row in picks.dropna(subset=["team"]).itertuples():
        history.setdefault(row.player, []).append(
            [int(row.season), row.team, int(row.team_designation)]
        )
    for node in payload["nodes"]:
        node["history"] = sorted(history.get(node["id"], []))

    by_comp: dict[int, dict] = {}
    for node in payload["nodes"]:
        by_comp.setdefault(node["component"], {"ids": [], "edges": []})["ids"].append(node["id"])
    for e in payload["edges"]:
        by_comp[comp_of[e["source"]]]["edges"].append((e["source"], e["target"], e["weight"]))

    placed, radii = {}, {}
    for comp, data in by_comp.items():
        pos = layout(data["ids"], data["edges"], seed=comp)
        pos -= pos.mean(axis=0)
        radii[comp] = max(float(np.abs(pos).max()) if len(pos) else 1.0, 6.0)
        placed[comp] = dict(zip(data["ids"], pos.tolist()))

    # Pack components onto a phyllotaxis spiral, biggest first: the golden
    # angle never repeats, so successive plates don't line up into spokes.
    order = sorted(by_comp, key=lambda c: -len(by_comp[c]["ids"]))
    golden = math.pi * (3 - math.sqrt(5))
    centres, ring = {}, 0.0
    for i, comp in enumerate(order):
        if i == 0:
            centres[comp] = (0.0, 0.0)
            ring = radii[comp] * 1.5
            continue
        ring += radii[comp] * 0.55
        angle = i * golden
        centres[comp] = (math.cos(angle) * ring, math.sin(angle) * ring)
        ring += radii[comp] * 0.30

    for node in payload["nodes"]:
        cx, cy = centres[node["component"]]
        x, y = placed[node["component"]][node["id"]]
        node["x"] = round(cx + x, 2)
        node["y"] = round(cy + y, 2)

    # Endpoints as indices; the page never needs to look a name up by string.
    payload["edges"] = [
        {"s": index[e["source"]], "t": index[e["target"]], "w": e["weight"],
         "y": e["seasons"], "tm": e["teams"]}
        for e in payload["edges"]
    ]
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="allpro_graph.json")
    ap.add_argument("--refresh", action="store_true", help="re-fetch Wikipedia")
    args = ap.parse_args()

    picks = allpro.load_seasons(list(SEASONS), refresh=args.refresh)
    if picks.attrs.get("failures"):
        print("warning — seasons that failed to parse:", picks.attrs["failures"])

    payload = build(picks)
    blob = json.dumps(payload, separators=(",", ":"))
    with open(args.out, "w") as fh:
        fh.write(blob)

    xs = [n["x"] for n in payload["nodes"]]
    ys = [n["y"] for n in payload["nodes"]]
    print(f"{len(payload['nodes'])} nodes, {len(payload['edges'])} edges, "
          f"{len(payload['component_sizes'])} components")
    print(f"extent x [{min(xs):.0f}, {max(xs):.0f}]  y [{min(ys):.0f}, {max(ys):.0f}]")
    print(f"wrote {args.out} — {len(blob):,} bytes")


if __name__ == "__main__":
    main()
