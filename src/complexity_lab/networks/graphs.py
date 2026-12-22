"""Random graph families: small-world and scale-free topologies.

Thin, documented wrappers around networkx constructors plus the summary
statistics the notebooks plot:

- **Erdős-Rényi** — the "featureless" null model: every edge equally likely.
- **Watts-Strogatz** — a ring rewired with probability p: the small-world
  regime keeps high clustering *and* short paths.
- **Barabási-Albert** — growth with preferential attachment: hubs emerge
  and the degree distribution follows a power law.
"""

from __future__ import annotations

import networkx as nx
import numpy as np


def erdos_renyi(n: int = 300, p: float | None = None, *, mean_degree: float = 4.0, seed: int | None = None) -> nx.Graph:
    """G(n, p) graph; give p directly or via a target mean degree."""
    if p is None:
        p = mean_degree / (n - 1)
    return nx.gnp_random_graph(n, p, seed=seed)


def watts_strogatz(n: int = 300, k: int = 6, p: float = 0.1, seed: int | None = None) -> nx.Graph:
    """Ring lattice (each node joined to k nearest) with edges rewired by p.

    ``k`` should be even: networkx joins k // 2 neighbours on each side, so an odd k gives k − 1.
    """
    return nx.watts_strogatz_graph(n, k, p, seed=seed)


def barabasi_albert(n: int = 300, m: int = 2, seed: int | None = None, initial_graph: nx.Graph | None = None) -> nx.Graph:
    """Growth by preferential attachment; each new node brings m edges.

    networkx grows the network from a star on m + 1 nodes unless ``initial_graph``
    says otherwise. Barabási and Albert (1999) asked only for "a small number" of
    starting nodes and never said how they are joined, so that default is one
    choice rather than the model: ``nx.complete_graph(m + 1)`` is the triangle the
    web app grows from when m is 2.
    """
    return nx.barabasi_albert_graph(n, m, seed=seed, initial_graph=initial_graph)


def preferential_attachment(n: int, m: int, initial_edges=None, rng=None) -> list[tuple[int, int]]:
    """Barabási–Albert growth written out one link at a time.

    ``initial_edges`` joins the starting nodes 0 … m₀ − 1. By default every node is
    joined to every other among m + 1 nodes: a triangle when m is 2, which is where
    the web app starts. Each newcomer ``v`` draws ``m`` *different* earlier nodes
    from a list in which every node appears once per edge it has — one random
    number per draw, a repeated choice drawn again — and the list then gains each
    new neighbour once and the newcomer m times. Returns the edge list, starting
    network first.

    ``barabasi_albert`` (networkx) applies the same rule with Python's own
    generator and its own way of avoiding repeats, so its output for a given seed
    cannot be followed number by number. This one can: ``tools/check_web_app.py``
    runs the web app's random numbers through it, given ``rng``.
    """
    if initial_edges is None:
        initial_edges = [(i, j) for i in range(m + 1) for j in range(i + 1, m + 1)]
    if rng is None:
        rng = np.random.default_rng()
    if m < 1:
        raise ValueError("m must be at least 1")
    edges = [tuple(edge) for edge in initial_edges]
    if m > len({node for edge in edges for node in edge}):
        raise ValueError(f"the first newcomer cannot find {m} different nodes that have an edge")
    first_newcomer = 1 + max(max(edge) for edge in edges)
    if m > first_newcomer:
        raise ValueError(f"m={m} exceeds the {first_newcomer} starting nodes")
    if n < first_newcomer:
        raise ValueError(f"n={n} is smaller than the {first_newcomer} starting nodes")
    offered = [node for edge in edges for node in edge]
    for v in range(first_newcomer, n):
        chosen = []
        while len(chosen) < m:
            u = offered[min(int(rng.random() * len(offered)), len(offered) - 1)]
            if u not in chosen:
                chosen.append(u)
        for u in chosen:
            edges.append((v, u))
            offered.append(u)
            offered.append(v)
    return edges


# ------------------------------------------------------------------ metrics


def degree_sequence(graph: nx.Graph) -> np.ndarray:
    return np.array([d for _, d in graph.degree()], dtype=float)


def mean_degree(graph: nx.Graph) -> float:
    return float(degree_sequence(graph).mean())


def avg_clustering(graph: nx.Graph) -> float:
    return float(nx.average_clustering(graph))


def avg_shortest_path(graph: nx.Graph) -> float:
    """Mean geodesic over the largest connected component."""
    if nx.is_connected(graph):
        component = graph
    else:
        component = graph.subgraph(max(nx.connected_components(graph), key=len))
    return float(nx.average_shortest_path_length(component))


def small_world_profile(ps, n: int = 200, k: int = 6, seed: int | None = None) -> dict[str, np.ndarray]:
    """Normalised clustering C(p)/C(0) and path length L(p)/L(0) vs p.

    The classic Watts-Strogatz figure: both start at 1; the path length
    collapses within the first decades of p while clustering survives —
    the small-world window. ``k`` must be at least 4: a ring joined only to its
    nearest neighbours has no triangles, so there is no C(0) to divide by.
    """
    if k < 4:
        raise ValueError("k must be at least 4: a ring with k = 2 has no triangles")
    base = watts_strogatz(n, k, 0.0, seed=seed)
    c0, l0 = avg_clustering(base), avg_shortest_path(base)
    clustering, path = [], []
    for p in ps:
        g = watts_strogatz(n, k, float(p), seed=seed)
        clustering.append(avg_clustering(g) / c0)
        path.append(avg_shortest_path(g) / l0)
    return {"p": np.asarray(ps, float), "clustering": np.array(clustering), "path": np.array(path)}
