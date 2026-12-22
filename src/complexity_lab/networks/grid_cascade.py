"""Cascading failures on infrastructure networks (Motter & Lai 2002).

Every node carries a *load* and a *capacity* of (1 + α) × its initial
load, where α is the spare-capacity tolerance. One node fails; its load
moves to the others; any node whose load now exceeds its capacity fails
in turn; and so on — a cascade.

Two rules for where the load goes are implemented:

``redistribution="shortest_paths"`` (Motter & Lai's model)
    Loads are betweenness centralities: the amount of shortest-path
    traffic through each node. After failures the traffic is re-routed on
    the surviving network, i.e. loads are recomputed. This is the model
    behind the "robust yet fragile" result — on a hub-dominated network,
    random failures cause small cascades while an attack on a hub can
    take down most of the system.

``redistribution="split"`` (a local approximation)
    A failing node's load is handed out equally to its surviving
    neighbours. With ``load="degree"`` this variant has an exact
    criterion: a node of degree k overloads as soon as it is handed one
    unit of load, because k + 1 > (1 + α)k exactly when α < 1/k. On a
    k-regular lattice that makes the threshold α_c = 1/k exactly, with
    total collapse below it and nothing above (a cliff). On a regular
    lattice every node looks alike, so a random failure cascades exactly
    as an attack does. On an uneven network the variant does show
    "robust yet fragile": on notebook 13's Barabási–Albert graph at
    α = 0.4, attacking the hub takes all 150 nodes while most random
    failures take only themselves.

A cousin of the epidemic model in ``epidemics.py``, with capacity rather
than probability doing the transmitting.
"""

from __future__ import annotations

import networkx as nx
import numpy as np

_REDISTRIBUTIONS = ("shortest_paths", "split")
_LOADS = ("betweenness", "degree")


class GridCascade:
    """Load-capacity cascade model on a network.

    Parameters
    ----------
    graph:
        The infrastructure network.
    tolerance:
        Spare capacity α: capacity_i = (1 + α) · initial load_i.
    load:
        "betweenness" (shortest-path traffic; Motter & Lai's choice) or
        "degree".
    redistribution:
        "shortest_paths" re-routes traffic on the surviving network (the
        proper Motter-Lai dynamics; slower). "split" hands a failed
        node's load to its surviving neighbours in equal parts; nodes that
        fail in the same round are all down first.
    """

    def __init__(
        self,
        graph: nx.Graph,
        tolerance: float = 0.4,
        *,
        load: str = "betweenness",
        redistribution: str = "shortest_paths",
    ) -> None:
        if tolerance < 0:
            raise ValueError("tolerance must be >= 0")
        if load not in _LOADS:
            raise ValueError(f"load must be one of {_LOADS}")
        if redistribution not in _REDISTRIBUTIONS:
            raise ValueError(f"redistribution must be one of {_REDISTRIBUTIONS}")
        if redistribution == "shortest_paths" and load != "betweenness":
            raise ValueError("re-routing traffic only makes sense with load='betweenness'")
        self.graph = graph.copy()
        self.nodes = list(self.graph.nodes())
        self.tolerance = float(tolerance)
        self.load_kind = load
        self.redistribution = redistribution
        self.initial_load = self._initial_loads()
        self.capacity = self.initial_load * (1.0 + self.tolerance)

    def _initial_loads(self) -> np.ndarray:
        if self.load_kind == "degree":
            values = dict(self.graph.degree())
        else:
            # unnormalised: the amount of shortest-path traffic through the node
            values = nx.betweenness_centrality(self.graph, normalized=False)
        return np.array([values[n] for n in self.nodes], dtype=float)

    def trigger(
        self, victim=None, *, attack: str = "random",
        rng: np.random.Generator | None = None, return_survivors: bool = False,
    ):
        """Fail one node and let the cascade run; returns the number failed.

        ``attack="hub"`` removes the node with the largest initial load;
        "random" picks uniformly. The model object itself is not modified.
        With ``return_survivors=True`` returns ``(failed, survivors)``
        where ``survivors`` is the set of nodes still working.
        """
        rng = rng or np.random.default_rng()
        alive = set(self.nodes)
        index = {n: i for i, n in enumerate(self.nodes)}
        cap = self.capacity

        if self.redistribution == "split":
            loads = dict(zip(self.nodes, self.initial_load))

            def fail(nodes) -> None:
                alive.difference_update(nodes)          # the whole round is down before any load is handed on
                for node in nodes:
                    neighbours = [m for m in self.graph.neighbors(node) if m in alive]
                    for m in neighbours:
                        loads[m] += loads[node] / len(neighbours)

            def current_loads() -> dict:
                return loads

        else:

            def fail(nodes) -> None:
                alive.difference_update(nodes)

            def current_loads() -> dict:
                return nx.betweenness_centrality(self.graph.subgraph(alive), normalized=False)

        if victim is None:
            if attack == "hub":
                victim = max(self.nodes, key=lambda n: self.initial_load[index[n]])
            elif attack == "random":
                victim = self.nodes[int(rng.integers(len(self.nodes)))]
            else:
                raise ValueError("attack must be 'random' or 'hub'")
        elif victim not in index:
            raise ValueError(f"victim {victim!r} is not on the network")
        fail([victim])
        failed = 1

        while alive:
            loads = current_loads()
            newly = [n for n in self.nodes if n in alive and loads[n] > cap[index[n]] * (1.0 + 1e-12)]
            if not newly:
                break
            fail(newly)
            failed += len(newly)
        return (failed, alive) if return_survivors else failed

    def cascade_sizes(
        self,
        n_trials: int = 40,
        *,
        attack: str = "random",
        seed: int | None = None,
    ) -> np.ndarray:
        """Independent trials of one attack mode; returns the cascade sizes."""
        rng = np.random.default_rng(seed)
        return np.array([self.trigger(attack=attack, rng=rng) for _ in range(n_trials)], dtype=float)
