"""Tero, Kobayashi and Nakagaki's (2007) model of a slime mould's tubes.

The mould's veins carry protoplasm. A vein that carries much flux thickens, an
idle one closes, and what is left is a network of short routes between the
food. Tero, Kobayashi and Nakagaki put that on a graph. Every edge has a
conductivity ``D`` and a length ``L``; the pressures ``p`` at the nodes
satisfy Kirchhoff's law with the food sites as a source and a sink; the flux
through an edge is ``Q = (D / L) (p_u - p_v)``; and the conductivities adapt
(their equation 5, in its dimensionless form)::

    dD/dt = |Q|^mu - D

Their paper has one source, one sink, a maze for a graph, conductivities that
start uniform in [0.5, 1], and a semi-implicit step ``(D + dt |Q|^mu) / (1 + dt)``.
Everything else here is this lab's choice and is said so in ``physarum_flow``.

    physarum_flow((100, 100), food_sites)              # about ten seconds
    physarum_flow(maze, [source, sink])
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import sqrt

import numpy as np

from complexity_lab.patterns.physarum import minimum_spanning_length, octile

DIAGONAL = sqrt(2.0)
CLOSED = 1e-3            # a conductivity below this counts as a shut tube (they start at 0.5 to 1)


def lattice(shape) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """A walled lattice of ``shape`` (rows, columns) as ``(head, tail, length, nodes)``:
    every cell is a node, joined to its right, lower, lower-right and lower-left neighbour."""
    rows, cols = shape
    cells = np.arange(rows * cols).reshape(rows, cols)
    head = [cells[:, :-1].ravel(), cells[:-1, :].ravel(), cells[:-1, :-1].ravel(), cells[:-1, 1:].ravel()]
    tail = [cells[:, 1:].ravel(), cells[1:, :].ravel(), cells[1:, 1:].ravel(), cells[1:, :-1].ravel()]
    length = [np.full(edge.size, fill) for edge, fill in zip(head, (1.0, 1.0, DIAGONAL, DIAGONAL))]
    return (np.concatenate(head), np.concatenate(tail), np.concatenate(length), rows * cols)


def _from_graph(graph):
    """A networkx graph as ``(head, tail, length, nodes)``; edges are 1 long unless they say otherwise."""
    nodes = list(graph.nodes)
    index = {node: k for k, node in enumerate(nodes)}
    edges = [(index[u], index[v], float(data.get("length", 1.0))) for u, v, data in graph.edges(data=True)]
    head, tail, length = (np.array(column, dtype=float) for column in zip(*edges))
    return head.astype(np.int64), tail.astype(np.int64), length, len(nodes)


def _reached(head, tail, size, start, wanted):
    """Nodes joined to ``start`` by the edges; stops early once every ``wanted`` node is."""
    reached = np.zeros(size, dtype=bool)
    reached[start] = True
    count = 1
    while not reached[wanted].all():
        reached[head[reached[tail]]] = True
        reached[tail[reached[head]]] = True
        before, count = count, int(reached.sum())
        if count == before:
            break
    return reached


def _pressures(head, tail, conductance, sources, drain, start, tolerance=1e-9, limit=20000):
    """Kirchhoff's law for the pressures over the open edges, the drain held at zero:
    conjugate gradients, started from the last step's pressures."""
    size = sources.size
    wanted = np.flatnonzero(sources)
    reached = _reached(head, tail, size, drain, wanted)
    goal = tolerance * np.linalg.norm(sources)
    if not reached[wanted].all():                     # a source cut off from the drain has nowhere to pour
        sources, start = np.where(reached, sources, 0.0), np.where(reached, start, 0.0)
    live = np.zeros(size, dtype=bool)                 # nodes an open edge touches: the rest keep no pressure
    live[head] = True
    live[tail] = True
    live[drain] = False

    def laplacian(x):
        flux = conductance * (x[head] - x[tail])
        out = np.bincount(head, flux, size) - np.bincount(tail, flux, size)
        out[~live] = 0.0
        out[drain] = 0.0
        return out

    x = np.where(live, start, 0.0)
    residual = np.where(live, sources, 0.0) - laplacian(x)
    residual[~live] = 0.0
    direction = residual.copy()
    squared = residual @ residual
    for _ in range(limit):
        if squared ** 0.5 <= goal:
            break
        curved = laplacian(direction)
        step = squared / (direction @ curved)
        x += step * direction
        residual -= step * curved
        renewed = residual @ residual
        direction = residual + (renewed / squared) * direction
        squared = renewed
    else:
        raise RuntimeError(f"the pressures did not settle within {limit} iterations")
    return x


@dataclass
class Flow:
    """A run of the model: the graph, the conductivities at the end, and how to measure what is left."""
    shape: tuple | None                               # (rows, columns) for a lattice, else None
    positions: np.ndarray | None                      # (nodes, 2) node positions, where there are any
    sites: np.ndarray                                 # the food sites, as node numbers
    head: np.ndarray
    tail: np.ndarray
    length: np.ndarray
    conductivity: np.ndarray
    time: float
    mu: float
    history: list = field(default_factory=list)

    def kept(self, floor: float = 1e-3) -> np.ndarray:
        """Edges still carrying tubes: conductivity at least ``floor`` (one starts at 0.5 to 1)."""
        return self.conductivity >= floor

    def measure(self, floor: float = 1e-3) -> dict:
        """Length of the tubes left against the minimum spanning tree of the food, and how many edges survive."""
        alive = self.kept(floor)
        total = float(self.length[alive].sum())
        if self.positions is not None and len(self.sites) > 1:
            tree = float(minimum_spanning_length(self.positions[self.sites]))
            lattice_tree = float(minimum_spanning_length(self.positions[self.sites], octile)) if self.shape is not None else float("nan")
        else:
            tree = lattice_tree = 0.0 if len(self.sites) < 2 else float("nan")     # no positions, so no tree to measure
        return {"length": total, "mst_length": tree, "ratio": total / tree if tree else 0.0,
                "lattice_tree": lattice_tree, "lattice_ratio": total / lattice_tree if lattice_tree else float("nan"),
                "edges_kept": int(alive.sum()), "edges": int(alive.size), "kept_fraction": float(alive.mean())}

    def segments(self, floor: float = 1e-3) -> np.ndarray:
        """The surviving edges as line segments ready to draw: an (edges, 2, 2) array of (x, y) ends."""
        alive = self.kept(floor)
        ends = self.positions[np.concatenate((self.head[alive], self.tail[alive]))][:, ::-1]   # (row, column) to (x, y)
        return ends.reshape(2, -1, 2).transpose(1, 0, 2)


def physarum_flow(graph, food_sites, mu: float = 1.2, steps: int = 100, seed: int = 0, *, dt: float = 1.0,
                  every: int | None = None, initial=None) -> Flow:
    """Grow Tero, Kobayashi and Nakagaki's (2007) transport network on a graph.

    ``graph`` is a lattice, as ``(rows, columns)`` (every cell a node, joined
    to its eight neighbours, walls round the outside), or a networkx graph whose
    edges are 1 long unless they carry a ``length``. ``food_sites`` are
    ``(row, column)`` pairs on a lattice and node names on a graph. The first
    site is the drain and every other site pours one unit of flux into it:
    the paper has one source and one sink, so this is how five sites are
    handled here. A site that shut tubes have cut off from the drain pours
    nothing, and nor does one that shares the drain's cell; two in one cell pour
    twice as much. With fewer than two sites nothing flows and every tube closes.
    ``mu`` is the exponent of the adaptation rule: the paper simulates 0.5, 0.9, 1, 1.2 (its Figure 5)
    and 2. At 1 its shortest path always wins; above 1 a longer path can win if it
    starts wide enough. The default is 1.2 because on a lattice 1 leaves a tube
    running beside a busy one neither growing nor shrinking. ``steps`` is the number of steps of ``dt``; a
    tube that carries nothing halves in one step at the default ``dt`` of 1 (in
    0.7 units of time as ``dt`` shrinks), and 100 steps settle a lattice. A tube whose conductivity falls below 1e-3 is shut
    for good. Conductivities start uniform in [0.5, 1], as in the paper,
    drawn by ``seed`` (the paper does not say how it drew them), or at
    ``initial``. ``every`` records ``measure()`` every so many steps.
    """
    if isinstance(graph, (tuple, list)) and len(graph) == 2 and all(isinstance(side, (int, np.integer)) for side in graph):
        shape = (int(graph[0]), int(graph[1]))
        head, tail, length, size = lattice(shape)
        positions = np.argwhere(np.ones(shape))
        sites = np.array([int(round(r)) * shape[1] + int(round(c)) for r, c in np.atleast_1d(np.asarray(food_sites, dtype=float).reshape(-1, 2))],
                         dtype=np.int64)
        cells = np.round(np.asarray(food_sites, dtype=float).reshape(-1, 2))
        if np.any(cells < 0) or np.any(cells >= shape):
            raise ValueError("a food site is not on the lattice")
    else:
        head, tail, length, size = _from_graph(graph)
        shape = None
        positions = np.array([graph.nodes[node].get("pos") for node in graph.nodes], dtype=float) if all("pos" in d for _, d in graph.nodes(data=True)) else None
        sites = np.array([list(graph.nodes).index(site) for site in food_sites], dtype=np.int64)
    if np.any(sites < 0) or np.any(sites >= size):
        raise ValueError("a food site is not on the graph")
    if initial is None:
        conductivity = np.random.default_rng(seed).uniform(0.5, 1.0, head.size)
    else:
        conductivity = np.array(initial, dtype=float)
        if conductivity.shape != head.shape:
            raise ValueError("initial conductivities must be one per edge")
    flow = Flow(shape, positions, sites, head, tail, length, conductivity, 0.0, mu)
    if every:
        flow.history.append({"t": 0.0, **flow.measure()})
    drain = sites[:1]
    sources = np.zeros(size)
    np.add.at(sources, sites[1:], 1.0)
    sources[drain] = 0.0
    pressure = np.zeros(size)
    for _ in range(int(steps)):
        open_ = flow.conductivity >= CLOSED                 # a tube below CLOSED has shut: it carries no flux again
        if len(sites) > 1:
            open_head, open_tail, conductance = head[open_], tail[open_], (flow.conductivity / length)[open_]
            pressure = _pressures(open_head, open_tail, conductance, sources, int(drain[0]), pressure)
            flux = np.zeros(head.size)
            flux[open_] = np.abs(conductance * (pressure[open_head] - pressure[open_tail])) ** mu
        else:
            flux = np.zeros(head.size)                      # nothing flows, so every tube closes
        flow.conductivity = (flow.conductivity + dt * flux) / (1.0 + dt)   # the paper's semi-implicit step
        flow.time += dt
        if every and round(flow.time / dt) % every == 0:
            flow.history.append({"t": flow.time, **flow.measure()})
    return flow
