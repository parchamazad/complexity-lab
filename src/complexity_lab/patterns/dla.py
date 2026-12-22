"""Diffusion-limited aggregation (Witten & Sander 1981) — fractal growth by random walkers.

A seed sits at the centre; random walkers wander in from just outside it, and the
moment a walker touches the cluster it sticks forever. The result is a
branching, fjord-riddled fractal, of the kind seen in electrodeposited metal
and in electrical discharges (Niemeyer, Pietronero & Wiesmann 1984). The arms
are long because walkers are far more likely to hit the cluster at its
outermost tips than inside its fjords: growth eats its own shade.

A whole cloud of walkers moves at once, where Witten and Sander released them
one at a time. A walker that lands on a cell another one has just filled is
dropped, and a cell filled in this move starts to catch walkers in the next.
"""

from __future__ import annotations

import numpy as np

# The eight king moves. Drawing from these directly keeps the walk unbiased: the old draw of
# (dr, dc) in {-1, 0, 1}^2 turned every (0, 0) into a step down, a drift of 1/9 cell per step.
_MOVES = np.array([(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)])


class DLA:
    """A DLA cluster growing on a square grid.

    Parameters
    ----------
    radius:
        Half-size of the (square) simulation box.
    kill_radius:
        Walkers drifting past this radius respawn at the spawn circle.
    """

    def __init__(self, radius: int = 150, kill_radius: float | None = None, seed: int | None = None) -> None:
        if radius < 1:
            raise ValueError("radius must be at least 1")
        self.R = int(radius)
        self.kill_radius = float(kill_radius if kill_radius is not None else self.R * 0.9)
        self.size = 2 * self.R + 1
        self.rng = np.random.default_rng(seed)
        self.center = (self.R, self.R)

        self.cluster = np.zeros((self.size, self.size), dtype=bool)
        self.birth_order = np.zeros((self.size, self.size), dtype=np.int64)
        self.cluster[self.center] = True
        self.n_stuck = 1
        self.birth_order[self.center] = 1

        self._spawn_cap = self.R * 0.75          # the launch circle never goes further out than this
        self._reach = 0.0                         # the cluster's largest distance from the seed
        self.walkers: np.ndarray | None = None

    @property
    def _spawn_ring(self) -> float:
        """Where walkers start: on a circle just outside the cluster, 5 cells beyond its reach.

        A walker that starts further out only wanders until it crosses that circle, at a point
        that is uniform on it, so this changes nothing but the waiting (Meakin's launch circle).
        """
        return min(self._reach + 5.0, self._spawn_cap)

    # ------------------------------------------------------------------ core

    def _spawn(self, n: int) -> np.ndarray:
        # On the launch circle itself. (Until 2026-12-21 walkers started anywhere in a disc of
        # radius 0.75 R, so a quarter of them started on or next to the cluster.)
        angles = self.rng.uniform(0.0, 2.0 * np.pi, n)
        pts = np.stack(
            (self.center[0] + self._spawn_ring * np.cos(angles), self.center[1] + self._spawn_ring * np.sin(angles)),
            axis=1,
        )
        return pts

    def _cluster_neighbours(self) -> np.ndarray:
        """Boolean mask: cells adjacent (8-neighbour) to the cluster."""
        c = self.cluster.astype(np.int8)
        acc = np.zeros_like(c)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if (dr, dc) != (0, 0):
                    acc += np.roll(np.roll(c, dr, 0), dc, 1)
        return acc > 0

    def step(self, batch: int = 2000, limit: int | None = None) -> np.ndarray:
        """Advance the active walker cloud one move; returns the cluster mask.

        ``limit`` caps how many walkers may stick in this move (``grow`` uses it to stop
        at exactly the size asked for); walkers past the cap carry on walking.
        """
        if self.walkers is None or self.walkers.shape[0] == 0:
            self.walkers = self._spawn(batch)

        active = self.walkers
        active = active + _MOVES[self.rng.integers(0, len(_MOVES), active.shape[0])]

        # Respawn walkers that wandered past the kill radius.
        r = np.linalg.norm(active - np.array(self.center), axis=1)
        respawn = r > self.kill_radius
        active[respawn] = self._spawn(int(respawn.sum()))

        # Stick walkers adjacent to the cluster.
        near = self._cluster_neighbours()
        idx = np.floor(active).astype(np.int64)
        idx[:, 0] = np.clip(idx[:, 0], 0, self.size - 1)
        idx[:, 1] = np.clip(idx[:, 1], 0, self.size - 1)
        touching = near[idx[:, 0], idx[:, 1]]
        if touching.any():
            for k in np.flatnonzero(touching):
                if limit is not None and limit <= 0:
                    touching[k] = False                     # over the cap: keep walking
                    continue
                r_i, c_i = idx[k]
                if not self.cluster[r_i, c_i]:  # one walker per cell, ever
                    self.cluster[r_i, c_i] = True
                    self.n_stuck += 1
                    self._reach = max(self._reach, float(np.hypot(r_i - self.center[0], c_i - self.center[1])))
                    self.birth_order[r_i, c_i] = self.n_stuck
                    if limit is not None:
                        limit -= 1
            active = active[~touching]

        self.walkers = active
        return self.cluster

    def grow(self, n_particles: int, batch: int = 3000) -> np.ndarray:
        """Grow the cluster by ``n_particles`` new cells."""
        if batch < 1:
            raise ValueError("batch must be at least 1: nobody would ever arrive")
        if self.n_stuck + n_particles > self.cluster.size:
            raise ValueError("the box has fewer free cells than that")
        target = self.n_stuck + n_particles
        while self.n_stuck < target:
            self.step(batch, limit=target - self.n_stuck)
        return self.cluster
