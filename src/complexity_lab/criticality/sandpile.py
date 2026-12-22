"""The Bak-Tang-Wiesenfeld abelian sandpile (1987).

Drop grains one at a time on a grid; any cell reaching 4 grains topples,
sending one grain to each 4-neighbour (grains falling off the edge are
lost). Left alone the pile drives itself to a critical state where
avalanches come in a very broad range of sizes — the founding model of
self-organised criticality, and a metaphor for earthquakes, stock crashes
and mass extinctions. Its avalanche sizes are not a clean power law on
lattices like these (notebook 07 measures a curved log-log histogram).

The dynamics is *abelian*: the eventual height profile is independent of
the order of additions (Dhar 1990). `identity_diamond` draws the identity
element of the group this gives.
"""

from __future__ import annotations

from collections import deque

import numpy as np

THRESHOLD = 4


def stabilize(grid: np.ndarray) -> np.ndarray:
    """Relax a pile on an open-boundary grid until every cell holds fewer than 4 grains.

    Every unstable cell topples as often as it can at once. By the abelian property
    (Dhar 1990) the order of topplings does not change the stable pile, so this gives
    the same result as toppling one cell at a time, only faster.
    """
    g = np.array(grid, dtype=np.int64)
    while (g >= THRESHOLD).any():
        t = g // THRESHOLD
        g -= THRESHOLD * t
        g[1:, :] += t[:-1, :]
        g[:-1, :] += t[1:, :]
        g[:, 1:] += t[:, :-1]
        g[:, :-1] += t[:, 1:]
    return g


class AbelianSandpile:
    """A sandpile on an L×L grid with open boundaries.

    Statistics are recorded per drop: avalanche *size* (total topplings),
    *duration* (parallel waves), and *area* (distinct sites toppled).
    """

    def __init__(self, size: int = 64) -> None:
        self.size = int(size)
        self.grid = np.zeros((self.size, self.size), dtype=np.int32)
        self.total_grains = 0
        self.avalanche_sizes: list[int] = []
        self.avalanche_durations: list[int] = []
        self.avalanche_areas: list[int] = []
        self.last_topple_map: np.ndarray = np.zeros((self.size, self.size), dtype=np.int32)

    def drop(self, site: tuple[int, int] | None = None) -> tuple[int, int, int]:
        """Add one grain (centre by default) and relax; returns (size, duration, area).

        After the call, ``last_topple_map`` holds per-site topple counts of
        this avalanche (nice for visualising each drop's reach).
        """
        if site is None:
            site = (self.size // 2, self.size // 2)
        r, c = site
        if not (0 <= r < self.size and 0 <= c < self.size):
            raise ValueError(f"site {site} is outside the {self.size} x {self.size} pile")
        self.grid[r, c] += 1
        self.total_grains += 1

        size = 0
        duration = 0
        topple_map = np.zeros_like(self.grid)
        unstable = deque([site] if self.grid[r, c] >= THRESHOLD else [])

        while unstable:
            duration += 1
            newly_unstable: deque[tuple[int, int]] = deque()
            for r, c in unstable:
                if self.grid[r, c] < THRESHOLD:
                    continue
                size += 1
                topple_map[r, c] += 1
                self.grid[r, c] -= THRESHOLD
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < self.size and 0 <= cc < self.size:
                        self.grid[rr, cc] += 1
                        if self.grid[rr, cc] >= THRESHOLD:
                            newly_unstable.append((rr, cc))
                    # open boundary: the grain falls off the edge, gone
            unstable = newly_unstable

        self.last_topple_map = topple_map
        self.avalanche_sizes.append(size)
        self.avalanche_durations.append(duration)
        self.avalanche_areas.append(int((topple_map > 0).sum()))
        return size, duration, int((topple_map > 0).sum())

    def drop_n(self, n: int, site: tuple[int, int] | None = None) -> None:
        for _ in range(n):
            self.drop(site)

    @property
    def is_stable(self) -> bool:
        return bool((self.grid < THRESHOLD).all())

    def _relax_all(self) -> None:
        """Topple every unstable cell until the whole pile is stable."""
        unstable = list(zip(*np.nonzero(self.grid >= THRESHOLD)))
        while unstable:
            newly_unstable: list[tuple[int, int]] = []
            for r, c in unstable:
                while self.grid[r, c] >= THRESHOLD:
                    self.grid[r, c] -= THRESHOLD
                    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        rr, cc = r + dr, c + dc
                        if 0 <= rr < self.size and 0 <= cc < self.size:
                            self.grid[rr, cc] += 1
                            if self.grid[rr, cc] >= THRESHOLD:
                                newly_unstable.append((rr, cc))
            unstable = newly_unstable

    def identity_diamond(self) -> np.ndarray:
        """The identity of the sandpile group on this grid, as a stable pile of heights 0 to 3.

        The stable piles the dynamics keeps returning to (the recurrent ones) form a group
        under "add the heights cell by cell, then relax" (Dhar 1990). Its identity I is the
        recurrent pile that, added to any recurrent pile S, relaxes back to S. It is
        stab(2·c_max − stab(2·c_max)), with c_max the pile of 3 grains on every cell. It
        depends only on the grid, not on the pile it is asked from. On a square grid it is an
        intricate picture with the square's symmetries.

        (Until 2026-12-21 this added four rounds of grains to the current pile and
        subtracted 2, which is not the identity and changes with the pile.)
        """
        twice_full = np.full((self.size, self.size), 2 * (THRESHOLD - 1), dtype=np.int64)
        return stabilize(twice_full - stabilize(twice_full))
