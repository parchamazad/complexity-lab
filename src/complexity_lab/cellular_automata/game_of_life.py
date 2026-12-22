"""Conway's Game of Life and general B/S-rule life-like cellular automata.

The grid is a 0/1 :class:`numpy.ndarray`. Updates are fully vectorized:
the eight neighbours are summed with rolled (torus) or padded (dead-edge)
shifts, then the birth/survival rule is applied with boolean masks.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

# A small library of classic patterns as (row, col) offsets from the top-left
# corner of their bounding box. See https://conwaylife.com/wiki/ for more.
PATTERNS: dict[str, tuple[tuple[int, int], ...]] = {
    # Still lifes
    "block": ((0, 0), (0, 1), (1, 0), (1, 1)),
    "beehive": ((0, 1), (0, 2), (1, 0), (1, 3), (2, 1), (2, 2)),
    # Oscillators
    "blinker": ((0, 0), (0, 1), (0, 2)),
    "toad": ((0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2)),
    # Pulsar: 48 cells in a 13 x 13 box, period 3. (Until 2026-12-21 this was half of one,
    # 24 cells, which is not an oscillator.)
    "pulsar": tuple(sorted(
        {(r, c) for r in (0, 5, 7, 12) for c in (2, 3, 4, 8, 9, 10)}
        | {(r, c) for r in (2, 3, 4, 8, 9, 10) for c in (0, 5, 7, 12)}
    )),
    # Spaceships: the glider moves one cell southeast every 4 generations, the lightweight
    # spaceship two cells east every 4. (The old 10-cell "lwss" was not a spaceship.)
    "glider": ((0, 1), (1, 2), (2, 0), (2, 1), (2, 2)),
    "lwss": ((0, 0), (0, 3), (1, 4), (2, 0), (2, 4), (3, 1), (3, 2), (3, 3), (3, 4)),
    # Methuselahs (small seeds that live a long time)
    "r_pentomino": ((0, 1), (0, 2), (1, 0), (1, 1), (2, 1)),
    "acorn": ((0, 1), (1, 3), (2, 0), (2, 1), (2, 4), (2, 5), (2, 6)),
    # Gosper glider gun (period 30, fires a glider southeast forever)
    "gosper_glider_gun": (
        (0, 24), (1, 22), (1, 24), (2, 12), (2, 13), (2, 20), (2, 21), (2, 34), (2, 35),
        (3, 11), (3, 15), (3, 20), (3, 21), (3, 34), (3, 35),
        (4, 0), (4, 1), (4, 10), (4, 16), (4, 20), (4, 21),
        (5, 0), (5, 1), (5, 10), (5, 14), (5, 16), (5, 17), (5, 22), (5, 24),
        (6, 10), (6, 16), (6, 24),
        (7, 11), (7, 15),
        (8, 12), (8, 13),
    ),
}


class GameOfLife:
    """A life-like cellular automaton on a rectangular grid.

    Parameters
    ----------
    shape:
        Grid size ``(rows, cols)``.
    birth, survive:
        Neighbour counts for which a dead cell becomes alive / a live cell
        stays alive. Defaults give Conway's original B3/S23 rule.
    wrap:
        If True the grid is a torus (edges wrap around); if False the border
        behaves as permanently dead cells.
    """

    def __init__(
        self,
        shape: tuple[int, int] = (64, 64),
        birth: Iterable[int] = (3,),
        survive: Iterable[int] = (2, 3),
        wrap: bool = True,
    ) -> None:
        self.shape = (int(shape[0]), int(shape[1]))
        self.birth = frozenset(int(b) for b in birth)
        self.survive = frozenset(int(s) for s in survive)
        self.wrap = bool(wrap)
        self.generation = 0
        self.grid: np.ndarray = np.zeros(self.shape, dtype=np.uint8)

    # ------------------------------------------------------------------ setup

    def randomize(self, density: float = 0.3, seed: int | None = None) -> None:
        """Fill the grid from a Bernoulli(density) soup."""
        rng = np.random.default_rng(seed)
        self.grid = (rng.random(self.shape) < density).astype(np.uint8)
        self.generation = 0

    def add_pattern(self, pattern: str | Sequence[tuple[int, int]], top_left: tuple[int, int] = (0, 0)) -> None:
        """Stamp a named pattern (see ``PATTERNS``) or raw (row, col) list."""
        cells = PATTERNS[pattern] if isinstance(pattern, str) else tuple(pattern)
        r0, c0 = top_left
        rows, cols = self.shape
        cells = [(r0 + r, c0 + c) for r, c in cells]
        for rr, cc in cells:                    # check them all before touching the grid
            if not (0 <= rr < rows and 0 <= cc < cols):
                raise ValueError(f"cell ({rr}, {cc}) falls outside the {rows}x{cols} grid")
        for rr, cc in cells:
            self.grid[rr, cc] = 1

    def clear(self) -> None:
        self.grid[:] = 0
        self.generation = 0

    # ------------------------------------------------------------------- step

    def _neighbour_count(self) -> np.ndarray:
        """Sum of the eight Moore neighbours for every cell."""
        g = self.grid
        if self.wrap:
            total = np.zeros(self.shape, dtype=np.int64)
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if (dr, dc) == (0, 0):
                        continue
                    total += np.roll(np.roll(g, dr, axis=0), dc, axis=1)
            return total
        padded = np.pad(g, 1)
        return sum(
            padded[1 + dr : 1 + dr + self.shape[0], 1 + dc : 1 + dc + self.shape[1]]
            for dr in (-1, 0, 1)
            for dc in (-1, 0, 1)
            if (dr, dc) != (0, 0)
        )

    def step(self) -> np.ndarray:
        """Advance one generation and return the new grid."""
        n = self._neighbour_count()
        alive = self.grid.astype(bool)
        born = ~alive & np.isin(n, sorted(self.birth))
        survives = alive & np.isin(n, sorted(self.survive))
        self.grid = (born | survives).astype(np.uint8)
        self.generation += 1
        return self.grid

    def run(self, n: int) -> np.ndarray:
        """Advance ``n`` generations; returns an array of the ``n`` resulting grids."""
        history = np.empty((n, *self.shape), dtype=np.uint8)
        for i in range(n):
            history[i] = self.step()
        return history

    @property
    def population(self) -> int:
        return int(self.grid.sum())
