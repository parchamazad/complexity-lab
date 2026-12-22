"""Langton's ant — a two-state turmite famous for emergent order.

Trivial rules: on a white cell turn right, on a black cell turn left;
flip the cell; step forward. From an empty grid the ant wanders
chaotically for about ten thousand steps, then locks into building an
infinite diagonal "highway" — a textbook example of emergence.
"""

from __future__ import annotations

import numpy as np

# Compass directions as (row, col) deltas: up, right, down, left.
_DIRECTIONS: tuple[tuple[int, int], ...] = ((-1, 0), (0, 1), (1, 0), (0, -1))


class LangtonsAnt:
    """Langton's ant on a grid.

    Parameters
    ----------
    shape:
        Grid size ``(rows, cols)``.
    rules:
        Turn instruction per cell state, indexed left-to-right from state 0.
        The classic ant is ``"RL"``: turn right on white, left on black.
        Longer strings (e.g. ``"RLRR"``) give multi-state turmites.
    wrap:
        If True the ant walks on a torus; if False it is confined by
        the walls: an ant that walks into one stays put and turns round.
    """

    def __init__(
        self,
        shape: tuple[int, int] = (64, 64),
        rules: str = "RL",
        wrap: bool = True,
    ) -> None:
        rules = rules.upper()
        if not rules or any(ch not in "LRUN" for ch in rules):
            raise ValueError(f"rules may only contain L/R/U/N, got {rules!r}")
        self.shape = (int(shape[0]), int(shape[1]))
        self.rules = rules
        self.wrap = bool(wrap)
        self.grid: np.ndarray = np.zeros(self.shape, dtype=np.uint8)
        self.pos: tuple[int, int] = (self.shape[0] // 2, self.shape[1] // 2)
        self.direction: int = 0  # index into _DIRECTIONS
        self.steps_taken = 0

    def _turn(self, state: int) -> None:
        turn = self.rules[state]
        if turn == "L":
            self.direction = (self.direction - 1) % 4
        elif turn == "R":
            self.direction = (self.direction + 1) % 4
        elif turn == "U":
            self.direction = (self.direction + 2) % 4
        # "N": no turn.

    def step(self) -> np.ndarray:
        """Advance the ant one tick and return the grid."""
        r, c = self.pos
        state = int(self.grid[r, c])
        self._turn(state)
        self.grid[r, c] = (state + 1) % len(self.rules)
        dr, dc = _DIRECTIONS[self.direction]
        nr, nc = r + dr, c + dc
        if self.wrap:
            nr %= self.shape[0]
            nc %= self.shape[1]
        else:
            nr = min(max(nr, 0), self.shape[0] - 1)
            nc = min(max(nc, 0), self.shape[1] - 1)
            if (nr, nc) == (r, c):  # bumped the wall: stay put and face the other way
                self.direction = (self.direction + 2) % 4
        self.pos = (nr, nc)
        self.steps_taken += 1
        return self.grid

    def run(self, n: int) -> np.ndarray:
        """Advance ``n`` ticks; returns an array of the ``n`` grids."""
        history = np.empty((n, *self.shape), dtype=np.uint8)
        for i in range(n):
            history[i] = self.step()
        return history

    @property
    def black_cells(self) -> int:
        """Number of cells not in the base state."""
        return int((self.grid > 0).sum())
