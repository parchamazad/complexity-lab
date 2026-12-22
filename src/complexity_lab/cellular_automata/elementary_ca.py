"""Elementary one-dimensional cellular automata (Wolfram's Rules 0-255).

Each cell looks at itself and its two neighbours — eight possible
neighbourhoods — and rule ``N`` encodes the eight outcomes as the bits of
``N``. Rule 30 is chaotic (it was Wolfram's random-number generator), rule
90 grows a Sierpinski triangle, and rule 110 is Turing-complete (Cook 2004).
"""

from __future__ import annotations

import numpy as np


class ElementaryCA:
    """A 1-D elementary cellular automaton.

    Parameters
    ----------
    rule:
        Wolfram rule number 0-255. Bit ``i`` of the number is the output for
        the neighbourhood whose binary value is ``i`` (111=7 ... 000=0).
    width:
        Number of cells in the ring/row.
    wrap:
        If True the row is a ring; if False cells past the edges read as 0.
    """

    def __init__(self, rule: int = 30, width: int = 101, wrap: bool = False) -> None:
        if not 0 <= int(rule) <= 255:
            raise ValueError(f"rule must be 0-255, got {rule}")
        self.rule = int(rule)
        self.width = int(width)
        self.wrap = bool(wrap)
        # Lookup table: index = 4*left + 2*center + right.
        self.table = ((self.rule >> np.arange(8)) & 1).astype(np.uint8)
        self.row: np.ndarray = np.zeros(self.width, dtype=np.uint8)

    # ------------------------------------------------------------------ setup

    def single_seed(self, position: int | None = None) -> np.ndarray:
        """One live cell in the middle (or at ``position``) of an empty row."""
        position = self.width // 2 if position is None else position
        if not 0 <= position < self.width:
            raise ValueError(f"position must be 0 to {self.width - 1}, got {position}")
        self.row[:] = 0
        self.row[position] = 1
        return self.row

    def random_row(self, density: float = 0.5, seed: int | None = None) -> np.ndarray:
        rng = np.random.default_rng(seed)
        self.row = (rng.random(self.width) < density).astype(np.uint8)
        return self.row

    def set_row(self, values: np.ndarray) -> None:
        values = np.asarray(values, dtype=np.uint8)
        if values.shape != (self.width,):
            raise ValueError(f"expected {self.width} cells, got {values.shape}")
        self.row = values.copy()

    # ------------------------------------------------------------------- step

    def _neighbourhoods(self) -> np.ndarray:
        """Map every cell's (left, center, right) to a table index 0-7."""
        if self.wrap:
            left, right = np.roll(self.row, 1), np.roll(self.row, -1)
        else:
            left, right = np.empty_like(self.row), np.empty_like(self.row)
            left[1:], left[0] = self.row[:-1], 0
            right[:-1], right[-1] = self.row[1:], 0
        return 4 * left + 2 * self.row + right

    def step(self) -> np.ndarray:
        """Advance one generation; returns the new row."""
        self.row = self.table[self._neighbourhoods()]
        return self.row

    def evolve(self, steps: int, initial: np.ndarray | None = None) -> np.ndarray:
        """Run ``steps`` generations and return the space-time history.

        The result has ``steps + 1`` rows, starting with the initial row.
        """
        if initial is not None:
            self.set_row(initial)
        history = np.empty((steps + 1, self.width), dtype=np.uint8)
        history[0] = self.row
        for i in range(1, steps + 1):
            history[i] = self.step()
        return history
