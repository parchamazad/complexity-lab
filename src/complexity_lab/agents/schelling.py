"""Schelling's segregation model (1971) — mild preference, strong division.

Agents come in two colours on a grid with empty cells. Each agent is
*satisfied* if at least ``threshold`` of its occupied neighbours share its
colour; dissatisfied agents relocate to a random empty cell. Schelling's
shock: even a mild threshold (~0.3) produces strong segregation — the
macro outcome nobody chose.
"""

from __future__ import annotations

import numpy as np


class Schelling:
    """Two-group segregation model on a toroidal grid.

    Parameters
    ----------
    shape:
        Grid size.
    empty_fraction:
        Share of cells left vacant.
    threshold:
        Required fraction of like-coloured occupied neighbours.
    """

    def __init__(
        self,
        shape: tuple[int, int] = (50, 50),
        *,
        empty_fraction: float = 0.15,
        threshold: float = 0.3,
        seed: int | None = None,
    ) -> None:
        if not 0.0 <= empty_fraction < 1.0:
            raise ValueError("empty_fraction must be in [0, 1)")
        self.shape = (int(shape[0]), int(shape[1]))
        self.threshold = float(threshold)
        self.rng = np.random.default_rng(seed)
        self.round = 0

        cells = self.rng.permutation(self.shape[0] * self.shape[1])
        n_empty = int(len(cells) * empty_fraction)
        grid = np.zeros(len(cells), dtype=np.int8)
        grid[cells[:n_empty]] = 0                      # vacant
        grid[cells[n_empty : n_empty + (len(cells) - n_empty) // 2]] = 1
        grid[cells[n_empty + (len(cells) - n_empty) // 2 :]] = 2
        self.grid = grid.reshape(self.shape)

    # ------------------------------------------------------------------ core

    def _occupied_neighbours(self) -> np.ndarray:
        """Count of Moore neighbours that are occupied (any colour)."""
        occupied = (self.grid != 0).astype(np.int32)
        return sum(np.roll(np.roll(occupied, dr, 0), dc, 1)
                   for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                   if (dr, dc) != (0, 0))

    def _like_neighbours(self) -> np.ndarray:
        """Count of Moore neighbours with the same colour as each cell."""
        like = np.zeros(self.shape, dtype=np.int32)
        for colour in (1, 2):
            same = (self.grid == colour).astype(np.int32)
            like += (self.grid == colour) * sum(
                np.roll(np.roll(same, dr, 0), dc, 1)
                for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)
            )
        return like

    def satisfaction_grid(self) -> np.ndarray:
        """Fraction of like neighbours per cell (0 where isolated/empty)."""
        occupied = self._occupied_neighbours()
        like = self._like_neighbours()
        safe = np.where(occupied > 0, occupied, 1)
        frac = np.where(occupied > 0, like / safe, 0.0)
        return frac

    def step(self) -> int:
        """One relocation round (all unhappy agents move in random order).

        Returns the number of agents that moved.
        """
        occupied = self._occupied_neighbours()
        like = self._like_neighbours()
        happy = (occupied == 0) | (like >= self.threshold * occupied - 1e-9)      # 0.75 * 8 is 6, even off by a rounding
        unhappy_mask = (self.grid != 0) & ~happy
        unhappy_cells = [tuple(p) for p in np.argwhere(unhappy_mask)]
        empty_cells = [tuple(p) for p in np.argwhere(self.grid == 0)]
        if not unhappy_cells or not empty_cells:
            self.round += 1
            return 0

        self.rng.shuffle(unhappy_cells)
        moved = 0
        for cell in unhappy_cells:
            if not empty_cells:
                break
            i = self.rng.integers(len(empty_cells))
            dest = empty_cells[i]
            self.grid[dest] = self.grid[cell]
            self.grid[cell] = 0
            empty_cells[i] = cell  # the vacated cell becomes available
            moved += 1
        self.round += 1
        return moved

    def run(self, max_rounds: int = 60) -> list[int]:
        """Iterate until nobody moves; returns moves-per-round history.

        Nobody moves when everybody is content, or when no cell is vacant.
        """
        history = []
        for _ in range(max_rounds):
            moved = self.step()
            history.append(moved)
            if moved == 0:
                break
        return history

    # ---------------------------------------------------------------- metrics

    def segregation_index(self) -> float:
        """Mean like-fraction over agents that have at least one neighbour (vacant cells excluded)."""
        frac = self.satisfaction_grid()
        occupied = self._occupied_neighbours()
        mask = (self.grid != 0) & (occupied > 0)
        return float(frac[mask].mean()) if mask.any() else 0.0

    def dissatisfied_count(self) -> int:
        occupied = self._occupied_neighbours()
        like = self._like_neighbours()
        unhappy = (self.grid != 0) & (occupied > 0) & (like < self.threshold * occupied)
        return int(unhappy.sum())
