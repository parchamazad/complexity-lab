"""The forest-fire model (Bak, Chen, Drossel & Schwabl).

A grid of empty cells, trees and fires:

- burning cell -> empty (fire burns out)
- tree with at least one burning neighbour among its eight -> burning (local
  spread; Drossel & Schwabl's fire spreads to nearest neighbours only)
- empty -> tree with probability ``p_growth`` (regrowth)
- any tree -> struck by lightning with probability ``f_ignite``

With lightning far rarer than growth, and growth far slower than burning
(f ≪ p ≪ 1; Drossel & Schwabl 1992), fires come in a very broad range of
sizes: the next big fire is always preparing itself in the gaps of the
last one. Whether the sizes follow a true power law is disputed
(Grassberger 2002; Pruessner & Jensen 2002), and notebook 07 does not
measure them.
"""

from __future__ import annotations

import numpy as np

EMPTY, TREE, FIRE = 0, 1, 2


class ForestFire:
    """Forest-fire model on an L×L grid with periodic boundaries."""

    def __init__(
        self,
        shape: tuple[int, int] = (64, 64),
        *,
        p_growth: float = 0.02,
        f_ignite: float = 2e-4,
        initial_tree_density: float = 0.5,
        seed: int | None = None,
    ) -> None:
        for name, value in (("p_growth", p_growth), ("f_ignite", f_ignite), ("initial_tree_density", initial_tree_density)):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")
        self.shape = (int(shape[0]), int(shape[1]))
        self.p_growth = float(p_growth)
        self.f_ignite = float(f_ignite)
        self.rng = np.random.default_rng(seed)
        self.time = 0

        trees = self.rng.random(self.shape) < initial_tree_density
        self.grid = np.where(trees, TREE, EMPTY).astype(np.uint8)

        # Trees that caught fire in the most recent step, from a neighbour or from
        # lightning: a per-step count, not the size of a whole fire.
        self.last_fire_size = 0

    def _fire_neighbours(self) -> np.ndarray:
        fire = (self.grid == FIRE).astype(np.int32)
        return sum(np.roll(np.roll(fire, dr, 0), dc, 1)
                   for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0))

    def step(self) -> np.ndarray:
        """Advance one tick; returns the grid."""
        fire = self.grid == FIRE
        tree = self.grid == TREE
        empty = self.grid == EMPTY

        ignited = tree & ((self._fire_neighbours() > 0) | (self.rng.random(self.shape) < self.f_ignite))
        regrow = empty & (self.rng.random(self.shape) < self.p_growth)

        self.grid = np.where(ignited, FIRE, np.where(fire, EMPTY, np.where(regrow | tree, TREE, EMPTY))).astype(np.uint8)
        self.last_fire_size = int(ignited.sum())
        self.time += 1
        return self.grid

    def counts(self) -> tuple[int, int, int]:
        return (
            int((self.grid == EMPTY).sum()),
            int((self.grid == TREE).sum()),
            int((self.grid == FIRE).sum()),
        )

    def run(self, steps: int, record_fires: bool = True) -> list[int]:
        """Run ``steps`` ticks; optionally returns the per-step burned areas."""
        history = []
        for _ in range(steps):
            self.step()
            if record_fires and self.last_fire_size > 0:
                history.append(self.last_fire_size)
        return history
