"""Spatial Prisoner's Dilemma on a lattice (Nowak & May 1992).

Each cell plays its 8 Moore neighbours, scoring R=1 (mutual cooperation),
T=b (temptation: defect against cooperator), S=0, P=0. Cells then
synchronously adopt the highest-scoring strategy among themselves and
their neighbours. For temptations between 1 and 2 cooperators and defectors
wage an endless spatial war — static fractals, moving fronts, kaleidoscope
symmetries — proving that *space alone* can let cooperation survive
despite the dilemma, with no memory, reputation or kinship.

One difference from Nowak & May: they let each cell also play itself, and
this model does not. It changes the details. From a single defector at
b = 1.85 or 1.9 on a 99 × 99 lattice this model freezes with 91 % cooperators;
with self-play the pattern keeps changing, between 16 % and 46 %
(generations 200–400).
"""

from __future__ import annotations

import numpy as np

COOPERATE, DEFECT = 1, 0


class SpatialPrisonersDilemma:
    """Nowak-May evolutionary PD on a toroidal lattice.

    Parameters
    ----------
    L:
        Lattice side, at least 3 so that a cell's neighbours are all different.
    b:
        Temptation payoff for defecting against a cooperator, from 1 to 2.
        At b = 1 there is no temptation left, and so no dilemma.
    neighborhood:
        "moore" (8 neighbours) or "von_neumann" (4 neighbours).
    """

    def __init__(self, L: int = 60, b: float = 1.6, *, neighborhood: str = "moore", seed: int | None = None) -> None:
        if neighborhood not in ("moore", "von_neumann"):
            raise ValueError(f"unknown neighborhood {neighborhood!r}")
        if not 1.0 <= b <= 2.0:
            raise ValueError(f"temptation b must be in [1, 2] for the classic regime, got {b}")
        if L < 3:
            raise ValueError("L must be at least 3")
        self.L = int(L)
        self.b = float(b)
        self.neighborhood = neighborhood
        self.rng = np.random.default_rng(seed)
        self.generation = 0
        self.strategy = (self.rng.random((self.L, self.L)) < 0.5).astype(np.uint8)

    # ------------------------------------------------------------------ core

    def _payoff(self) -> np.ndarray:
        """Total payoff each cell collects against its neighbours (no self-play)."""
        s = self.strategy.astype(np.int64)
        shifts = ((-1, 0), (1, 0), (0, -1), (0, 1))
        if self.neighborhood == "moore":
            shifts += ((-1, -1), (-1, 1), (1, -1), (1, 1))
        cooperators = sum(np.roll(np.roll(s, dr, 0), dc, 1) for dr, dc in shifts)
        # C earns 1 per cooperating neighbour, D earns b. One product, not b added up neighbour
        # by neighbour: at b = 4/3 six of those come to 7.999999999999999 and miss a tie with 8.
        return np.where(self.strategy == COOPERATE, 1.0, self.b) * cooperators

    def step(self) -> np.ndarray:
        """One synchronous generation: adopt the best-scoring nearby strategy."""
        payoff = self._payoff()
        best = payoff.copy()
        best_strategy = self.strategy.copy()
        shifts = ((-1, 0), (1, 0), (0, -1), (0, 1))
        if self.neighborhood == "moore":
            shifts += ((-1, -1), (-1, 1), (1, -1), (1, 1))
        for dr, dc in shifts:
            p = np.roll(np.roll(payoff, dr, 0), dc, 1)
            s = np.roll(np.roll(self.strategy, dr, 0), dc, 1)
            better = p > best
            best = np.where(better, p, best)
            best_strategy = np.where(better, s, best_strategy)
        self.strategy = best_strategy.astype(np.uint8)
        self.generation += 1
        return self.strategy

    def run(self, generations: int = 50) -> np.ndarray:
        history = np.empty((generations, self.L, self.L), dtype=np.uint8)
        for i in range(generations):
            history[i] = self.step()
        return history

    # ------------------------------------------------------------- variants

    def randomize(self, cooperation_fraction: float = 0.5) -> None:
        """Random strategy field with the given share of cooperators."""
        self.strategy = (self.rng.random((self.L, self.L)) < cooperation_fraction).astype(np.uint8)
        self.generation = 0

    def seed_single_defector(self, site: tuple[int, int] | None = None) -> None:
        """All cooperators except one defector, the start Nowak & May used."""
        self.strategy = np.full((self.L, self.L), COOPERATE, dtype=np.uint8)
        if site is None:
            site = (self.L // 2, self.L // 2)
        self.strategy[site] = DEFECT
        self.generation = 0

    @property
    def cooperation_fraction(self) -> float:
        return float(self.strategy.mean())
