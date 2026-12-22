"""Ant trails — stigmergy: the trail is the algorithm.

Ants don't coordinate; they modify. Each ant lays pheromone, and each ant
prefers to walk where pheromone already lies. Two feedback loops in
tension — amplification (follow + lay) and forgetting (evaporation) —
let a colony of memoryless ants discover food, mark the route home, and
when the food runs out, let the trail fade away.

This compact lattice model captures the mechanism: ants random-walk with
a bias toward pheromone, pick up food at food piles, and deposit trail
only while carrying food home.
"""

from __future__ import annotations

import numpy as np


class AntTrails:
    """Lattice ants with a pheromone field on a torus.

    Parameters
    ----------
    shape:
        Grid size.
    n_ants:
        Population.
    nest:
        Home cell (ants start here and deliver food here).
    food_sites:
        List of (r, c) food piles; each starts with ``food_per_pile`` units.
    evaporation:
        Fraction of pheromone removed per tick.
    noise:
        Size of the random kick (a Gumbel draw) added to each neighbour's
        pheromone score before an ant steps to the best one: 0 always takes
        the strongest neighbour, large values are a plain random walk. Ants
        carrying food feel 0.4 of it. (Until 2026-12-21 this was ignored and
        the kick was always the present default.)
    """

    def __init__(
        self,
        shape: tuple[int, int] = (64, 64),
        *,
        n_ants: int = 150,
        nest: tuple[int, int] | None = None,
        food_sites: list[tuple[int, int]] | None = None,
        food_per_pile: int = 400,
        evaporation: float = 0.01,
        noise: float = 1.5,
        seed: int | None = None,
    ) -> None:
        self.shape = (int(shape[0]), int(shape[1]))
        self.n_ants = int(n_ants)
        self.nest = (self.shape[0] // 2, self.shape[1] // 2) if nest is None else tuple(nest)
        self.food_sites = (
            [(self.shape[0] // 2, self.shape[1] // 6), (self.shape[0] // 6, self.shape[1] // 2)]
            if food_sites is None
            else [tuple(s) for s in food_sites]
        )
        self.food_remaining = {s: int(food_per_pile) for s in self.food_sites}
        self.evaporation = float(evaporation)
        self.noise = float(noise)
        self.rng = np.random.default_rng(seed)
        self.time = 0

        self.pheromone = np.zeros(self.shape, dtype=float)
        self.ant_pos = np.tile(np.array(self.nest), (self.n_ants, 1))
        self.carrying = np.zeros(self.n_ants, dtype=bool)
        self.food_delivered = 0

    # ------------------------------------------------------------------ core

    def _neighbor_values(self, field: np.ndarray) -> np.ndarray:
        """(N, 4) field values at each ant's 4 neighbours, in fixed order."""
        r, c = self.ant_pos[:, 0], self.ant_pos[:, 1]
        R, C = self.shape
        return np.stack(
            [
                field[(r - 1) % R, c], field[(r + 1) % R, c],
                field[r, (c - 1) % C], field[r, (c + 1) % C],
            ],
            axis=1,
        )

    def step(self) -> float:
        """One tick; returns the food delivered this tick (0 or 1 per ant)."""
        R, C = self.shape
        vals = self._neighbor_values(self.pheromone)
        gumbel = self.rng.gumbel(0.0, 1.0, vals.shape)
        # Foragers: log-scale the field so a nest blob can't trap them;
        # carriers: follow the raw trail home.
        prefs = np.where(
            self.carrying[:, None],
            vals + 0.6 * (self.noise / 1.5) * gumbel,
            np.log1p(vals) + self.noise * gumbel,
        )

        # Carrying ants home-in on the nest: real ants path-integrate their
        # return vector; here a carrying ant steps to the neighbour closest
        # to the nest with high probability.
        r, c = self.ant_pos[:, 0], self.ant_pos[:, 1]
        nr, nc = self.nest

        def gap(a, b, side):                 # the short way round the torus
            d = np.abs(a - b) % side
            return np.minimum(d, side - d)

        nest_dirs = np.stack([gap(r - 1, nr, R) + gap(c, nc, C), gap(r + 1, nr, R) + gap(c, nc, C),
                              gap(r, nr, R) + gap(c - 1, nc, C), gap(r, nr, R) + gap(c + 1, nc, C)], axis=1)
        home_choice = nest_dirs.argmin(axis=1)
        wander = prefs.argmax(axis=1)
        use_home = self.carrying & (self.rng.random(self.n_ants) < 0.8)
        choice = np.where(use_home, home_choice, wander)

        dr = np.array([-1, 1, 0, 0])[choice]
        dc = np.array([0, 0, -1, 1])[choice]
        self.ant_pos[:, 0] = (self.ant_pos[:, 0] + dr) % R
        self.ant_pos[:, 1] = (self.ant_pos[:, 1] + dc) % C

        # Interactions with food and nest.
        delivered = np.zeros(self.n_ants, dtype=bool)
        for site, remaining in list(self.food_remaining.items()):
            at_food = (self.ant_pos[:, 0] == site[0]) & (self.ant_pos[:, 1] == site[1])
            take = at_food & ~self.carrying & (remaining > 0)
            self.carrying[take] = True
            self.food_remaining[site] = remaining - int(take.sum())
        at_nest = (self.ant_pos[:, 0] == self.nest[0]) & (self.ant_pos[:, 1] == self.nest[1])
        drop = at_nest & self.carrying
        self.carrying[drop] = False
        delivered = drop
        self.food_delivered += int(drop.sum())

        # Deposit: strong trail while carrying, nothing while exploring —
        # a lost ant should not reinforce its own confusion.
        strength = np.where(self.carrying, 2.0, 0.0)
        np.add.at(self.pheromone, (self.ant_pos[:, 0], self.ant_pos[:, 1]), strength)
        if delivered.any():
            np.add.at(self.pheromone, (self.nest[0], self.nest[1]), 3.0)

        self.pheromone *= 1.0 - self.evaporation
        self.time += 1
        return float(delivered.sum())

    def run(self, steps: int) -> int:
        for _ in range(steps):
            self.step()
        return self.food_delivered
