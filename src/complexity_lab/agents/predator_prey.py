"""Predator-prey dynamics: Lotka-Volterra ODEs and the Wa-Tor grid world.

Two lenses on the same story. The **Lotka-Volterra** equations are the
mean-field model (1920s): closed orbits, the predators peaking a while
after the prey. **Wa-Tor** (Dewdney, 1984) is the agent-based version — fish and
sharks on a toroidal grid — where the same oscillations *emerge* from
purely local encounters.
"""

from __future__ import annotations

import numpy as np

from complexity_lab.utils import rk4_trajectory

EMPTY, FISH, SHARK = 0, 1, 2


# ----------------------------------------------------------------- mean-field


def lotka_volterra_rhs(
    state: np.ndarray,
    alpha: float = 1.1,   # prey birth
    beta: float = 0.4,    # predation rate
    gamma: float = 0.4,   # predator death
    delta: float = 0.1,   # predator birth per encounter (delta / beta per prey eaten)
) -> np.ndarray:
    x, y = state  # x prey, y predators
    return np.array([alpha * x - beta * x * y, delta * x * y - gamma * y])


def lotka_volterra(
    state0: tuple[float, float] = (10.0, 5.0),
    t_max: float = 50.0,
    dt: float = 0.005,
    **params,
) -> tuple[np.ndarray, np.ndarray]:
    """RK4 integration; returns (times, trajectory with shape (n+1, 2))."""
    n = int(round(t_max / dt))
    traj = rk4_trajectory(lambda s: lotka_volterra_rhs(s, **params), state0,
                          dt=dt, n_steps=n)
    return dt * np.arange(n + 1), traj


def lotka_volterra_invariant(traj: np.ndarray, **params) -> np.ndarray:
    """The conserved quantity V = δx − γ·ln x + βy − α·ln y along an orbit."""
    x, y = traj[:, 0], traj[:, 1]
    alpha, beta, gamma, delta = (
        params.get("alpha", 1.1), params.get("beta", 0.4),
        params.get("gamma", 0.4), params.get("delta", 0.1),
    )
    return delta * x - gamma * np.log(x) + beta * y - alpha * np.log(y)


# --------------------------------------------------------------- agent-based


class Wator:
    """Wa-Tor: fish and sharks on a toroidal grid.

    Rules per tick (animals act in random order):

    - **Fish** swim to a random empty neighbour cell; after
      ``fish_breed`` ticks they leave a child behind, the next time they move.
    - **Sharks** hunt: prefer moving into a fish cell (eating it, resetting
      the starvation clock); otherwise move to an empty cell. They starve
      after ``starvation`` hungry ticks, and breed like fish, after ``shark_breed``.
    """

    def __init__(
        self,
        shape: tuple[int, int] = (64, 64),
        *,
        n_fish: int = 400,
        n_sharks: int = 40,
        fish_breed: int = 8,
        shark_breed: int = 12,
        starvation: int = 6,
        seed: int | None = None,
    ) -> None:
        if n_fish < 0 or n_sharks < 0:
            raise ValueError("n_fish and n_sharks cannot be negative")
        self.shape = (int(shape[0]), int(shape[1]))
        self.fish_breed = int(fish_breed)
        self.shark_breed = int(shark_breed)
        self.starvation = int(starvation)
        self.rng = np.random.default_rng(seed)
        self.tick = 0

        cells = self.rng.choice(
            self.shape[0] * self.shape[1], size=n_fish + n_sharks, replace=False
        )
        self.grid = np.zeros(self.shape, dtype=np.int8)
        self.breed_clock = {}
        self.starve_clock = {}
        rows, cols = np.unravel_index(cells[:n_fish], self.shape)
        for r, c in zip(rows, cols):
            self.grid[r, c] = FISH
            self.breed_clock[(int(r), int(c))] = 0
        rows, cols = np.unravel_index(cells[n_fish:], self.shape)
        for r, c in zip(rows, cols):
            self.grid[r, c] = SHARK
            self.breed_clock[(int(r), int(c))] = 0
            self.starve_clock[(int(r), int(c))] = 0

    def _neighbours(self, r: int, c: int) -> list[tuple[int, int]]:
        rows, cols = self.shape
        return [
            ((r + dr) % rows, (c + dc) % cols)
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
        ]

    def step(self) -> np.ndarray:
        """One tick; returns the grid.

        Every animal acts once, in random order; clocks travel with the animal.
        Breeding leaves a child in the cell the parent just vacated.
        """
        animals = [(int(r), int(c)) for r, c in zip(*np.nonzero(self.grid))]
        self.rng.shuffle(animals)
        eaten = set()        # cells of fish eaten this tick, each now holding the shark that ate it
        for start in animals:
            species = self.grid[start]
            if species == EMPTY or start in eaten:
                continue  # the fish whose turn this was is gone; the shark there has had its turn
            pos, moved, fed = start, False, False
            nbrs = self._neighbours(*start)

            if species == FISH:
                empty = [p for p in nbrs if self.grid[p] == EMPTY]
                if empty:
                    pos = empty[self.rng.integers(len(empty))]
                    self._relocate(start, pos)
                    moved = True
                self.breed_clock[pos] = self.breed_clock.get(pos, 0) + 1
                if moved and self.breed_clock[pos] >= self.fish_breed:
                    self._spawn(start, FISH)
                    self.breed_clock[pos] = 0
            else:  # SHARK
                prey = [p for p in nbrs if self.grid[p] == FISH]
                if prey:
                    pos = prey[self.rng.integers(len(prey))]
                    self._relocate(start, pos)
                    eaten.add(pos)
                    moved, fed = True, True
                else:
                    empty = [p for p in nbrs if self.grid[p] == EMPTY]
                    if empty:
                        pos = empty[self.rng.integers(len(empty))]
                        self._relocate(start, pos)
                        moved = True
                self.starve_clock[pos] = 0 if fed else self.starve_clock.get(pos, 0) + 1
                if self.starve_clock[pos] >= self.starvation:
                    self._die(pos)
                    continue
                self.breed_clock[pos] = self.breed_clock.get(pos, 0) + 1
                if moved and self.breed_clock[pos] >= self.shark_breed:
                    self._spawn(start, SHARK)
                    self.breed_clock[pos] = 0
        self.tick += 1
        return self.grid

    def _relocate(self, src: tuple[int, int], dest: tuple[int, int]) -> None:
        """Move the animal from src to dest (dest must hold EMPTY or prey)."""
        self.grid[dest] = self.grid[src]
        self.grid[src] = EMPTY
        self.breed_clock[dest] = self.breed_clock.pop(src)
        if src in self.starve_clock:
            self.starve_clock[dest] = self.starve_clock.pop(src)

    def _spawn(self, at: tuple[int, int], species: int) -> None:
        self.grid[at] = species
        self.breed_clock[at] = 0
        if species == SHARK:
            self.starve_clock[at] = 0

    def _die(self, at: tuple[int, int]) -> None:
        self.grid[at] = EMPTY
        self.breed_clock.pop(at, None)
        self.starve_clock.pop(at, None)

    def counts(self) -> tuple[int, int]:
        return int((self.grid == FISH).sum()), int((self.grid == SHARK).sum())
