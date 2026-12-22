"""Boids — Reynolds' flocking model (1987).

Three local rules per bird, no leader and no global plan:

1. **Separation** — steer away from crowding neighbours.
2. **Alignment** — steer toward the average heading of neighbours.
3. **Cohesion** — steer toward the centre of mass of neighbours.

 neighbour = within ``perception``; every computation is a vectorised
O(n²) pairwise pass, which is plenty for a few hundred boids.
"""

from __future__ import annotations

import numpy as np


class Boids:
    """A flock on a square torus of side ``size``.

    Parameters
    ----------
    n_boids, size:
        Population and box side length.
    perception, separation_radius:
        Distance cut-offs for the social rules ("neighbour" vs "too close").
    weights:
        Strengths of (separation, alignment, cohesion).
    max_speed, max_force:
        Every boid flies at exactly ``max_speed``. ``max_force`` limits each of the three
        steering forces on its own, before the weights, not their sum.
    """

    def __init__(
        self,
        n_boids: int = 150,
        size: float = 100.0,
        *,
        perception: float = 12.0,
        separation_radius: float = 4.0,
        weights: tuple[float, float, float] = (1.5, 1.0, 1.0),
        max_speed: float = 3.0,
        max_force: float = 0.15,
        seed: int | None = None,
    ) -> None:
        self.n_boids = int(n_boids)
        self.size = float(size)
        self.perception = float(perception)
        self.separation_radius = float(separation_radius)
        self.weights = weights
        self.max_speed = float(max_speed)
        self.max_force = float(max_force)
        self.rng = np.random.default_rng(seed)

        self.positions = self.rng.uniform(0, self.size, (self.n_boids, 2))
        headings = self.rng.uniform(0, 2 * np.pi, self.n_boids)
        self.velocities = self.max_speed * np.column_stack(
            (np.cos(headings), np.sin(headings))
        )

    # ------------------------------------------------------------------ helpers

    def _wrapped_deltas(self) -> tuple[np.ndarray, np.ndarray]:
        """Pairwise displacement (n,n,2) under the minimum-image convention."""
        d = self.positions[:, None, :] - self.positions[None, :, :]
        d -= self.size * np.round(d / self.size)
        dist = np.linalg.norm(d, axis=2)
        return d, dist

    def _limit(self, force: np.ndarray) -> np.ndarray:
        """Clip force vectors to max_force, keeping direction."""
        norms = np.linalg.norm(force, axis=1, keepdims=True)
        scale = np.where(norms > self.max_force, self.max_force / np.maximum(norms, 1e-9), 1.0)
        return force * scale

    # ------------------------------------------------------------------- step

    def step(self) -> np.ndarray:
        delta, dist = self._wrapped_deltas()
        eye = np.eye(self.n_boids, dtype=bool)
        neighbours = (dist < self.perception) & ~eye
        close = (dist < self.separation_radius) & ~eye
        n_neighbours = neighbours.sum(axis=1, keepdims=True)
        n_close = close.sum(axis=1, keepdims=True)

        w_sep, w_ali, w_coh = self.weights
        force = np.zeros_like(self.velocities)

        # Separation: distance-weighted push away from the too-close crowd.
        # delta points from the neighbour to this boid, so the push is +delta / d^3.
        # (Until 2026-11-30 the sign was inverted and "separation" pulled boids
        # together: the flock settled 0.4 apart inside a separation radius of 4.)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv_dist3 = np.where(close[:, :, None], delta / np.maximum(dist, 1e-9)[:, :, None] ** 3, 0.0)
            sep = inv_dist3.sum(axis=1)
            sep = np.where(n_close > 0, sep / np.maximum(n_close, 1), 0.0)
        force += w_sep * self._limit(sep)

        # Alignment: match the neighbours' mean velocity.
        ali = np.where(n_neighbours > 0, (neighbours @ self.velocities) / np.maximum(n_neighbours, 1), 0.0)
        force += w_ali * self._limit(ali - self.velocities)

        # Cohesion: steer toward the neighbours' centre of mass.
        # The centre is the mean of the wrapped offsets to each neighbour. (Until 2026-12-21 it
        # averaged raw coordinates and wrapped afterwards, so a neighbourhood straddling the
        # edge of the box pulled toward the middle of the box.)
        offsets = -(neighbours[:, :, None] * delta).sum(axis=1)          # delta points neighbour -> self
        to_centre = np.where(n_neighbours > 0, offsets / np.maximum(n_neighbours, 1), 0.0)
        norms = np.linalg.norm(to_centre, axis=1, keepdims=True)
        desired = np.where(norms > 0, to_centre / np.maximum(norms, 1e-9) * self.max_speed, 0.0)
        force += w_coh * self._limit(desired - self.velocities)

        self.velocities = self.velocities + force
        speed = np.linalg.norm(self.velocities, axis=1, keepdims=True)
        self.velocities = np.where(speed > 0, self.velocities / np.maximum(speed, 1e-9) * self.max_speed, 0)
        self.positions = (self.positions + self.velocities) % self.size
        return self.positions

    def run(self, n: int) -> np.ndarray:
        """Advance ``n`` steps; returns positions history (n+1, n_boids, 2)."""
        history = np.empty((n + 1, self.n_boids, 2))
        history[0] = self.positions
        for i in range(1, n + 1):
            history[i] = self.step()
        return history

    # -------------------------------------------------------------- metrics

    def order_parameter(self) -> float:
        """|mean unit heading|: 0 = gas, 1 = perfectly aligned flock."""
        v = self.velocities / np.maximum(np.linalg.norm(self.velocities, axis=1, keepdims=True), 1e-9)
        return float(np.linalg.norm(v.mean(axis=0)))

    def mean_nearest_neighbour_distance(self) -> float:
        _, dist = self._wrapped_deltas()
        np.fill_diagonal(dist, np.inf)
        return float(dist.min(axis=1).mean())
