"""Gray-Scott reaction-diffusion (Gray & Scott 1983; Pearson 1993).

Two chemicals on a toroidal grid: U is fed in by the environment at rate
``f``, both are removed (U at ``f``, V at ``f + k``), and V catalyses its
own production from U (``U + 2V → 3V``) while diffusing more slowly. A
slow-diffusing activator on a fast-diffusing substrate is Turing's (1952)
recipe in spirit, but in most of the regimes used here the uniform state
(U = 1, V = 0) is stable: patterns grow from seeded drops as
finite-amplitude structures (Pearson 1993), not from an instability of
the uniform soup.

The numerics are the common interactive form of Pearson's model: an
explicit Euler step of size 1 with Du = 1 and Dv = 0.5, and the nearly
isotropic 3 x 3 Laplacian (centre −1, edge neighbours 0.2, corners 0.05).
The web app (``web/index.html``) uses the same scheme and constants, but it
also clips both chemicals to [0, 1] after every step and the library does
not. The cross-check's inputs never reach the clip; the app's own seeded
discs do, so from that start the two are not the same model.
"""

from __future__ import annotations

import numpy as np


class GrayScott:
    """Gray-Scott system on a toroidal grid.

    Whether a pattern forms depends on (f, k), on the run time and on the
    start. With these constants a single cell of activator diffuses away
    before it can react, so the default start is a disc; ``seed_blobs``
    and ``seed_specks`` document what else works.
    """

    def __init__(
        self,
        shape: tuple[int, int] = (160, 160),
        *,
        f: float = 0.037,
        k: float = 0.060,
        Du: float = 1.0,
        Dv: float = 0.5,
        dt: float = 1.0,
        seed: int | None = None,
    ) -> None:
        self.shape = (int(shape[0]), int(shape[1]))
        self.f = float(f)
        self.k = float(k)
        self.Du = float(Du)
        self.Dv = float(Dv)
        self.dt = float(dt)
        self.rng = np.random.default_rng(seed)
        self.time = 0
        self.seed_disc((self.shape[0] // 2, self.shape[1] // 2))

    def _disc(self, centre: tuple[float, float], radius: float, value_u: float, value_v: float) -> None:
        r0, c0 = centre
        rows = np.minimum(np.abs(np.arange(self.shape[0]) - r0), self.shape[0] - np.abs(np.arange(self.shape[0]) - r0))
        cols = np.minimum(np.abs(np.arange(self.shape[1]) - c0), self.shape[1] - np.abs(np.arange(self.shape[1]) - c0))
        inside = rows[:, None] ** 2 + cols[None, :] ** 2 <= radius ** 2
        self.U[inside] = value_u
        self.V[inside] = value_v

    def seed_disc(self, centre: tuple[float, float], radius: float = 4.0) -> None:
        """Restart from a uniform bath of U with one disc of activator."""
        self.U = np.ones(self.shape)
        self.V = np.zeros(self.shape)
        self._disc(centre, radius, 0.3, 1.0)
        self.time = 0

    def seed_blobs(self, n_blobs: int = 12, radius: float = 4.0) -> None:
        """Restart from ``n_blobs`` discs of activator at random positions.

        Given 8,000 steps at the default constants, (f, k) gives isolated
        spots (0.014, 0.051), parallel stripes (0.058, 0.065), a labyrinth
        (0.037, 0.060), holes in a sheet (0.062, 0.061) or, for many pairs,
        nothing: a uniform sheet (0.039, 0.0578).
        """
        self.U = np.ones(self.shape)
        self.V = np.zeros(self.shape)
        centres = self.rng.uniform(0, self.shape, (n_blobs, 2))
        for r0, c0 in centres:
            self._disc((r0, c0), radius, 0.3, 1.0)
        self.time = 0

    def seed_specks(self, n_specks: int = 12, value: float = 0.5) -> None:
        """Restart from a uniform bath of U with ``n_specks`` single cells of V.

        With the default diffusion constants a single cell dies out. This
        start needs lower diffusion (Du = 0.16, Dv = 0.08 was the library's
        default until 2026-11-30) and 20,000 steps, where it gives isolated
        spots (0.062, 0.061), spots and stripes (0.0545, 0.062), worms
        (0.022, 0.051) and holes (0.026, 0.051).
        """
        self.U[:] = 1.0
        self.V[:] = 0.0
        cells = self.rng.choice(self.V.size, size=n_specks, replace=False)
        self.V.reshape(-1)[cells] = value
        self.time = 0

    def _laplacian(self, A: np.ndarray) -> np.ndarray:
        """Nearly isotropic 3x3 stencil: centre -1, edges 0.2, corners 0.05."""
        up, down = np.roll(A, 1, 0), np.roll(A, -1, 0)
        return (
            0.2 * (up + down + np.roll(A, 1, 1) + np.roll(A, -1, 1))
            + 0.05 * (np.roll(up, 1, 1) + np.roll(up, -1, 1)
                      + np.roll(down, 1, 1) + np.roll(down, -1, 1))
            - A
        )

    def step(self) -> np.ndarray:
        """One update; returns V. Both chemicals advance from the same state."""
        U, V = self.U, self.V
        uvv = U * V * V
        self.U = U + self.dt * (self.Du * self._laplacian(U) - uvv + self.f * (1.0 - U))
        self.V = V + self.dt * (self.Dv * self._laplacian(V) + uvv - (self.f + self.k) * V)
        self.time += 1
        return self.V

    def run(self, steps: int) -> np.ndarray:
        for _ in range(steps):
            self.step()
        return self.V
