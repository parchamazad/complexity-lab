"""The Newton fractal — chaos hidden inside solving an equation.

Apply Newton's root-finding iteration ``z → z − p(z)/p'(z)`` to every
pixel of the complex plane. Almost every pixel of zⁿ − 1 converges to one
of p's roots (other polynomials can trap whole regions in a cycle: z³ − 2z + 2
does, between 0 and 1), and the *set of pixels converging to a given root* has a fractal
boundary: points a whisker apart can fly to opposite corners. The basin
boundaries are where the iteration behaves chaotically.
"""

from __future__ import annotations

import numpy as np


def _complex_grid(width: int, height: int, center: complex, scale: float) -> np.ndarray:
    re = np.linspace(center.real - scale * width / height, center.real + scale * width / height, width)
    im = np.linspace(center.imag + scale, center.imag - scale, height)
    return re[None, :] + 1j * im[:, None]


def newton_fractal(
    coeffs: np.ndarray,
    width: int = 481,
    height: int = 361,
    *,
    center: complex = 0j,
    scale: float = 1.8,
    max_iter: int = 40,
    tol: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Basin index and iteration count for every pixel.

    Parameters
    ----------
    coeffs:
        Polynomial coefficients, highest power first (numpy convention),
        e.g. ``[1, 0, 0, -1]`` for z³ − 1.

    Returns
    -------
    basin:
        (height, width) int array: index into ``np.roots(coeffs)``, or -1 if not
        converged within ``max_iter``.
    iterations:
        (height, width) int array of steps to convergence (0 if never).
    """
    coeffs = np.asarray(coeffs, dtype=complex)
    dcoeffs = np.polyder(coeffs)
    roots = np.roots(coeffs)
    grid = _complex_grid(width, height, center, scale)

    z = grid.copy()
    basin = np.full(grid.shape, -1, dtype=np.int64)
    iterations = np.zeros(grid.shape, dtype=np.int64)
    active = np.ones(grid.shape, dtype=bool)

    for i in range(1, max_iter + 1):
        za = z[active]
        pz = np.polyval(coeffs, za)
        dpz = np.polyval(dcoeffs, za)
        safe = np.abs(dpz) > 1e-13  # avoid the division blowup at p'(z)=0
        za[safe] = za[safe] - pz[safe] / dpz[safe]
        z[active] = za
        dists = np.abs(z[..., None] - roots[None, None, :])  # (H, W, n_roots)
        closest = dists.argmin(axis=2)
        converged = active & (dists.min(axis=2) < tol)
        basin[converged] = closest[converged]
        iterations[converged] = i
        active &= ~converged
        if not active.any():
            break

    return basin, iterations
