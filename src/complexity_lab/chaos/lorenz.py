"""The Lorenz system — the butterfly that launched chaos theory.

Lorenz (1963) truncated fluid-convection equations to three ODEs and found
a "strange attractor": orbits never repeat, never escape, and neighbours
diverge exponentially (λ ≈ 0.9 at the classic parameters) — deterministic
nonperiodic flow, the original mathematical butterfly.
"""

from __future__ import annotations

import numpy as np

from complexity_lab.utils import rk4_trajectory


def lorenz_rhs(
    state: np.ndarray,
    sigma: float = 10.0,
    rho: float = 28.0,
    beta: float = 8.0 / 3.0,
) -> np.ndarray:
    """Right-hand side of the Lorenz equations."""
    x, y, z = state
    return np.array([sigma * (y - x), x * (rho - z) - y, x * y - beta * z])


def integrate(
    state0: np.ndarray | tuple[float, float, float],
    t_max: float = 40.0,
    dt: float = 0.005,
    *,
    sigma: float = 10.0,
    rho: float = 28.0,
    beta: float = 8.0 / 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate with 4th-order Runge-Kutta; returns (times, trajectory).

    The trajectory has shape ``(n_steps + 1, 3)``.
    """
    n = int(round(t_max / dt))
    traj = rk4_trajectory(lambda s: lorenz_rhs(s, sigma, rho, beta), state0,
                          dt=dt, n_steps=n)
    return dt * np.arange(n + 1), traj


def divergence(
    state0: np.ndarray,
    perturbation: np.ndarray | float = 1e-6,
    t_max: float = 20.0,
    dt: float = 0.005,
    **params,
) -> tuple[np.ndarray, np.ndarray]:
    """Distance between two initially-close orbits vs time."""
    eps = (
        np.asarray(perturbation, dtype=float)
        if not np.isscalar(perturbation)
        else np.array([perturbation, 0.0, 0.0])
    )
    t, a = integrate(state0, t_max, dt, **params)
    _, b = integrate(np.asarray(state0, dtype=float) + eps, t_max, dt, **params)
    return t, np.linalg.norm(a - b, axis=1)
