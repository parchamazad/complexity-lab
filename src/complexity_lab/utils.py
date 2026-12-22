"""Shared numerical utilities — one Runge-Kutta 4 to rule them all.

Every dynamical model in the lab (Lorenz, double pendulum, Lotka-Volterra,
Kuramoto, Richardson) integrates the same way; before v1.0 each module
carried its own copy of this loop.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def rk4_step(rhs: Callable, x: np.ndarray, dt: float) -> np.ndarray:
    """One RK4 step for ``dx/dt = rhs(x)``; rhs may take a 1-D or scalar state."""
    k1 = rhs(x)
    k2 = rhs(x + dt / 2 * k1)
    k3 = rhs(x + dt / 2 * k2)
    k4 = rhs(x + dt * k3)
    return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def rk4_trajectory(
    rhs: Callable,
    x0: np.ndarray | float,
    *,
    dt: float,
    n_steps: int,
) -> np.ndarray:
    """Integrate ``n_steps`` RK4 steps; returns a trajectory of shape (n+1, ...)."""
    x = np.asarray(x0, dtype=float)
    traj = np.empty((n_steps + 1, *x.shape))
    traj[0] = x
    for i in range(n_steps):
        x = rk4_step(rhs, x, dt)
        traj[i + 1] = x
    return traj
