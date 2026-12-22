"""Chaos you can watch: the double pendulum.

Two rods, two masses, four state variables, zero randomness — and orbits
so sensitive that a 1e-8 change in starting angle completely changes the
dance within seconds. Energy is exactly conserved by the equations; RK4
holds it near-flat, which doubles as a numerics check.

The equations below are the standard Lagrangian result for point masses
on massless rods; Shinbrot, Grebogi, Wisdom & Yorke (1992) measured the chaos
in a real one.
"""

from __future__ import annotations

import numpy as np

from complexity_lab.utils import rk4_trajectory


def _rhs(state: np.ndarray, m1: float, m2: float, l1: float, l2: float, g: float) -> np.ndarray:
    t1, w1, t2, w2 = state
    d = t1 - t2
    den = 2 * m1 + m2 - m2 * np.cos(2 * d)
    a1 = (
        -g * (2 * m1 + m2) * np.sin(t1)
        - m2 * g * np.sin(t1 - 2 * t2)
        - 2 * np.sin(d) * m2 * (w2 * w2 * l2 + w1 * w1 * l1 * np.cos(d))
    ) / (l1 * den)
    a2 = (
        2 * np.sin(d)
        * (w1 * w1 * l1 * (m1 + m2) + g * (m1 + m2) * np.cos(t1) + w2 * w2 * l2 * m2 * np.cos(d))
    ) / (l2 * den)
    return np.array([w1, a1, w2, a2])


def integrate(
    state0,
    t_max: float = 20.0,
    dt: float = 0.001,
    *,
    m1: float = 1.0,
    m2: float = 1.0,
    l1: float = 1.0,
    l2: float = 1.0,
    g: float = 9.81,
) -> tuple[np.ndarray, np.ndarray]:
    """RK4-integrate the double pendulum; returns (times, trajectory (n+1, 4))."""
    n = int(round(t_max / dt))
    traj = rk4_trajectory(lambda s: _rhs(s, m1, m2, l1, l2, g), state0,
                          dt=dt, n_steps=n)
    return dt * np.arange(n + 1), traj


def positions(traj: np.ndarray, *, l1: float = 1.0, l2: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Bob positions (tip of arm 1, tip of arm 2) from a trajectory."""
    x1 = l1 * np.sin(traj[:, 0])
    y1 = -l1 * np.cos(traj[:, 0])
    x2 = x1 + l2 * np.sin(traj[:, 2])
    y2 = y1 - l2 * np.cos(traj[:, 2])
    return np.column_stack((x1, y1)), np.column_stack((x2, y2))


def energy(
    traj: np.ndarray,
    *,
    m1: float = 1.0,
    m2: float = 1.0,
    l1: float = 1.0,
    l2: float = 1.0,
    g: float = 9.81,
) -> np.ndarray:
    """Total mechanical energy along a trajectory (should be ~constant)."""
    t1, w1, t2, w2 = traj[:, 0], traj[:, 1], traj[:, 2], traj[:, 3]
    y1 = -l1 * np.cos(t1)
    y2 = y1 - l2 * np.cos(t2)
    v1_sq = (l1 * w1) ** 2
    vx2 = l1 * w1 * np.cos(t1) + l2 * w2 * np.cos(t2)
    vy2 = l1 * w1 * np.sin(t1) + l2 * w2 * np.sin(t2)
    v2_sq = vx2**2 + vy2**2
    ke = 0.5 * m1 * v1_sq + 0.5 * m2 * v2_sq
    pe = m1 * g * y1 + m2 * g * y2
    return ke + pe
