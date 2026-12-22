"""Replicator dynamics — evolution by selection in the well-mixed limit.

For a symmetric 2-strategy game with row payoff matrix A, the share x of
strategy 0 evolves as

    dx/dt = x·(f₀(x) − f̄(x)),   f₀ = A₀₀x + A₀₁(1−x),  f₁ = A₁₀x + A₁₁(1−x)

the *replicator equation* (Taylor & Jonker 1978). Selection alone — no
mutation, no space, no intelligence — and already the three classic games
partition behaviour:

- **Prisoner's Dilemma**: defection dominates; every interior flow → 0.
- **Hawk-Dove**: a stable mixed equilibrium with a hawk share of V/C
  (strategy 0 is Hawk, so x* = V/C is the hawk share) — aggression
  self-limits because hawk-hawk fights are costly.
- **Stag Hunt**: bistable — the interior point x* is a *separatrix*;
  which convention wins depends entirely on the starting share.
"""

from __future__ import annotations

import numpy as np

from complexity_lab.utils import rk4_trajectory

# Row-player payoffs, strategy 0 first. PD uses the classic R=3,S=0,T=5,P=1;
# Hawk-Dove V=2, C=4; Stag Hunt R=4, S=1, T=3, P=2.
GAMES: dict[str, np.ndarray] = {
    "prisoners_dilemma": np.array([[3.0, 0.0], [5.0, 1.0]]),
    "hawk_dove": np.array([[-1.0, 2.0], [0.0, 1.0]]),   # (V−C)/2, V ; 0, V/2
    "stag_hunt": np.array([[4.0, 1.0], [3.0, 2.0]]),
}


class ReplicatorDynamics:
    """Replicator flow for one 2×2 symmetric game (x = share of strategy 0)."""

    def __init__(self, payoff: np.ndarray | str) -> None:
        self.A = GAMES[payoff] if isinstance(payoff, str) else np.asarray(payoff, float)

    def fitnesses(self, x: float) -> tuple[float, float]:
        A = self.A
        return (A[0, 0] * x + A[0, 1] * (1 - x), A[1, 0] * x + A[1, 1] * (1 - x))

    def dx(self, x: float) -> float:
        f0, f1 = self.fitnesses(x)
        return x * (1 - x) * (f0 - f1)

    def trajectory(self, x0: float, t_max: float = 25.0, dt: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
        """Integrate from x0; returns (t, x) with x clipped to [0, 1]."""
        traj = rk4_trajectory(lambda s: self.dx(float(s[0])), np.array([x0]),
                              dt=dt, n_steps=int(round(t_max / dt)))
        return dt * np.arange(traj.shape[0]), np.clip(traj[:, 0], 0.0, 1.0)


def fixed_points(payoff: np.ndarray | str) -> dict[float, str]:
    """Equilibria of a 2×2 replicator flow with stability labels.

    Returns {x*: 'stable' | 'unstable'} for the boundaries and any interior
    fixed point (where the two payoff lines cross). When the two strategies
    always earn the same, nothing ever moves and both boundaries are 'neutral'.
    """
    A = GAMES[payoff] if isinstance(payoff, str) else np.asarray(payoff, float)
    out: dict[float, str] = {}
    denom = A[0, 0] - A[0, 1] - A[1, 0] + A[1, 1]        # the slope of f0 - f1 in x

    def label(pull: float) -> str:
        return "stable" if pull > 0 else "unstable" if pull < 0 else "neutral"

    # A boundary holds when the strategy that fills it earns more than the other one there. On a
    # tie the slope decides: f0 - f1 just inside is +denom·x at x = 0 and −denom·(1 − x) at x = 1.
    out[0.0] = label(A[1, 1] - A[0, 1] or -denom)
    out[1.0] = label(A[0, 0] - A[1, 0] or -denom)
    if abs(denom) > 1e-12:
        x_star = (A[1, 1] - A[0, 1]) / denom
        if 1e-9 < x_star < 1 - 1e-9:
            # f0 - f1 falling through zero: the flow runs into x*
            out[round(float(x_star), 10)] = "stable" if denom < 0 else "unstable"
    return out
