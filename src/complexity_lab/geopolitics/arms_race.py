"""Richardson's arms-race model — international relations as ODEs.

Lewis Fry Richardson (meteorologist, pacifist, father of numerical
weather prediction) modelled two rivals' armaments x and y:

    dx/dt =  a·y − b·x + g        (defense − fatigue + grievance)
    dy/dt =  c·x − d·y + h

- **defense** (a, c > 0): "they arm, so we must arm" — the escalation
  engine;
- **fatigue** (b, d > 0): the economic drag of maintaining arms;
- **grievance** (g, h): historic ambition or fear, positive or negative
  (negative = goodwill, driving disarmament).

Whether the race settles sits in the eigenvalues of [[-b, a], [c, -d]]:
both negative → it relaxes to an equilibrium level; one positive → it runs
away, and which way depends on where it starts. Started above the
equilibrium it escalates without bound (Richardson's reading of 1909–1914
Europe); started below, armaments fall without bound. With a·c = b·d one
eigenvalue is zero and grievance alone drives a steady drift.
``richardson_outlook`` says which. This module integrates trajectories
(RK4), solves the fixed point, and classifies stability.
"""

from __future__ import annotations

import numpy as np

from complexity_lab.utils import rk4_step


def richardson_rhs(
    state: np.ndarray,
    a: float = 1.0, b: float = 2.0, c: float = 1.0, d: float = 2.0,
    g: float = 0.0, h: float = 0.0,
) -> np.ndarray:
    """Right-hand side of the two-nation Richardson system."""
    x, y = state
    return np.array([a * y - b * x + g, c * x - d * y + h])


def richardson_eigenvalues(a: float, b: float, c: float, d: float) -> tuple[complex, complex]:
    """Eigenvalues of [[-b, a], [c, -d]] — they decide stability."""
    tr, det = -(b + d), b * d - a * c
    disc = tr * tr - 4 * det
    if disc >= 0:
        root = np.sqrt(disc)
        return (complex((tr + root) / 2), complex((tr - root) / 2))
    root = np.sqrt(-disc)
    return (complex(tr / 2, root / 2), complex(tr / 2, -root / 2))


def richardson_outlook(
    a: float, b: float, c: float, d: float, g: float = 0.0, h: float = 0.0,
    x0: float = 20.0, y0: float = 12.0, tol: float = 1e-9,
) -> str:
    """Where the race from (x0, y0) goes: "settles", "escalates" or "disarms".

    With defense a, c ≥ 0 the largest eigenvalue λ of [[-b, a], [c, -d]] is real and has
    a left eigenvector w ≥ 0, and u = w·(x, y) obeys du/dt = λ·u + w·(g, h). If λ < 0 the
    race settles. If λ = 0 (a·c = b·d) grievance alone moves u, up, down or not at all.
    If λ > 0, u runs away from its equilibrium -w·(g, h)/λ, up if it starts above it and
    down if below. "disarms" means armaments fall without bound, below zero, which
    Richardson read as goodwill.
    """
    M = np.array([[-b, a], [c, -d]], dtype=float)
    vals, vecs = np.linalg.eig(M.T)
    k = int(np.argmax(vals.real))
    lam, w = float(vals[k].real), vecs[:, k].real
    if w.sum() < 0:
        w = -w
    push = float(w @ np.array([g, h]))
    if lam < -tol:
        return "settles"
    if lam <= tol:
        drift = push
    else:
        drift = float(w @ np.array([x0, y0])) + push / lam
    if drift > tol:
        return "escalates"
    if drift < -tol:
        return "disarms"
    return "settles"


def richardson_fixed_point(
    a: float, b: float, c: float, d: float, g: float = 0.0, h: float = 0.0
) -> tuple[float, float] | None:
    """Equilibrium armament levels (None if the determinant vanishes).

    Solves [[b, -a], [-c, d]]·(x, y) = (g, h) by Cramer's rule.
    """
    det = b * d - a * c
    if abs(det) < 1e-12:
        return None
    x = (d * g + a * h) / det
    y = (b * h + c * g) / det
    return (x, y)


class MultiBlocArmsRace:
    """n-bloc Richardson generalisation: alliances shape the escalation web.

    Each bloc i arms according to

        dx_i/dt = Σ_j W_ij x_j − b x_i + g_i

    with W the *interaction matrix* (positive entry = j's arms provoke i —
    rivalry; negative = j's arms reassure i — alliance, where your friend's
    strength partially replaces your own). Fatigue b and per-bloc
    grievance g complete the model. Stability is the spectral condition
    max Re λ(W − bI) < 0.
    """

    def __init__(
        self,
        interaction: np.ndarray,
        *,
        fatigue: float = 2.0,
        grievance: np.ndarray | float = 0.0,
        x0: np.ndarray | None = None,
    ) -> None:
        self.W = np.array(interaction, dtype=float)
        if self.W.ndim != 2 or self.W.shape[0] != self.W.shape[1]:
            raise ValueError("interaction must be a square matrix")
        self.n = self.W.shape[0]
        self.b = float(fatigue)
        self.g = np.full(self.n, float(grievance)) if np.isscalar(grievance) else np.asarray(grievance, float)
        self.state = np.full(self.n, 10.0) if x0 is None else np.asarray(x0, float).copy()
        self.time = 0.0

    def _rhs(self, x: np.ndarray) -> np.ndarray:
        return self.W @ x - self.b * x + self.g

    def is_stable(self) -> bool:
        eig = np.linalg.eigvals(self.W - self.b * np.eye(self.n))
        return bool(np.all(eig.real < 0))

    def step(self, dt: float = 0.1) -> np.ndarray:
        self.state = rk4_step(self._rhs, self.state, dt)
        self.time += dt
        return self.state

    def run(self, t_max: float = 30.0, dt: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
        n_steps = int(round(t_max / dt))
        traj = np.empty((n_steps + 1, self.n))
        traj[0] = self.state
        for i in range(1, n_steps + 1):
            traj[i] = self.step(dt)
        return np.linspace(0.0, self.time, n_steps + 1), traj


class ArmsRace:
    """A Richardson arms race with named parameters and RK4 integration."""

    def __init__(
        self,
        x0: float = 10.0,
        y0: float = 10.0,
        *,
        a: float = 1.0, b: float = 2.0, c: float = 1.0, d: float = 2.0,
        g: float = 0.0, h: float = 0.0,
    ) -> None:
        self.params = dict(a=float(a), b=float(b), c=float(c), d=float(d),
                           g=float(g), h=float(h))
        self.state = np.array([float(x0), float(y0)])
        self.time = 0.0

    def is_stable(self) -> bool:
        lam = richardson_eigenvalues(**{k: self.params[k] for k in ("a", "b", "c", "d")})
        return all(l.real < 0 for l in lam)

    def step(self, dt: float = 0.1) -> np.ndarray:
        """Advance with RK4; returns (x, y)."""
        self.state = rk4_step(lambda s: richardson_rhs(s, **self.params), self.state, dt)
        self.time += dt
        return self.state

    def run(self, t_max: float = 40.0, dt: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
        """Integrate for time ``t_max``; returns (times, trajectory (n+1, 2))."""
        n = int(round(t_max / dt))
        traj = np.empty((n + 1, 2))
        traj[0] = self.state
        for i in range(1, n + 1):
            traj[i] = self.step(dt)
        return np.linspace(0.0, self.time, n + 1), traj
