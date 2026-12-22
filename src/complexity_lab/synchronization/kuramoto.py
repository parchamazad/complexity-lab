"""Kuramoto (1975) synchronization on networks.

N phase oscillators, each with its own natural frequency, coupled through
a network: ``dθ_i/dt = ω_i + K Σ_j A_ij sin(θ_j − θ_i) / k_i``. Below a
critical coupling K the phases drift incoherently; above it, they lock
into a collective rhythm — fireflies, pacemaker cells, power grids.

The Kuramoto order parameter ``r = |⟨e^{iθ}⟩|`` runs from ~0 (incoherent)
to 1 (perfectly synchronized).
"""

from __future__ import annotations

import networkx as nx
import numpy as np

from complexity_lab.utils import rk4_step


class Kuramoto:
    """Kuramoto oscillators on an undirected graph, integrated with RK4."""

    def __init__(
        self,
        graph: nx.Graph,
        K: float = 1.0,
        *,
        omega_spread: float = 1.0,
        seed: int | None = None,
    ) -> None:
        self.graph = graph
        self.adj = nx.to_numpy_array(graph, nodelist=sorted(graph.nodes()), dtype=float)
        self.n = self.adj.shape[0]
        deg = self.adj.sum(axis=1)
        self.norm = np.where(deg > 0, deg, 1.0)  # guard isolated nodes
        self.K = float(K)
        self.rng = np.random.default_rng(seed)
        self.omega = self.rng.normal(0.0, omega_spread, self.n)
        self.theta = self.rng.uniform(0.0, 2.0 * np.pi, self.n)
        self.time = 0.0

    def _rhs(self, theta: np.ndarray) -> np.ndarray:
        # S_ij = sin(θ_j − θ_i); coupling_i = Σ_j A_ij S_ij
        S = np.sin(theta[None, :] - theta[:, None])
        coupling = (self.adj * S).sum(axis=1)
        return self.omega + self.K * coupling / self.norm

    def step(self, dt: float = 0.1) -> np.ndarray:
        """Advance one RK4 step of size ``dt``; returns the phases."""
        self.theta = rk4_step(self._rhs, self.theta, dt) % (2 * np.pi)
        self.time += dt
        return self.theta

    def run(self, T: float = 20.0, dt: float = 0.1) -> np.ndarray:
        """Run for time ``T``; returns the coherence history."""
        steps = int(round(T / dt))
        history = np.empty(steps + 1)
        history[0] = self.coherence()
        for i in range(steps):
            self.step(dt)
            history[i + 1] = self.coherence()
        return history

    def coherence(self) -> float:
        """Global Kuramoto order parameter r = |⟨e^{iθ}⟩|."""
        return float(np.abs(np.mean(np.exp(1j * self.theta))))

    def mean_frequency(self) -> np.ndarray:
        """Each oscillator's frequency at this instant, dθ/dt (not an average over time)."""
        return self._rhs(self.theta)
