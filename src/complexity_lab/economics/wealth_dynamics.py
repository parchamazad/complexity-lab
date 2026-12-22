"""Asset-exchange models of wealth distribution (econophysics).

The setup is deliberately innocent: N agents, a fixed total amount of
money, and random pairwise exchanges — nobody saves, invests or cheats.
Yet:

- **fair coin** exchanges drive the money distribution to the
  Boltzmann-Gibbs exponential — the statistical mechanics of a gas,
  appearing in an economy (Dragulescu & Yakovenko 2000);
- give the *richer* side of each trade an edge (``advantage``: the
  richer keeps between advantage/2 and all of the pool, and takes all
  of it in a fraction advantage/2 of trades — in the spirit of the
  yard-sale models of Boghosian and co-workers) and inequality rises: a
  share of the agents ends with exactly zero money and the largest
  fortunes grow. It is not a Pareto law, though: the richest percent's
  share of everything barely moves and the tail fits an exponential as
  well as any power law;
- skim a flat redistribution tax on trades and give it back equally, and
  inequality falls back toward the exponential.

Gini coefficients and Lorenz curves measure all of it.
"""

from __future__ import annotations

import numpy as np


class AssetExchange:
    """Money-conserving economy of N agents trading in random pairs.

    Parameters
    ----------
    n_agents, money0:
        Population and each agent's starting money.
    """

    def __init__(
        self,
        n_agents: int = 500,
        money0: float = 100.0,
        *,
        seed: int | None = None,
    ) -> None:
        self.n_agents = int(n_agents)
        self.rng = np.random.default_rng(seed)
        self.money = np.full(self.n_agents, float(money0))
        self.total = float(self.money.sum())
        self.tax_pool = 0.0

    # ------------------------------------------------------------------ core

    def step(
        self,
        n_transactions: int = 2000,
        *,
        advantage: float = 0.0,
        tax_rate: float = 0.0,
    ) -> None:
        """Run one round of random-pair trades (Dragulescu-Yakovenko style).

        Each meeting pools the pair's money and re-divides it at a random
        fraction u ~ U(0, 1). ``advantage`` skews the re-division toward
        the richer side; ``tax_rate`` skims a fraction of the *transfer*
        into a pool redistributed equally to everyone at round's end (paid
        out in full — money is exactly conserved).
        """
        m = self.money
        pairs = self.rng.integers(0, self.n_agents, size=(n_transactions, 2))
        u = self.rng.random(n_transactions)

        for k in range(n_transactions):
            i, j = pairs[k]
            if i == j:
                continue
            pool = m[i] + m[j]
            s = 2.0 * u[k] - 1.0  # skew toward agent i
            if advantage:
                s = float(np.clip(s + advantage * (1.0 if m[i] >= m[j] else -1.0), -1.0, 1.0))
            new_i = 0.5 * (1.0 + s) * pool
            transfer = abs(new_i - m[i])
            taxed = tax_rate * transfer
            m[i] = new_i - 0.5 * taxed
            m[j] = pool - new_i - 0.5 * taxed
            self.tax_pool += taxed

        if self.tax_pool > 0.0:
            self.money += self.tax_pool / self.n_agents
            self.tax_pool = 0.0

    def run(
        self,
        rounds: int = 50,
        n_transactions: int = 2000,
        *,
        advantage: float = 0.0,
        tax_rate: float = 0.0,
        record_every: int = 1,
    ) -> np.ndarray:
        """Run many rounds; returns the Gini after every ``record_every``-th one."""
        history = []
        for r in range(rounds):
            self.step(n_transactions, advantage=advantage, tax_rate=tax_rate)
            if (r + 1) % record_every == 0:
                history.append(gini(self.money))
        return np.array(history)

    # -------------------------------------------------------------- metrics

    def top_share(self, fraction: float = 0.01) -> float:
        """Share of total money held by the richest ``fraction`` of agents."""
        k = max(int(self.n_agents * fraction), 1)
        return float(np.sort(self.money)[-k:].sum() / self.money.sum())

    def lorenz_curve(self, n_points: int = 101) -> tuple[np.ndarray, np.ndarray]:
        """Cumulative population share vs cumulative wealth share."""
        sorted_m = np.sort(self.money)
        cum = np.concatenate([[0.0], np.cumsum(sorted_m)]) / self.money.sum()
        pop = np.linspace(0.0, 1.0, self.n_agents + 1)
        idx = np.linspace(0, self.n_agents, n_points).astype(int)
        return pop[idx], cum[idx]


def gini(money: np.ndarray) -> float:
    """Gini coefficient (0 = perfect equality, 1 = total inequality)."""
    m = np.sort(np.asarray(money, dtype=float))
    n = m.size
    total = m.sum()
    if total <= 0:
        return 0.0
    cum = np.cumsum(m)
    return float(1.0 - 2.0 * np.trapezoid(cum / total, dx=1.0 / n))
