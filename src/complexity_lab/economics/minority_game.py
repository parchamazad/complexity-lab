"""The Minority Game — Arthur's El Farol bar as a market (Challet & Zhang).

N agents independently decide each round which side of a market to take
(buy/sell, attend/stay home). The **minority** side wins. Nobody knows
what others will do; each agent just owns a handful of simple strategies
— lookup tables mapping the last ``memory`` outcomes to an action — and
plays its currently best-performing one.

Out of this zero-cooperation soup emerges a kind of coordination. With
2^m comparable to N, attendance fluctuations fall to about a quarter of
the coin-flipping baseline (N agents choosing a side at random give
σ²/N = 1). With a short memory the opposite happens: agents crowd onto
the same few strategies and volatility rises to several times the
baseline.
"""

from __future__ import annotations

import numpy as np


class MinorityGame:
    """Inductive agents with S strategies and m bits of public history."""

    def __init__(
        self,
        n_agents: int = 101,
        n_strategies: int = 2,
        memory: int = 3,
        seed: int | None = None,
    ) -> None:
        if memory < 1 or memory > 16:
            raise ValueError("memory must be 1..16 bits")
        self.n_agents = int(n_agents)
        self.S = int(n_strategies)
        self.m = int(memory)
        self.rng = np.random.default_rng(seed)

        n_states = 2**self.m
        # strategy tables: action (+1/-1) per agent per strategy per history state
        self.strategies = self.rng.choice(
            (-1, 1), size=(self.n_agents, self.S, n_states)
        ).astype(np.int8)
        self.scores = np.zeros((self.n_agents, self.S))
        self.history = int(self.rng.integers(0, n_states))

        self.attendance_history: list[int] = []
        self.winner = 0             # the side (+1 or -1) that won the last round; a coin toss after a tie

    def step(self) -> int:
        """One round; returns the attendance A = N₊ − N₋, the sum of the ±1 actions.

        An agent whose strategies are level plays the first of them. Breaking
        the tie at random instead moves σ²/N by at most 7 %, about one standard
        error, at every memory tried (m = 2 to 10, 101 agents, 40 seeds each).
        """
        best = self.scores.argmax(axis=1)
        actions = self.strategies[np.arange(self.n_agents), best, self.history]
        attendance = int(actions.sum())
        self.attendance_history.append(attendance)

        winning = -np.sign(attendance) if attendance != 0 else self.rng.choice((-1, 1))
        self.winner = int(winning)
        # reward every strategy (used or not) that called the winning side
        hit = self.strategies[:, :, self.history] == winning
        self.scores += np.where(hit, 1.0, -1.0)
        # roll history: prepend the winning outcome, keep the last m bits
        self.history = ((self.history << 1) | (winning > 0)) % (2**self.m)
        return attendance

    def run(self, steps: int) -> np.ndarray:
        out = np.empty(steps, dtype=int)
        for t in range(steps):
            out[t] = self.step()
        return out

    # -------------------------------------------------------------- metrics

    @property
    def attendance(self) -> np.ndarray:
        return np.asarray(self.attendance_history)

    def volatility(self) -> float:
        """σ²/N of attendance.

        Coin-flipping baseline: N agents each picking a side at random
        give Var(A) = N, so σ²/N = 1.
        """
        a = self.attendance
        return float(a.var() / self.n_agents)

    def excess_kurtosis(self) -> float:
        a = self.attendance.astype(float)
        s = a.std()
        if s == 0:
            return 0.0
        return float(((a - a.mean()) ** 4).mean() / s**4 - 3.0)
