"""Coupled market-wealth dynamics — the bar game paying real wages.

Each round, agents play one Minority Game round (inductive strategies, no
communication). The *winning minority* is paid from a pool collected from
the losing majority — and each loser's contribution is proportional to
their own money. Market luck therefore compounds wealth (winning streaks
get richer stakes), while strategy scores churn. This couples the two
econophysics staples: the minority game's volatility and the asset
exchange's inequality, in one conserving system.
"""

from __future__ import annotations

import numpy as np

from complexity_lab.economics.minority_game import MinorityGame
from complexity_lab.economics.wealth_dynamics import gini


class MarketWealth:
    """A Minority Game labour market wired to an asset economy.

    Parameters
    ----------
    n_agents, n_strategies, memory:
        Minority-game machinery.
    stake_fraction:
        Each round every loser pays this fraction of their own money
        into the prize pool, which the winners share in proportion to their
        own money. A round that everybody loses collects nothing.
    redivision_rate:
        Extra pool re-division meetings per agent per round (the plain
        asset-exchange channel; 0 = market pay is the only income).
    """

    def __init__(
        self,
        n_agents: int = 301,
        n_strategies: int = 2,
        memory: int = 4,
        *,
        stake_fraction: float = 0.02,
        redivision_rate: float = 2.0,
        money0: float = 100.0,
        seed: int | None = None,
    ) -> None:
        game_seed, money_seed = np.random.SeedSequence(seed).spawn(2)     # one seed, two independent streams
        self.game = MinorityGame(n_agents, n_strategies, memory, seed=game_seed)
        self.n_agents = int(n_agents)
        self.stake_fraction = float(stake_fraction)
        self.redivision_rate = float(redivision_rate)
        self.rng = np.random.default_rng(money_seed)
        self.money = np.full(self.n_agents, float(money0))
        self.total = float(self.money.sum())
        self.round = 0
        self.gini_history: list[float] = []

    def _redivisions(self) -> None:
        """A few Dragulescu-Yakovenko re-division meetings."""
        n = int(self.redivision_rate * self.n_agents)
        i = self.rng.integers(0, self.n_agents, n)
        j = self.rng.integers(0, self.n_agents, n)
        for a, b in zip(i, j):
            if a == b:
                continue
            pool = self.money[a] + self.money[b]
            self.money[a] = self.rng.random() * pool
            self.money[b] = pool - self.money[a]

    def step(self) -> tuple[int, float]:
        """One market round; returns (attendance, pool paid to winners)."""
        # What each agent plays this round, computed BEFORE the game state
        # rolls (the game advances its history during step()).
        best = self.game.scores.argmax(axis=1)
        played = self.game.strategies[np.arange(self.n_agents), best, self.game.history]
        attendance = int(played.sum())

        # advance the minority-game machinery (scores, history); the market
        # pays the side the game scored, which a tie leaves to its coin toss.
        self.game.step()
        winners = played == self.game.winner
        losers = ~winners

        pool = 0.0
        winner_wealth = self.money[winners]
        if winner_wealth.sum() > 0:         # nobody to pay: collect nothing, so money is conserved
            pool = float((self.money[losers] * self.stake_fraction).sum())
            self.money[losers] -= self.money[losers] * self.stake_fraction
            # winners are paid in proportion to their own wealth — the
            # compounding channel: market luck rides existing fortune
            self.money[winners] += pool * winner_wealth / winner_wealth.sum()

        if self.redivision_rate > 0:
            self._redivisions()

        self.round += 1
        self.gini_history.append(gini(self.money))
        return attendance, pool

    def run(self, rounds: int) -> dict[str, np.ndarray]:
        out_att = np.empty(rounds, dtype=int)
        out_gini = np.empty(rounds)
        out_pool = np.empty(rounds)
        for t in range(rounds):
            a, p = self.step()
            out_att[t] = a
            out_pool[t] = p
            out_gini[t] = self.gini_history[-1]
        return {"attendance": out_att, "gini": out_gini, "pool": out_pool}
