"""Bounded-confidence opinion dynamics with propaganda (Deffuant et al. 2000).

Agents carry opinions on [0, 1]. Two randomly chosen agents *influence
each other only if they already agree within* ``epsilon`` — the
bounded-confidence assumption: persuasion fails across too-wide a gap.

- Large ε → the population converges to central consensus.
- Small ε → opinions fragment into persistent clusters: polarization
  without any malice, just selective influence.
- Add propaganda (a steady pull toward a pole, or a two-bloc tug of war)
  and watch consensus drift, split, or harden.

This is the workhorse family of models for studying media influence,
echo chambers and radicalization dynamics in political science.
"""

from __future__ import annotations

import numpy as np


class DeffuantOpinions:
    """Deffuant-Weisbuch opinions on [0, 1] with optional propaganda.

    Parameters
    ----------
    n_agents, mu:
        Population and the convergence parameter (each interacting pair
        moves μ·(difference)/2 toward each other, 0 < μ <= 1). Deffuant et al.
        move each agent by their μ times the difference, so this μ is twice
        theirs: the default 0.3 is their 0.15.
    epsilon:
        Confidence bound: agents interact only when |o_i − o_j| < ε.
    propaganda:
        Strength of a steady pull toward ``target`` applied to every
        agent each step (0 = off, at most 1). Set ``two_sided`` for a two-bloc
        media war *with echo chambers*: half the population consumes
        bloc-0 media, half bloc-1, and encounters happen only within
        each bloc — segregated media diets, the polarization machine. The
        blocs' poles are 0 and 1, and ``target`` is not used.
    """

    def __init__(
        self,
        n_agents: int = 400,
        mu: float = 0.3,
        epsilon: float = 0.4,
        *,
        propaganda: float = 0.0,
        target: float = 1.0,
        two_sided: bool = False,
        seed: int | None = None,
    ) -> None:
        if not 0.0 < mu <= 1.0:
            raise ValueError("mu must be in (0, 1]: more would overshoot")
        if not 0.0 <= propaganda <= 1.0 or not 0.0 <= target <= 1.0:
            raise ValueError("propaganda and target must be in [0, 1]")
        self.n_agents = int(n_agents)
        self.mu = float(mu)
        self.epsilon = float(epsilon)
        self.propaganda = float(propaganda)
        self.target = float(target)
        self.two_sided = bool(two_sided)
        self.rng = np.random.default_rng(seed)
        self.opinions = self.rng.random(self.n_agents)

    def step(self, n_pairs: int = 2000) -> np.ndarray:
        """One round of random encounters (+ propaganda); returns opinions.

        Encounters are processed sequentially so each move is computed
        from *current* opinions: the update is a strict contraction and
        can never overshoot or pin agents at the interval edges.
        """
        ops = self.opinions
        if self.two_sided:
            # echo chambers: encounters happen only within each media bloc
            half = self.n_agents // 2
            a1 = self.rng.integers(0, half, size=(n_pairs // 2, 2))
            a2 = self.rng.integers(half, self.n_agents, size=(n_pairs - n_pairs // 2, 2))
            pairs = np.concatenate([a1, a2])
        else:
            pairs = self.rng.integers(0, self.n_agents, size=(n_pairs, 2))
        for i, j in pairs:
            if i == j:
                continue
            gap = ops[j] - ops[i]
            if -self.epsilon < gap < self.epsilon:
                shift = self.mu * gap / 2
                ops[i] += shift
                ops[j] -= shift

        if self.propaganda > 0.0:
            if self.two_sided:
                # each bloc's media pulls its own audience toward its pole
                half = self.n_agents // 2
                ops[:half] += self.propaganda * (0.0 - ops[:half])
                ops[half:] += self.propaganda * (1.0 - ops[half:])
            else:
                ops += self.propaganda * (self.target - ops)
        return ops

    def run(self, rounds: int = 40, n_pairs: int = 2000, record_every: int = 1) -> list[np.ndarray]:
        """Run; returns the opinions after every ``record_every``-th round."""
        snapshots = []
        for r in range(rounds):
            self.step(n_pairs)
            if (r + 1) % record_every == 0:
                snapshots.append(self.opinions.copy())
        return snapshots

    # ------------------------------------------------------------- metrics

    def n_clusters(self, gap: float | None = None) -> int:
        """Count opinion clusters separated by empty gaps > ε/2."""
        gap = self.epsilon / 2 if gap is None else gap
        o = np.sort(self.opinions)
        if o.size == 0:
            return 0
        return int((np.diff(o) > gap).sum() + 1)

    @property
    def spread(self) -> float:
        """Standard deviation of opinions (0 = full consensus)."""
        return float(self.opinions.std())
