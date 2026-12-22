"""A minimal genetic algorithm, and Axelrod's tournament as its showcase.

The GA is deliberately small: bit-string genomes, a fitness callable,
tournament selection, single-point crossover, per-bit mutation, optional
elitism. The headline demo is Axelrod's (1984) question — can evolution,
with no notion of morality, rediscover cooperation in the Iterated
Prisoner's Dilemma? Strategies are memory-1 lookup tables (5 bits: the
opening move plus the response to each of the 4 last-round outcome pairs),
fitness is scored against a fixed benchmark ecology (see
``BENCHMARK_POOL``): Tit-for-Tat and friends pay reciprocators 3/round
while starving exploiters, so cooperation *can* evolve reliably. In a
pure round-robin the same algorithm ends near mutual cooperation from
some random starting populations and collapses into mutual defection
(everyone safe, everyone poor) from most.
"""

from __future__ import annotations

import numpy as np

# Classic PD payoffs: mutual cooperation, sucker, temptation, punishment.
R_, S_, T_, P_ = 3.0, 0.0, 5.0, 1.0

# memory-1 history encoding: (my last move, opponent's last move)
_HIST = {(1, 1): 0, (1, 0): 1, (0, 1): 2, (0, 0): 3}

# A fixed benchmark ecology (Axelrod-style): standing opponents a strategy
# is scored against. Tit-for-Tat = [C, C→C, C→D:retaliate, D→C:forgive→C, DD→D]
BENCHMARK_POOL: dict[str, np.ndarray] = {
    "all_c": np.array([1, 1, 1, 1, 1], np.int8),
    "all_d": np.array([0, 0, 0, 0, 0], np.int8),
    "tit_for_tat": np.array([1, 1, 0, 1, 0], np.int8),
    "suspicious_tft": np.array([0, 1, 0, 1, 0], np.int8),
    "grudger": np.array([1, 1, 0, 0, 0], np.int8),
}


def score_against_pool(strategy: np.ndarray, rounds: int = 100,
                       noise: float = 0.0, rng: np.random.Generator | None = None) -> float:
    """Mean per-round score of a strategy vs the fixed benchmark ecology.

    This is the arena in which cooperation *can* evolve: TFT pays 3/round
    to reciprocators but starves exploiters, so pure defection is no
    longer the safe attractor it can be in a pure round-robin.
    """
    rng = rng or np.random.default_rng()
    total = 0.0
    for opponent in BENCHMARK_POOL.values():
        s, _ = ipd_match(strategy, opponent, rounds=rounds, noise=noise, rng=rng)
        total += s / rounds
    return total / len(BENCHMARK_POOL)


def ipd_match(strat_a: np.ndarray, strat_b: np.ndarray, rounds: int = 100,
              noise: float = 0.0, rng: np.random.Generator | None = None) -> tuple[float, float]:
    """Play one IPD match between two 5-bit memory-1 strategies.

    Bits: [initial move, response to CC, CD, DC, DD] with 1 = cooperate.
    ``noise`` is the chance each move is flipped (implementation error).
    Noise is Tit-for-Tat's weak spot: one mistaken defection between two
    TFT players starts an echo of alternating retaliation (two TFTs earn
    3.0 a round without noise, about 2.3 with 5 % noise), which is why
    forgiving variants such as Generous TFT do better (Molander 1985).
    Returns total scores (a, b).
    """
    rng = rng or np.random.default_rng()
    sa, sb = np.asarray(strat_a, np.int8), np.asarray(strat_b, np.int8)
    move_a, move_b = int(sa[0]), int(sb[0])
    score_a = score_b = 0.0
    for _ in range(rounds):
        a, b = move_a, move_b
        if noise and rng.random() < noise:
            a ^= 1
        if noise and rng.random() < noise:
            b ^= 1
        if a and b:
            score_a += R_; score_b += R_
        elif a and not b:
            score_a += S_; score_b += T_
        elif b and not a:
            score_a += T_; score_b += S_
        else:
            score_a += P_; score_b += P_
        # Each player reacts to the moves actually made, errors included, and
        # both are computed from the same round. (Updating move_a first and
        # then indexing with it gave player b a history that never happened.)
        move_a = int(sa[1 + _HIST[(a, b)]])
        move_b = int(sb[1 + _HIST[(b, a)]])
    return score_a, score_b


class GeneticAlgorithm:
    """Tournament-selection GA over bit-strings.

    Parameters
    ----------
    genome_length, pop_size:
        Search space and population.
    fitness_fn:
        Maps a (pop, L) uint8 bit-matrix to a (pop,) float fitness array.
    tournament_k, crossover, mutation, elitism:
        Standard knobs. With ``elitism`` > 0 the best genomes are copied
        verbatim each generation, so best-ever fitness is monotone.
    """

    def __init__(
        self,
        genome_length: int,
        fitness_fn,
        *,
        pop_size: int = 100,
        tournament_k: int = 3,
        crossover: float = 0.7,
        mutation: float = 0.01,
        elitism: int = 2,
        seed: int | None = None,
    ) -> None:
        self.L = int(genome_length)
        self.pop_size = int(pop_size)
        self.fitness_fn = fitness_fn
        self.k = int(tournament_k)
        self.crossover = float(crossover)
        self.mutation = float(mutation)
        self.elitism = int(elitism)
        self.rng = np.random.default_rng(seed)
        self.pop = (self.rng.random((self.pop_size, self.L)) < 0.5).astype(np.uint8)
        self.generation = 0
        self.history: list[tuple[float, float]] = []  # (best, mean)

    # ------------------------------------------------------------------ loop

    def _scores(self) -> np.ndarray:
        return np.asarray(self.fitness_fn(self.pop), dtype=float)

    def _tournament_pick(self, scores: np.ndarray) -> int:
        contestants = self.rng.integers(0, self.pop_size, self.k)
        return int(contestants[np.argmax(scores[contestants])])

    def step(self) -> tuple[float, float]:
        """One generation; returns (best fitness, mean fitness)."""
        scores = self._scores()
        # Stable, so that ties go to the later genome on every machine: numpy's default sort
        # orders equal scores differently on different processors, and one seed then bred
        # different populations.
        order = np.argsort(scores, kind="stable")[::-1]
        best = float(scores[order[0]])
        self.history.append((best, float(scores.mean())))

        children: list[np.ndarray] = []
        if self.elitism:
            children.extend(self.pop[order[: self.elitism]].copy())
        while len(children) < self.pop_size:
            a = self.pop[self._tournament_pick(scores)].copy()
            b = self.pop[self._tournament_pick(scores)].copy()
            if self.rng.random() < self.crossover and self.L > 1:        # one bit cannot be cut
                cut = int(self.rng.integers(1, self.L))
                a, b = np.concatenate([a[:cut], b[cut:]]), np.concatenate([b[:cut], a[cut:]])
            a[self.rng.random(self.L) < self.mutation] ^= 1
            b[self.rng.random(self.L) < self.mutation] ^= 1
            children.append(a)
            if len(children) < self.pop_size:
                children.append(b)
        self.pop = np.array(children[: self.pop_size], dtype=np.uint8)
        self.generation += 1
        return self.history[-1]

    def run(self, generations: int) -> np.ndarray:
        for _ in range(generations):
            self.step()
        return np.array(self.history)

    def best(self) -> tuple[np.ndarray, float]:
        scores = self._scores()
        i = int(np.argmax(scores))
        return self.pop[i].copy(), float(scores[i])
