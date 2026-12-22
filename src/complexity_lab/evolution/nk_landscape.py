"""Kauffman's NK model — rugged fitness landscapes and the cost of epistasis.

A genotype is a length-N bit string. Each locus i contributes a random
fitness value drawn from a table indexed by the bits at locus i and its K
interaction partners (epistasis). Total fitness = mean contribution.

- K = 0: one smooth peak — a greedy hill-climber always finds the global
  optimum.
- K = N−1: pure noise — the landscape is uncorrelated: a genotype is a
  local optimum with probability 1/(N+1), so about 2^N/(N+1) of them are
  (Kauffman & Levin 1987), and a hill-climber stops after a few steps on
  one of them.

Between them lies the real biology: **rugged landscapes with local optima
everywhere** — the formal reason complex organisms get stuck with
good-enough designs (Kauffman & Levin 1987).
"""

from __future__ import annotations

import numpy as np


class NKLandscape:
    """NK fitness landscape with circularly-adjacent interaction partners."""

    def __init__(self, N: int = 16, K: int = 4, seed: int | None = None) -> None:
        if not 0 <= K <= N - 1:
            raise ValueError("K must be in [0, N-1]")
        self.N = int(N)
        self.K = int(K)
        self.rng = np.random.default_rng(seed)
        self.tables = self.rng.random((self.N, 2 ** (self.K + 1)))

    def _index_bits(self, genotype: np.ndarray) -> np.ndarray:
        """Contribution-table index per locus for one genotype."""
        bits = np.asarray(genotype, dtype=np.int8)
        idx = np.zeros(self.N, dtype=np.int64)
        for j in range(self.K + 1):
            loci = (np.arange(self.N) + j) % self.N
            idx = (idx << 1) | bits[loci]
        return idx

    def fitness(self, genotype: np.ndarray) -> float:
        """Mean contribution across loci; in [0, 1) by construction."""
        g = np.asarray(genotype, dtype=np.int8)
        if g.shape != (self.N,):
            raise ValueError(f"genotype must be {self.N} bits")
        return float(self.tables[np.arange(self.N), self._index_bits(g)].mean())

    def fitness_population(self, genotypes: np.ndarray) -> np.ndarray:
        """Fitness for a (P, N) array of bit-strings.

        Vectorised over the population; bit-for-bit identical to calling
        ``fitness`` on each row, and fast enough to enumerate every
        genotype of a 16-bit landscape.
        """
        pop = np.asarray(genotypes, dtype=np.int8)
        if pop.ndim != 2 or pop.shape[1] != self.N:
            raise ValueError(f"genotypes must have shape (P, {self.N})")
        loci = np.arange(self.N)
        index = np.zeros((pop.shape[0], self.N), dtype=np.int64)
        for j in range(self.K + 1):                   # same index arithmetic as _index_bits
            index = (index << 1) | pop[:, (loci + j) % self.N]
        return self.tables[loci[None, :], index].mean(axis=1)      # (P, N) contributions, then the mean

    def random_genotype(self) -> np.ndarray:
        return (self.rng.random(self.N) < 0.5).astype(np.int8)

    def one_bit_neighbours(self, genotype: np.ndarray) -> np.ndarray:
        """All N single-bit mutants, shape (N, N)."""
        g = np.asarray(genotype, dtype=np.int8)
        out = np.tile(g, (self.N, 1))
        out[np.arange(self.N), np.arange(self.N)] ^= 1
        return out

    def greedy_walk(self, start: np.ndarray | None = None) -> tuple[np.ndarray, int]:
        """Adaptive walk: flip the best-improving bit until stuck.

        Returns (local-optimum genotype, steps taken).
        """
        g = self.random_genotype() if start is None else np.asarray(start, np.int8).copy()
        current = self.fitness(g)
        steps = 0
        while True:
            neighbours = self.one_bit_neighbours(g)
            fits = self.fitness_population(neighbours)
            best = int(fits.argmax())
            if fits[best] <= current + 1e-12:
                return g, steps
            g = neighbours[best]
            current = fits[best]
            steps += 1

    def autocorrelation(self, n_samples: int = 400) -> float:
        """Correlation between random genotypes and their 1-bit mutants.

        The classic landscape-ruggedness measure: ~1 for smooth (K small),
        ~0 for uncorrelated (K large).
        """
        x, y = [], []
        for _ in range(n_samples):
            g = self.random_genotype()
            mutant = g.copy()
            mutant[self.rng.integers(self.N)] ^= 1
            x.append(self.fitness(g))
            y.append(self.fitness(mutant))
        x, y = np.array(x), np.array(y)
        if x.std() == 0 or y.std() == 0:
            return 0.0
        return float(np.corrcoef(x, y)[0, 1])
