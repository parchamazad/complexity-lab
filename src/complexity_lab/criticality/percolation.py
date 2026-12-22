"""Site percolation on a square lattice — the canonical phase transition.

Each cell of an L×L grid is declared "open" independently with
probability p. As p crosses the critical value p_c ≈ 0.592746 (square
lattice, site percolation) a spanning cluster — touching both the top and
bottom edges — appears out of nowhere, and the cluster-size distribution
becomes a power law n(s) ∝ s^−τ with the exact exponent τ = 187/91 (from the
exponents of den Nijs 1979 and Nienhuis 1982). One
parameter, an infinite sharp transition only in the L → ∞ limit.

Cluster identification uses union-find (disjoint-set) with path halving.
The labelling loop is plain Python, so lattices up to L ≈ 400–500 take
well under a second each; much larger grids need a compiled labeller.
"""

from __future__ import annotations

import numpy as np

from complexity_lab.utils import log_spaced

P_C = 0.5927462          # site percolation threshold, square lattice
TAU_2D = 187.0 / 91.0    # exact cluster-size exponent n(s) ~ s^-tau at p_c


class _UnionFind:
    """Disjoint-set over integer nodes with path halving and union by size."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]  # path halving
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]


class SitePercolation:
    """A site-percolated L×L grid.

    Rows r=0 (top) and r=L-1 (bottom) are the spanning edges. A cluster
    spans if it has a cell in both; "finite" clusters are all the others,
    including those that touch only one edge or a side.
    """

    def __init__(self, L: int, p: float, seed: int | None = None) -> None:
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1], got {p}")
        self.L = int(L)
        self.p = float(p)
        rng = np.random.default_rng(seed)
        self.open = rng.random((self.L, self.L)) < p
        self._label()

    def _label(self) -> None:
        L = self.L
        n_open = int(self.open.sum())
        uf = _UnionFind(n_open)
        # running index over open cells; the union-find is keyed by it
        ids = np.full((L, L), -1, dtype=np.int64)
        ids[self.open] = np.arange(n_open)
        for r in range(L):
            for c in range(L):
                if not self.open[r, c]:
                    continue
                if r + 1 < L and self.open[r + 1, c]:
                    uf.union(int(ids[r, c]), int(ids[r + 1, c]))
                if c + 1 < L and self.open[r, c + 1]:
                    uf.union(int(ids[r, c]), int(ids[r, c + 1]))
        roots = np.array([uf.find(i) for i in range(n_open)], dtype=np.int64)
        labels = np.full((L, L), -1, dtype=np.int64)
        labels[self.open] = roots            # boolean indexing walks cells in the same order as ids
        top = set(labels[0][labels[0] >= 0].tolist())
        bottom = set(labels[L - 1][labels[L - 1] >= 0].tolist())
        self._labels = labels
        self._roots = roots
        self._spanning = top & bottom

    # ---------------------------------------------------------------- metrics

    def percolates(self) -> bool:
        """True if some cluster touches both the top and the bottom edge."""
        return bool(self._spanning)

    def cluster_sizes(self) -> np.ndarray:
        """Sizes of all finite (non-spanning) clusters, largest first."""
        if self._roots.size == 0:
            return np.array([], dtype=np.int64)
        root_ids, counts = np.unique(self._roots, return_counts=True)
        keep = np.array([r not in self._spanning for r in root_ids.tolist()], dtype=bool)
        return np.sort(counts[keep])[::-1]

    def spanning_cluster_fraction(self) -> float:
        """Fraction of open sites in spanning clusters (0 if none; almost always one)."""
        if not self._spanning:
            return 0.0
        in_span = np.isin(self._roots, np.fromiter(self._spanning, dtype=np.int64))
        return float(in_span.sum() / self._roots.size)

    def largest_cluster_fraction(self) -> float:
        """Fraction of open sites in the largest cluster (spanning or not)."""
        if self._roots.size == 0:
            return 0.0
        return float(np.unique(self._roots, return_counts=True)[1].max() / self._roots.size)

    def label_image(self) -> np.ndarray:
        """Integer image: -1 closed, else the cluster root id (visualises clusters)."""
        return self._labels.copy()


def percolation_sweep(L: int, p_values: np.ndarray, trials: int = 20, seed: int | None = None) -> np.ndarray:
    """Mean spanning-cluster fraction vs p (the order-parameter curve)."""
    rng = np.random.default_rng(seed)
    out = np.empty(len(p_values))
    for i, p in enumerate(p_values):
        vals = [
            SitePercolation(L, float(p), seed=int(rng.integers(2**31))).spanning_cluster_fraction()
            for _ in range(trials)
        ]
        out[i] = float(np.mean(vals))
    return out


def periodic_cluster_sizes(open_sites: np.ndarray) -> np.ndarray:
    """Cluster sizes on the same grid wrapped into a torus, largest cluster left out.

    Cluster statistics are measured with periodic boundaries: on an open
    lattice every cluster that meets an edge is cut short, and there are
    so many of them that the fitted τ comes out near 1.8 instead of 2.05.
    Wrapping removes the edges; leaving out the largest cluster removes the
    one that would span. Returns sizes, largest first.
    """
    o = np.asarray(open_sites, dtype=bool)
    L0, L1 = o.shape
    n_open = int(o.sum())
    if n_open == 0:
        return np.array([], dtype=np.int64)
    ids = np.full(o.shape, -1, dtype=np.int64)
    ids[o] = np.arange(n_open)
    uf = _UnionFind(n_open)
    for r in range(L0):
        for c in range(L1):
            if not o[r, c]:
                continue
            down, right = (r + 1) % L0, (c + 1) % L1
            if o[down, c]:
                uf.union(int(ids[r, c]), int(ids[down, c]))
            if o[r, right]:
                uf.union(int(ids[r, c]), int(ids[r, right]))
    counts = np.unique([uf.find(i) for i in range(n_open)], return_counts=True)[1]
    return np.sort(counts)[::-1][1:]


def cluster_size_histogram(
    L: int,
    s_lo: int,
    s_hi: int,
    trials: int = 200,
    *,
    p: float = P_C,
    seed: int | None = None,
    n_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Log-binned histogram of cluster sizes at p_c on an L×L torus.

    Pools ``trials`` independent lattices (the same random grids as
    ``SitePercolation(L, p, seed + k)``), counts clusters whose size lies in
    [s_lo, s_hi] in ``n_bins`` bins of equal width in log size, using
    periodic boundaries and leaving out each lattice's largest cluster
    (see ``periodic_cluster_sizes``). Returns (bin centres, counts); empty
    bins have count 0.
    """
    if not 1 <= s_lo < s_hi:
        raise ValueError("need 1 <= s_lo < s_hi")
    sizes: list[int] = []
    for k in range(trials):
        rng = np.random.default_rng(None if seed is None else seed + k)
        grid = rng.random((L, L)) < p
        sizes.extend(int(s) for s in periodic_cluster_sizes(grid) if s_lo <= s <= s_hi)
    edges = log_spaced(s_lo, s_hi, n_bins + 1)
    counts, _ = np.histogram(np.asarray(sizes, dtype=float), bins=edges)
    return np.sqrt(edges[:-1] * edges[1:]), counts


def critical_cluster_exponent(
    L: int,
    s_lo: int,
    s_hi: int,
    trials: int = 200,
    *,
    p: float = P_C,
    seed: int | None = None,
) -> float:
    """Estimate the cluster-size exponent τ at p_c on an L×L lattice.

    Counts clusters in log-spaced size bins. The count in a bin grows
    like s^(1−τ) (density s^−τ times a bin width proportional to s), so
    the log-log slope is 1 − τ.

    Clusters are counted on a torus (``periodic_cluster_sizes``). With
    open edges the many clusters cut short by an edge flatten the fit to
    about 1.8.

    ``s_lo`` … ``s_hi`` is the fitting window, and it matters: tiny
    clusters obey non-universal corrections, and the largest critical
    cluster grows only like L^(91/48) ≈ L^1.9. With notebook 06's windows
    the estimate lands within 3 % of the exact 187/91 at L = 50 to 400
    (1.8 %, 1.6 % and 2.9 % low, 0.8 % high), with no steady trend in L:
    few clusters fill the tail, so it scatters by a few percent from one
    set of trials to the next. It is a demonstration, not a precision
    measurement.
    """
    centres, counts = cluster_size_histogram(
        L, s_lo, s_hi, trials, p=p, seed=seed, n_bins=10
    )
    ok = counts > 0
    if ok.sum() < 3:
        raise ValueError("fitting window contains too few clusters")
    slope = np.polyfit(np.log10(centres[ok]), np.log10(counts[ok].astype(float)), 1)[0]
    return float(1.0 - slope)
