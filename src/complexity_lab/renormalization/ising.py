"""The 2-D Ising model — criticality's reference organism.

Spins s = ±1 on a square lattice with Hamiltonian H = −Σ⟨ij⟩ s_i s_j:
neighbours prefer to agree, temperature jiggles them apart. Below the
exact critical temperature T_c = 2/ln(1+√2) ≈ 2.269 (Onsager 1944, in
units J/k_B) the system magnetizes; above it, order melts; at it,
correlated domains of *every* size appear — a continuous phase
transition, like the one percolation shows (but in a different
universality class: the two do not share critical exponents).

Updates are vectorized single-spin Metropolis sweeps on alternating
checkerboards. Two equilibration traps to know about:

- **Stripes.** A random start below T_c can get stuck in a two-domain
  stripe wrapped around the periodic lattice, and its magnetization is
  far too small. At T = 0 this happens about 3 times in 10 and is for
  ever (Spirin, Krapivsky & Redner 2001). At T = 1.5 the stripe does
  go, but slowly: of 48 random starts at L = 64, 48 % were still split
  after 300 sweeps, 8 % after 3,000 and none after 10,000; at L = 128,
  12 % still were after 10,000. Start ordered (``init="up"``) below T_c.
- **Critical slowing down.** At T_c the autocorrelation time of the
  magnetization grows as a power of L (measured: about 1, 3, 10 and 40
  sweeps at L = 4, 8, 16 and 32, roughly quadrupling per doubling).
  Averaging to a few percent therefore needs tens of thousands of sweeps
  by L = 64, and the cost keeps climbing; cluster algorithms exist for
  exactly this reason.
"""

from __future__ import annotations

import numpy as np

T_c = 2.0 / np.log(1.0 + np.sqrt(2.0))  # ≈ 2.269


def onsager_magnetization(T: float) -> float:
    """Exact spontaneous magnetization per spin for J = k_B = 1.

    m = [1 − sinh⁻⁴(2/T)]^{1/8} below T_c and 0 above (Onsager 1944,
    Yang 1952); the exponent of the vanishing, β = 1/8, is exact.
    """
    if T < 0:
        raise ValueError("T cannot be negative")
    if T == 0:
        return 1.0
    s = np.sinh(2.0 / T)
    return float((1.0 - s ** -4.0) ** 0.125) if T < T_c else 0.0


class IsingModel:
    """Metropolis Ising on an L×L periodic lattice.

    ``init`` is "random" (hot start, m ≈ 0) or "up" (ordered start, m = 1).
    ``L`` must be even: on an odd periodic lattice the checkerboard does not
    close, and neighbours across the seam would flip together.
    """

    def __init__(self, L: int = 128, T: float = 2.27, seed: int | None = None,
                 *, init: str = "random") -> None:
        if init not in ("random", "up"):
            raise ValueError("init must be 'random' or 'up'")
        if L < 2 or L % 2:
            raise ValueError("L must be even: the checkerboard update needs it")
        if not T > 0:
            raise ValueError("T must be positive")
        self.L = int(L)
        self.T = float(T)
        self.rng = np.random.default_rng(seed)
        # checkerboard masks for vectorized updates
        idx = np.indices((self.L, self.L)).sum(axis=0) % 2
        self.boards = (idx == 0, idx == 1)
        if init == "up":
            self.spins = np.ones((self.L, self.L), dtype=np.int64)
        else:
            self.spins = self.rng.choice((-1, 1), size=(self.L, self.L))

    def step(self) -> np.ndarray:
        """One full Metropolis sweep (both checkerboards).

        dE <= 0 moves are always accepted — including dE == 0, a spin with two
        neighbours each way. Those sit at the corners and kinks of domain walls
        (on a straight wall three neighbours agree and dE = 4); skipping them
        pins the corners and stalls domain coarsening. The price is a few
        starts that never settle: columns alternating +, − have dE = 0
        everywhere and flip back and forth for ever at any T. A random start on
        the sizes used here practically never meets one.
        """
        for board in self.boards:
            s = self.spins
            neighbours = (np.roll(s, 1, 0) + np.roll(s, -1, 0)
                          + np.roll(s, 1, 1) + np.roll(s, -1, 1))
            dE = 2.0 * s * neighbours
            flip = board & (dE <= 0) | board & (dE > 0) & (
                self.rng.random((self.L, self.L)) < np.exp(-dE / self.T)
            )
            self.spins = np.where(flip, -s, s)
        return self.spins

    def run(self, sweeps: int) -> np.ndarray:
        for _ in range(sweeps):
            self.step()
        return self.spins

    def magnetization(self) -> float:
        return float(self.spins.mean())

    def equilibrate(self, sweeps: int = 200) -> np.ndarray:
        """Discard ``sweeps`` sweeps as transient; returns the spins."""
        self.run(sweeps)
        return self.spins

    def time_averaged_magnetization(self, n_samples: int = 100, every: int = 20) -> float:
        """Mean of |m| over ``n_samples`` snapshots taken ``every`` sweeps apart.

        A single snapshot fluctuates; the time average is the quantity to
        compare with theory.
        """
        acc = 0.0
        for _ in range(n_samples):
            self.run(every)
            acc += abs(self.magnetization())
        return acc / n_samples


def finite_size_magnetization(
    L: int, T: float = T_c, *, sweeps: int, seeds: int = 3,
    n_samples: int = 100, every: int = 30, init: str = "up",
) -> float:
    """⟨|m|⟩ on an L×L lattice: averaged over time and over ``seeds`` runs.

    At T_c one realisation fluctuates slowly and widely, so a single
    snapshot is worthless; averaging over seeds is what makes the
    finite-size law m ∝ L^(−1/8) visible. ``sweeps`` is the discarded
    transient per run; it has to grow roughly like L^2 at T_c.
    """
    if seeds < 1:
        raise ValueError("seeds must be >= 1")
    total = 0.0
    for seed in range(seeds):
        model = IsingModel(L, T=T, seed=seed, init=init)
        model.run(sweeps)
        total += model.time_averaged_magnetization(n_samples, every)
    return total / seeds


def exact_finite_lattice(L: int, T: float = T_c) -> dict[str, float]:
    """Exact thermal averages on a tiny periodic lattice, by brute force.

    Sums over all 2^(L²) spin configurations, so only L = 2, 3, 4 are
    practical. Returns ``{"m"`` (mean of |m|), ``"e"`` (energy per spin)
    and ``"c"`` (specific heat per spin)}. Useful as a rigorous check of
    the sampler at the critical temperature, where nothing else is easy
    (on L = 2 and 4: ``IsingModel`` takes even sizes only).
    """
    n = L * L
    if L < 2 or n > 20:
        raise ValueError("brute force needs 2 <= L <= 4")
    if T <= 0:
        raise ValueError("T must be positive")
    # right and down neighbour of every site on the periodic lattice
    right = np.array([(r * L + (c + 1) % L) for r in range(L) for c in range(L)])
    down = np.array([(((r + 1) % L) * L + c) for r in range(L) for c in range(L)])

    total_z = total_m = total_e = total_e2 = 0.0
    chunk = 1 << 16
    for start in range(0, 1 << n, chunk):
        bits = ((np.arange(start, min(start + chunk, 1 << n))[:, None] >> np.arange(n)) & 1).astype(np.int8)
        spins = 2 * bits - 1                                   # 0 -> -1, 1 -> +1
        energy = -(np.sum(spins * spins[:, right], axis=1) + np.sum(spins * spins[:, down], axis=1))
        weight = np.exp(-(energy - energy.min()) / T)
        total_z += weight.sum()
        total_m += weight @ np.abs(spins.mean(axis=1))
        total_e += weight @ energy
        total_e2 += weight @ energy**2
    return {
        "m": float(total_m / total_z),
        "e": float(total_e / total_z / n),
        "c": float((total_e2 / total_z - (total_e / total_z) ** 2) / T**2 / n),
    }


def _integrated_time(series: np.ndarray) -> float:
    """½ + Σ ρ(k) over the lags k before the autocorrelation ρ first drops below 0.05.

    NaN for a series that never changes. Raises ValueError for a series
    shorter than 50 of the times it finds, where the estimate is mostly noise.
    """
    series = series - series.mean()
    norm = float(series @ series)
    if norm == 0:
        return float("nan")
    total = 0.5
    for k in range(1, series.size):
        rho = float(series[:-k] @ series[k:]) / norm
        if rho < 0.05:                       # always reached: the ρ of a series less its mean sum to −½
            break
        total += rho
    if series.size < 50 * total:
        raise ValueError(f"{series.size} sweeps is too few for a correlation time near {total:.0f}: run longer")
    return total


def magnetization_correlation_time(L: int, T: float = T_c, *, sweeps: int = 50_000,
                                   seed: int = 0) -> float:
    """Integrated autocorrelation time of |m|, in sweeps.

    Roughly, how many sweeps pass before the magnetization forgets its
    value. This is the quantity that explodes at the critical point
    (critical slowing down): at T_c it grows as a power of L, while away
    from T_c it stays small whatever the size. It sets the length of run
    a measurement needs, and it is why the lab stops at L = 64 at T_c.

    Statistics need sweeps well above the answer (a few thousand times
    it for a clean number), so this is practical only for small lattices
    at T_c. A lattice too cold to flip at all gives NaN, and a run shorter
    than 50 times the answer raises ValueError.
    """
    if sweeps < 1000:
        raise ValueError("sweeps must be at least 1000")
    model = IsingModel(L, T=T, seed=seed, init="up" if T < T_c else "random")
    model.run(2000)                                   # discard the transient
    series = np.empty(sweeps)
    for k in range(sweeps):
        model.step()
        series[k] = abs(model.magnetization())
    return _integrated_time(series)
