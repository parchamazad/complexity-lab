"""The logistic map — period doubling, chaos, and the route to disorder.

``x -> r·x·(1 - x)`` is arguably the simplest system that exhibits chaos.
Below r≈3 the population settles; then comes a cascade of period-doubling
bifurcations (Feigenbaum 1978), and past r≈3.5699 the orbit is aperiodic with
a positive Lyapunov exponent — save for periodic windows like the big one
at r≈3.8284.
"""

from __future__ import annotations

import numpy as np


def iterate(x0: float, r: float, n: int, *, transient: int = 0) -> np.ndarray:
    """The orbit of ``x0``: ``n`` values, the first being ``x0`` itself.

    With ``transient=k`` the first ``k`` values are discarded so the orbit
    settles onto its attractor.
    """
    if not 0.0 <= x0 <= 1.0:
        raise ValueError(f"x0 must lie in [0, 1], got {x0}")
    orbit = np.empty(n, dtype=float)
    x = float(x0)
    for _ in range(transient):
        x = r * x * (1.0 - x)
    for i in range(n):
        orbit[i] = x
        x = r * x * (1.0 - x)
    return orbit


def bifurcation_samples(
    r_values: np.ndarray,
    *,
    n_transient: int = 400,
    n_sample: int = 60,
    x0: float = 0.4127,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample attractor points for each r; returns parallel (r, x) arrays.

    ``x0`` avoids 0.5, which at r = 4 falls onto the unstable fixed point 0 (0.5 -> 1 -> 0).
    """
    r_values = np.asarray(r_values, dtype=float)
    rs = np.repeat(r_values, n_sample)
    xs = np.empty(rs.size)
    for i, r in enumerate(r_values):
        orbit = iterate(x0, r, n_sample, transient=n_transient)
        xs[i * n_sample : (i + 1) * n_sample] = orbit
    return rs, xs


def lyapunov_exponent(r: float, *, x0: float = 0.4127, n: int = 10_000, transient: int = 500) -> float:
    """Estimate the Lyapunov exponent λ of the orbit at parameter ``r``.

    λ > 0 means nearby orbits diverge exponentially — the definition of
    chaos. For r = 4 the exact value is ln 2 ≈ 0.693.

    The default seed avoids x0 = 0.5, which at r = 4 lands exactly on the
    unstable fixed point 0 (0.5 -> 1 -> 0) and gives a misleading λ = ln 4.
    """
    x = float(x0)
    for _ in range(transient):
        x = r * x * (1.0 - x)
    total = 0.0
    for _ in range(n):
        total += np.log(abs(r * (1.0 - 2.0 * x)))
        x = r * x * (1.0 - x)
    return total / n


def orbit_periods(orbit: np.ndarray, *, tol: float = 1e-6, max_period: int = 64) -> int | None:
    """Detect the cycle length of a settled orbit, or None if aperiodic.

    A period needs two full cycles in ``orbit`` to count.
    """
    tail = orbit[-max_period * 2 :]
    for p in range(1, min(max_period, len(tail) // 2) + 1):
        if np.all(np.abs(tail[p:] - tail[:-p]) < tol):
            return p
    return None


FEIGENBAUM_DELTA = 4.669201609102990671853203820466201617258185577


def _next_superstable(prev: float, gap: float, period: int, level: int) -> tuple[float, float]:
    """First superstable point of the given period above ``prev``; returns (r, r − prev)."""

    def g(r: float) -> float:
        x = 0.5
        for _ in range(period):
            x = r * x * (1.0 - x)
        return x - 0.5

    # The next point sits about 0.21·gap above prev and the accumulation
    # point about 0.27·gap above it. Stepping at gap/100 brackets the root
    # without wandering past the accumulation point, where g changes sign
    # spuriously (chaos).
    lo, step = prev + 1e-3 * gap, gap / 100.0
    f_lo = g(lo)
    while g(lo + step) * f_lo > 0:
        lo += step
        if lo > 4.0:
            raise RuntimeError(f"no superstable point found at level {level}")
    hi = lo + step
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if g(mid) * f_lo <= 0:
            hi = mid
        else:
            lo, f_lo = mid, g(mid)
    r = 0.5 * (lo + hi)
    # 0.5 must have exactly this period, not a divisor of it. Its half-period
    # partner draws closer to 0.5 at every level (ratio ≈ 0.4), so only a
    # numerically exact return counts as a shorter period.
    x_half, x_full = 0.5, 0.5
    for i in range(period):
        x_full = r * x_full * (1.0 - x_full)
        if i == period // 2 - 1:
            x_half = x_full
    if abs(x_half - 0.5) < 1e-6 or abs(x_full - 0.5) > 1e-8:
        raise RuntimeError(f"located a spurious root at level {level}")
    return r, r - prev


def superstable_r(n: int) -> float:
    """Parameter r_n at which x = 0.5 lies on a superstable cycle of period 2ⁿ⁻¹.

    n = 1: period 1 (r = 2); n = 2: period 2 (r = 1 + √5 ≈ 3.2360680);
    n = 3: period 4 (r ≈ 3.4985617); and so on. The r_n converge
    geometrically to the accumulation point r∞ ≈ 3.5699457, successive
    gaps shrinking by a factor ≈ 4.669.

    At a superstable point the cycle's multiplier is exactly zero, so r_n
    is located by solving f^(2ⁿ⁻¹)(0.5) = 0.5 — far more precisely than
    the *birth* of a period can be located, because orbits converge
    quadratically instead of crawling (critical slowing down).
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    r, gap = 2.0, 2.0          # r_1, and r_1 − r_0 with r_0 := 0 (scan scale only)
    for level in range(2, n + 1):
        r, gap = _next_superstable(r, gap, 2 ** (level - 1), level)
    return r


def feigenbaum_delta(n_max: int = 8) -> np.ndarray:
    """Successive estimates δₙ = (rₙ₋₁ − rₙ₋₂) / (rₙ₊₁ − rₙ) for n = 3 … n_max.

    Converges rapidly to Feigenbaum's constant 4.6692…: 4.709, 4.681, 4.663, 4.668 …;
    double precision limits the useful range to n_max ≈ 12.
    """
    rs = [superstable_r(n) for n in range(1, n_max + 2)]
    return np.array([(rs[n - 2] - rs[n - 3]) / (rs[n - 1] - rs[n - 2]) for n in range(3, n_max + 1)])
