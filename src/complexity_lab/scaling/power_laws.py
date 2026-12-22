"""Power-law fitting and Zipf analysis.

Complexity science's empirical signature is the straight line on log-log
axes: y ∝ x^β with no characteristic scale. These are deliberately simple
teaching utilities (log-log OLS with an R²), not rigorous estimators —
good enough to *see* the laws, with the caveats stated in the notebook.
"""

from __future__ import annotations

import numpy as np

from complexity_lab.utils import log_spaced


def power_law_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Fit y = A·x^β on log axes; returns (A, β, r_squared).

    r_squared is NaN when every y is the same: there is no variation to explain.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if (x <= 0).any() or (y <= 0).any():
        raise ValueError("power_law_fit needs strictly positive data")
    lx, ly = np.log10(x), np.log10(y)
    β, logA = np.polyfit(lx, ly, 1)
    pred = β * lx + logA
    ss_res = float(((ly - pred) ** 2).sum())
    ss_tot = float(((ly - ly.mean()) ** 2).sum())
    # Compare the values themselves: the mean of equal logarithms can be off by a rounding error,
    # which leaves a tiny ss_tot and a meaningless ratio.
    r2 = 1.0 - ss_res / ss_tot if np.ptp(y) > 0 and ss_tot > 0 else float("nan")
    return float(10**logA), float(β), float(r2)


def zipf_exponent(values: np.ndarray) -> tuple[float, float]:
    """Rank-frequency Zipf fit: frequency ~ rank^(-s).

    Sorts descending, regresses log(frequency) on log(rank), and returns
    the positive exponent (s, r_squared). Zipf's law is s ≈ 1.
    """
    v = np.sort(np.asarray(values, float))[::-1]
    ranks = np.arange(1, v.size + 1, dtype=float)
    _, slope, r2 = power_law_fit(ranks, v)
    return -slope, r2


def ccdf_exponent(values: np.ndarray, lo: float, hi: float) -> tuple[float, float]:
    """Exponent a of the survival function, P(X ≥ x) ∝ x^(−a), over [lo, hi].

    More trustworthy than a rank–size regression: ties and the handful of
    largest observations bias the latter. ``lo`` … ``hi`` is the fitting
    window; it must sit above the small-x corrections and below the
    finite-sample cutoff.
    """
    values = np.asarray(values, dtype=float)
    if not 0 < lo < hi:
        raise ValueError("need 0 < lo < hi")
    xs = log_spaced(lo, hi, 15)
    surv = np.array([(values >= x).mean() for x in xs])
    ok = surv > 0
    if ok.sum() < 3 or np.unique(surv[ok]).size < 2:
        raise ValueError("fitting window contains too few observations")
    lx, ly = np.log10(xs[ok]), np.log10(surv[ok])
    slope, intercept = np.polyfit(lx, ly, 1)
    residual = float(((ly - (slope * lx + intercept)) ** 2).sum())
    total = float(((ly - ly.mean()) ** 2).sum())
    r2 = 1.0 - residual / total
    return float(-slope), r2
