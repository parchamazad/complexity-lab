"""Tipping points and early-warning signals — critical slowing down.

The fold (saddle-node) bifurcation is the canonical tipping model:

    dx/dt = r + x²

For r < 0 a stable equilibrium sits at x* = −√(−r); as r → 0⁻ the
equilibrium and the saddle collide and annihilate, and past r = 0 the
state runs away. Slowly drift r across zero and the transition looks
abrupt and unforeseeable — the "lake suddenly turns murky" pattern of
climate, ecology and finance.

But the approach advertises itself. Near the fold the return rate of
perturbations goes to zero (**critical slowing down**), so a noisy system
near tipping shows *rising variance* and *rising lag-1 autocorrelation*
in its time series — early-warning signals (Scheffer et al. 2009). This
module simulates drift-to-tipping with noise and computes both signals.
"""

from __future__ import annotations

import numpy as np


def fold_rhs(x: float, r: float) -> float:
    """Right-hand side of the fold model dx/dt = r + x²."""
    return r + x * x


def stable_equilibrium(r: float) -> float | None:
    """The attracting branch x* = −√(−r); None for r ≥ 0 (it's gone)."""
    return -np.sqrt(-r) if r < 0 else None


def simulate_drift(
    r_start: float = -1.5,
    r_end: float = 0.6,
    x0: float | None = None,
    *,
    T: float = 400.0,
    dt: float = 0.1,
    noise: float = 0.08,
    seed: int | None = None,
) -> dict[str, np.ndarray]:
    """Euler-Maruyama run with a linearly drifting parameter r(t).

    Returns ``{"t", "x", "r"}``. With ``x0=None`` the run starts on the
    stable branch at r_start. When r crosses 0 the state departs for the
    runaway branch — the tip. A run that starts at r >= 0, where there is no
    branch to start on, needs its own ``x0``. The time axis steps by ``dt``;
    when ``T`` is not a multiple of it, the run ends at the nearest one.
    """
    rng = np.random.default_rng(seed)
    n = int(round(T / dt))
    t = dt * np.arange(n + 1)
    r = np.linspace(r_start, r_end, n + 1)
    if x0 is None:
        x0 = stable_equilibrium(r_start)
        if x0 is None:
            raise ValueError("there is no stable branch at r_start >= 0: give x0")
    x = np.empty(n + 1)
    x[0] = x0
    for i in range(n):
        drift = fold_rhs(x[i], r[i])
        x[i + 1] = x[i] + dt * drift + noise * np.sqrt(dt) * rng.standard_normal()
        # the runaway branch diverges fast; cap so post-tip plots stay finite
        if abs(x[i + 1]) > 50.0:
            x[i + 1] = np.sign(x[i + 1]) * 50.0
    return {"t": t, "x": x, "r": r}


def tip_time(sim: dict[str, np.ndarray], margin: float = 0.5) -> float | None:
    """First time the state is past the saddle, by ``margin``: the tip. None if it never tips.

    The saddle sits at x = +√(−r) while r < 0 and at 0 once the fold has passed. Above it
    dx/dt = r + x² > 0, so the state runs away. The margin keeps a noisy state that only
    brushes the saddle near r = 0, where saddle and branch meet, from counting as a tip.

    (Until 2026-12-21 a tip was |x − x[0]| > threshold, which fired while the state was
    still riding the stable branch toward the fold.)
    """
    x, r = sim["x"], sim["r"]
    gone = x > np.sqrt(np.maximum(-r, 0.0)) + margin
    return float(sim["t"][np.argmax(gone)]) if gone.any() else None


def early_warning_signals(
    x: np.ndarray, window: int = 100
) -> dict[str, np.ndarray]:
    """Rolling variance and lag-1 autocorrelation of a time series.

    Both are computed on windows with their mean removed, and placed at the
    window centres. Half a window at each end of the series has no value: it
    is NaN there and False in ``valid``. The autocorrelation is the slope of
    each point on the one before it, so it can pass ±1 in a short window; a
    window that never changes gets 0.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    if window >= n:
        raise ValueError("window must be shorter than the series")
    if window < 2:
        raise ValueError("window must hold at least 2 points")
    half = window // 2
    rest = window - half                       # one more than half when the window is odd
    var = np.full(n, np.nan)
    ar1 = np.full(n, np.nan)
    for i in range(half, n - half):
        w = x[i - half : i + rest]
        w = w - w.mean()
        var[i] = w @ w / window
        denom = w[:-1] @ w[:-1]
        ar1[i] = 0.0 if denom <= 1e-15 else float(w[:-1] @ w[1:] / denom)
    valid = ~np.isnan(var)
    return {"variance": var, "ar1": ar1, "valid": valid, "t_centre": np.where(valid)[0]}
