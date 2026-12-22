"""Escape-time fractals: the Mandelbrot set and Julia sets.

Vectorized over every pixel: ``z -> z^2 + c`` is iterated until |z| escapes
past 2; the escape iteration gives the colour. The boundary of the set —
infinitely detailed at every zoom — is where chaotic dynamics lives: points
just outside escape at wildly different rates.
"""

from __future__ import annotations

import numpy as np


def _complex_grid(width: int, height: int, center: complex, scale: float) -> np.ndarray:
    """Pixel grid as complex numbers; ``scale`` is the half-height span."""
    re = np.linspace(center.real - scale * width / height, center.real + scale * width / height, width)
    im = np.linspace(center.imag + scale, center.imag - scale, height)  # +im at top
    return re[None, :] + 1j * im[:, None]


def escape_time(c: np.ndarray, z0: np.ndarray | None = None, max_iter: int = 200) -> np.ndarray:
    """Iterations before |z| > 2 (or ``max_iter`` for points that stay).

    Past 2 an orbit is sure to escape only when |c| <= 2, which covers the whole
    Mandelbrot set and every connected Julia set.
    """
    z = np.zeros_like(c) if z0 is None else np.asarray(z0, dtype=complex).copy()
    escape = np.zeros(c.shape, dtype=np.int32)
    alive = np.ones(c.shape, dtype=bool)
    for i in range(1, max_iter + 1):
        z[alive] = z[alive] ** 2 + c[alive]
        newly_dead = alive & (np.abs(z) > 2.0)
        escape[newly_dead] = i
        alive &= ~newly_dead
    escape[alive] = max_iter
    return escape


def mandelbrot(
    width: int = 801,
    height: int = 601,
    center: complex = -0.6 + 0.0j,
    scale: float = 1.5,
    max_iter: int = 300,
) -> np.ndarray:
    """Escape-time image of the Mandelbrot set (rows = top to bottom)."""
    return escape_time(_complex_grid(width, height, center, scale), max_iter=max_iter)


def julia(
    c: complex = -0.8 + 0.156j,
    width: int = 801,
    height: int = 601,
    center: complex = 0.0 + 0.0j,
    scale: float = 1.6,
    max_iter: int = 300,
) -> np.ndarray:
    """Escape-time image of the Julia set for parameter ``c``."""
    grid = _complex_grid(width, height, center, scale)
    return escape_time(np.full_like(grid, c), z0=grid, max_iter=max_iter)


def zoom_sequence(
    frames: int = 24,
    *,
    center: complex = -0.7455 + 0.1127j,  # seahorse valley
    initial_scale: float = 1.5,
    zoom_per_frame: float = 0.72,
    width: int = 641,
    height: int = 481,
    max_iter: int = 300,
) -> list[np.ndarray]:
    """Progressively deeper Mandelbrot crops, e.g. for a zoom animation."""
    out = []
    scale = initial_scale
    for _ in range(frames):
        out.append(
            mandelbrot(width=width, height=height, center=center, scale=scale, max_iter=max_iter)
        )
        scale *= zoom_per_frame
    return out
