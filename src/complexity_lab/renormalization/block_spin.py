"""Block-spin renormalization — watching scale transformations work.

Real-space RG (Kadanoff 1966) asks: if I look at the system from farther away (average
each k×k block into one effective degree of freedom), do I see the same
physics? The answer partitions all of science:

- **Hot** systems flow toward disorder (m → 0 in an infinite lattice),
- **Cold** systems flow to trivial order (m → ±1),
- **Critical** systems sit on the boundary and look *the same at every
  scale* — a fixed point of the renormalization flow.

On a finite lattice majority-rule blocking is only a cartoon of this: the
measured hot |m| *rises* as blocks grow (few blocks leave a floor of about
1/√N, and a majority vote favours agreement), as notebook 16 shows.

That fixed point is why wildly different micro-physics (Ising magnets,
liquids, percolation, avalanche models) share identical critical
exponents: near the fixed point, microscopic details simply flow away.
Universality is not philosophy; it is a dynamical statement about where
coarse-graining sends you.
"""

from __future__ import annotations

import numpy as np


def coarsen(grid: np.ndarray, block: int = 2) -> np.ndarray:
    """Majority-rule block spin: each block votes, ties break at 0.

    Returns the coarse grid; shape rounds down to a multiple of ``block``.
    """
    g = np.asarray(grid)
    if g.ndim != 2:
        raise ValueError("grid must be 2-D")
    h, w = g.shape[0] // block * block, g.shape[1] // block * block
    g = g[:h, :w].reshape(h // block, block, w // block, block)
    return np.sign(g.sum(axis=(1, 3)))


def magnetization(grid: np.ndarray) -> float:
    return float(np.asarray(grid).mean())


def rg_flow(grid: np.ndarray, steps: int = 5, block: int = 2) -> np.ndarray:
    """Repeatedly coarse-grain; returns the magnetization at the start and after each step.

    Stops early once the lattice is smaller than one block.

    The textbook picture: hot flows to 0, cold to ±1, critical lingers.
    On a finite lattice the hot |m| rises instead (see the module notes).
    """
    g = np.asarray(grid).copy()
    ms = [magnetization(g)]
    for _ in range(steps):
        if g.shape[0] < block or g.shape[1] < block:
            break
        g = coarsen(g, block)
        ms.append(magnetization(g))
    return np.array(ms)
