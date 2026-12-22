"""Renormalization — coarse-graining as a microscope for universality.

ising
    2-D Ising model via vectorized checkerboard Metropolis: the canonical
    system with a continuous phase transition at T_c = 2/ln(1+√2) ≈ 2.269,
    plus Onsager's exact spontaneous magnetization for comparison.
block_spin
    Majority-rule real-space coarse-graining: block the spins and look
    again. A cartoon of renormalization that makes the three regimes
    visible (order, disorder, and the critical point between them).
"""

from complexity_lab.renormalization.block_spin import coarsen, magnetization, rg_flow
from complexity_lab.renormalization.ising import (
    IsingModel,
    T_c,
    exact_finite_lattice,
    finite_size_magnetization,
    onsager_magnetization,
    magnetization_correlation_time,
)

__all__ = [
    "IsingModel", "T_c", "coarsen", "magnetization", "onsager_magnetization",
    "exact_finite_lattice", "finite_size_magnetization", "magnetization_correlation_time", "rg_flow",
]
