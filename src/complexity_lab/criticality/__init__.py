"""Self-organised criticality and percolation: systems at the edge.

sandpile
    Bak-Tang-Wiesenfeld abelian sandpile — the original self-organised
    critical system: avalanches of every size from one grain at a time.
forest_fire
    Forest-fire model — fire sizes follow power laws at the critical
    balance between tree growth and ignition.
percolation
    Site percolation on a square lattice — the cleanest phase transition:
    connectivity switches on at p_c ≈ 0.5927.
"""

from complexity_lab.criticality.forest_fire import EMPTY, FIRE, TREE, ForestFire
from complexity_lab.criticality.percolation import (
    P_C,
    TAU_2D,
    SitePercolation,
    cluster_size_histogram,
    critical_cluster_exponent,
    percolation_sweep,
)
from complexity_lab.criticality.sandpile import AbelianSandpile
from complexity_lab.criticality.tipping_points import (
    early_warning_signals,
    fold_rhs,
    simulate_drift,
    stable_equilibrium,
    tip_time,
)

__all__ = [
    "EMPTY", "FIRE", "TREE", "ForestFire",
    "SitePercolation", "P_C", "TAU_2D", "cluster_size_histogram", "critical_cluster_exponent",
    "percolation_sweep",
    "AbelianSandpile",
    "early_warning_signals", "fold_rhs", "simulate_drift",
    "stable_equilibrium", "tip_time",
]
