"""Evolution and adaptation: selection as the third engine of complexity.

replicator
    Replicator dynamics for symmetric 2-strategy games — the well-mixed
    limit of evolution by selection: PD (defection absorbs), Hawk-Dove
    (mixed equilibrium: a hawk share of V/C), Stag Hunt (bistability).
nk_landscape
    Kauffman NK rugged fitness landscapes — how epistasis (K) turns a
    single peak into a maze of local optima.
genetic_algorithm
    A minimal GA, plus the Axelrod-style headline: evolving memory-1
    strategies for the Iterated Prisoner's Dilemma in a tournament.
"""

from complexity_lab.evolution.genetic_algorithm import (
    BENCHMARK_POOL,
    GeneticAlgorithm,
    ipd_match,
    score_against_pool,
)
from complexity_lab.evolution.nk_landscape import NKLandscape
from complexity_lab.evolution.replicator import (
    GAMES,
    ReplicatorDynamics,
    fixed_points,
)

__all__ = [
    "BENCHMARK_POOL",
    "GAMES",
    "GeneticAlgorithm",
    "NKLandscape",
    "ReplicatorDynamics",
    "fixed_points",
    "ipd_match",
    "score_against_pool",
]
