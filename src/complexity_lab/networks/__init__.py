"""Networks and epidemics: small-world, scale-free, SIR spreading."""

from complexity_lab.networks.epidemics import (
    SIRNetwork,
    final_size_curve,
    vaccination_experiment,
    vaccinate,
)
from complexity_lab.networks.graphs import (
    barabasi_albert,
    erdos_renyi,
    preferential_attachment,
    small_world_profile,
    watts_strogatz,
)
from complexity_lab.networks.grid_cascade import GridCascade

__all__ = [
    "SIRNetwork",
    "GridCascade",
    "final_size_curve",
    "vaccinate",
    "vaccination_experiment",
    "barabasi_albert",
    "erdos_renyi",
    "preferential_attachment",
    "watts_strogatz",
    "small_world_profile",
]
