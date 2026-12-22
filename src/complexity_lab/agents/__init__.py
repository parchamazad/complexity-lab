"""Agent-based models: boids, predator-prey, Schelling segregation."""

from complexity_lab.agents.boids import Boids
from complexity_lab.agents.predator_prey import Wator, lotka_volterra
from complexity_lab.agents.schelling import Schelling

__all__ = ["Boids", "Schelling", "Wator", "lotka_volterra"]
