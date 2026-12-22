"""Quantitative geopolitics: arms races and opinion battles.

arms_race
    Lewis Fry Richardson's two-nation arms-race equations — first set out
    in 1919 (*Mathematical Psychology of War*), developed in 1939
    (*Generalized Foreign Politics*) and published in full in *Arms and
    Insecurity* (1960) — the founding model of mathematical international
    relations: defense drives buildup, fatigue limits it, grievance fuels it.
    A stable node vs a runaway (a saddle) is a question of two eigenvalues;
    with a, c > 0 they are always real, so the race never spirals.
opinion_dynamics
    Deffuant-style bounded-confidence opinion dynamics with optional
    one- or two-sided propaganda: how consensus, polarization and
    persuasion interact on a population of individuals.
"""

from complexity_lab.geopolitics.arms_race import (
    ArmsRace,
    MultiBlocArmsRace,
    richardson_eigenvalues,
    richardson_fixed_point,
    richardson_outlook,
)
from complexity_lab.geopolitics.opinion_dynamics import DeffuantOpinions

__all__ = [
    "ArmsRace",
    "MultiBlocArmsRace",
    "richardson_eigenvalues",
    "richardson_fixed_point",
    "richardson_outlook",
    "DeffuantOpinions",
]
