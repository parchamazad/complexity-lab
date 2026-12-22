"""Econophysics: markets and money as statistical mechanics.

wealth_dynamics
    Asset-exchange models — Dragulescu & Yakovenko 2000:
    money-conserving random transfers between agents reproduce the
    Boltzmann-Gibbs exponential wealth distribution; an edge for the
    richer side in each trade raises inequality (many agents end with
    exactly nothing and the tail stretches, though no clean power law
    appears); a redistribution tax pulls it back toward the exponential.
minority_game
    Challet & Zhang's Minority Game (1997) — Arthur's El Farol bar
    problem as a market: with a memory neither short nor long, adaptive
    inductive agents cut attendance fluctuations well below the
    coin-flipping baseline; with a short memory they amplify them.
"""

from complexity_lab.economics.coupled import MarketWealth
from complexity_lab.economics.minority_game import MinorityGame
from complexity_lab.economics.wealth_dynamics import AssetExchange, gini

__all__ = ["AssetExchange", "MarketWealth", "MinorityGame", "gini"]
