"""Parameter sweeps and phase diagrams.

The signature figure of complexity science isn't one simulation — it's a
heatmap of an *order parameter* across a plane of control parameters,
with regimes and phase boundaries appearing as colour changes. This
module provides the generic sweep engine plus ready-made order
parameters for several lab models.
"""

from __future__ import annotations

import numpy as np

from complexity_lab.agents.boids import Boids
from complexity_lab.agents.schelling import Schelling
from complexity_lab.cellular_automata.game_of_life import GameOfLife
from complexity_lab.networks.epidemics import MAX_STEPS, SIRNetwork
from complexity_lab.networks.graphs import barabasi_albert, erdos_renyi, mean_degree


def parameter_sweep(compute, a_values: np.ndarray, b_values: np.ndarray) -> np.ndarray:
    """Fill a matrix ``M[i, j] = compute(a_values[i], b_values[j])``."""
    M = np.empty((len(a_values), len(b_values)))
    for i, a in enumerate(a_values):
        for j, b in enumerate(b_values):
            M[i, j] = compute(a, b)
    return M


def boids_order_sweep(
    separation_values: np.ndarray,
    cohesion_values: np.ndarray,
    *,
    alignment: float = 1.0,
    n_boids: int = 120,
    steps: int = 200,
    seed: int | None = None,
) -> np.ndarray:
    """Boids order parameter |⟨v̂⟩| over the (separation, cohesion) plane."""
    rng = np.random.default_rng(seed)

    def compute(w_sep, w_coh):
        flock = Boids(
            n_boids=n_boids,
            weights=(float(w_sep), alignment, float(w_coh)),
            seed=int(rng.integers(2**31)),
        )
        for _ in range(steps):
            flock.step()
        return flock.order_parameter()

    return parameter_sweep(compute, separation_values, cohesion_values)


def schelling_segregation_sweep(
    thresholds: np.ndarray,
    densities: np.ndarray,
    *,
    L: int = 40,
    rounds: int = 40,
    seed: int | None = None,
) -> np.ndarray:
    """Final Schelling segregation index over (threshold, density) plane.

    At least 2 % of the cells stay vacant, so a density above 0.98 is run at 0.98.
    """
    rng = np.random.default_rng(seed)

    def compute(threshold, density):
        model = Schelling(
            shape=(L, L),
            empty_fraction=float(max(1.0 - density, 0.02)),
            threshold=float(threshold),
            seed=int(rng.integers(2**31)),
        )
        model.run(rounds)
        return model.segregation_index()

    return parameter_sweep(compute, thresholds, densities)


def sir_final_size_sweep(
    betas: np.ndarray,
    mean_degrees: np.ndarray,
    *,
    n: int = 300,
    gamma: float = 0.1,
    n_trials: int = 6,
    topology: str = "er",
    seed: int | None = None,
) -> np.ndarray:
    """SIR epidemic final size over the (β, ⟨k⟩) plane.

    Each ⟨k⟩ has one graph, shared by every β and trial, so the mean is over
    outbreaks and not over graphs. ``topology`` is "er" or "ba"; a
    Barabási–Albert graph has ⟨k⟩ ≈ 2m with m a whole number, so there the
    nearest one is used and close values of ⟨k⟩ can give the same m.
    """
    if topology not in ("er", "ba"):
        raise ValueError("topology must be 'er' or 'ba'")
    rng = np.random.default_rng(seed)
    graphs = {}
    for k in mean_degrees:
        if topology == "er":
            graphs[k] = erdos_renyi(n, mean_degree=float(k), seed=int(rng.integers(2**31)))
        else:
            graphs[k] = barabasi_albert(n, m=max(int(round(float(k) / 2)), 1), seed=int(rng.integers(2**31)))

    def compute(beta, k):
        sizes = []
        for _ in range(n_trials):
            model = SIRNetwork(graphs[k], beta=float(beta), gamma=gamma, seed=int(rng.integers(2**31)))
            model.seed_infection(3)
            model.run(MAX_STEPS)
            sizes.append(model.final_size)
        return float(np.mean(sizes))

    return parameter_sweep(compute, betas, mean_degrees)


def life_rule_sweep(
    birth_values: np.ndarray,
    survive_values: np.ndarray,
    *,
    L: int = 40,
    steps: int = 120,
    density: float = 0.35,
    seed: int | None = None,
) -> np.ndarray:
    """Mean live-cell density of life-like rules over (B, S) rule space.

    Each rule runs from a random soup and the surviving "ash" density is
    returned — dead rules near 0, exploding rules near 1, and the
    Conway-like complex rules forming islands in between.
    """
    rng = np.random.default_rng(seed)

    def compute(b, s):
        life = GameOfLife(
            shape=(L, L),
            birth=(int(b),),
            survive=(int(s),),
            wrap=True,
        )
        life.randomize(density=density, seed=int(rng.integers(2**31)))
        life.run(steps)
        return life.population / (L * L)

    return parameter_sweep(compute, birth_values, survive_values)


def wealth_gini_sweep(
    advantages: np.ndarray,
    taxes: np.ndarray,
    *,
    n_agents: int = 300,
    rounds: int = 30,
    n_transactions: int = 2500,
    seed: int | None = None,
) -> np.ndarray:
    """Stationary Gini over the policy plane (advantage × tax)."""
    from complexity_lab.economics import AssetExchange

    rng = np.random.default_rng(seed)

    def compute(adv, tax):
        eco = AssetExchange(n_agents, seed=int(rng.integers(2**31)))
        hist = eco.run(rounds, n_transactions, advantage=float(adv), tax_rate=float(tax))
        return float(hist[-1])

    return parameter_sweep(compute, advantages, taxes)


def opinion_spread_sweep(
    epsilons: np.ndarray,
    propagandas: np.ndarray,
    *,
    n_agents: int = 300,
    rounds: int = 40,
    echo: bool = True,
    seed: int | None = None,
) -> np.ndarray:
    """Final opinion spread over (ε × propaganda) — the polarization map."""
    from complexity_lab.geopolitics import DeffuantOpinions

    rng = np.random.default_rng(seed)

    def compute(eps, prop):
        model = DeffuantOpinions(
            n_agents, epsilon=float(eps), propaganda=float(prop),
            two_sided=echo and float(prop) > 0,
            seed=int(rng.integers(2**31)),
        )
        model.run(rounds, 2500)
        return model.spread

    return parameter_sweep(compute, epsilons, propagandas)
