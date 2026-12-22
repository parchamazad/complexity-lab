"""SIR epidemics on contact networks.

Discrete-time, fully vectorised: at each step every susceptible node with
``k`` infected neighbours becomes infected with probability ``1-(1-β)^k``,
and every infected node recovers with probability γ. The *topology* is the
star of the show — the same β, γ sweeps differently through a homogeneous
Erdős-Rényi graph than through a hub-dominated Barabási-Albert one.
"""

from __future__ import annotations

import networkx as nx
import numpy as np

SUSCEPTIBLE, INFECTED, RECOVERED = 0, 1, 2
MAX_STEPS = 10_000          # far past the end of any outbreak whose nodes recover; run() stops when nobody is infected


class SIRNetwork:
    """SIR dynamics on an (undirected) graph.

    Parameters
    ----------
    graph:
        The contact network. ``nodes`` lists its labels in sorted order, the
        order of ``state``.
    beta:
        Per-edge infection probability per step.
    gamma:
        Per-node recovery probability per step.
    seed:
        RNG seed for reproducible runs.
    """

    def __init__(
        self,
        graph: nx.Graph,
        beta: float = 0.3,
        gamma: float = 0.1,
        seed: int | None = None,
    ) -> None:
        if not 0.0 <= beta <= 1.0 or not 0.0 <= gamma <= 1.0:
            raise ValueError("beta and gamma must be probabilities in [0, 1]")
        self.graph = graph
        self.nodes = sorted(graph.nodes())
        self.adj = nx.to_numpy_array(graph, nodelist=self.nodes, dtype=float, weight=None)   # contacts, not edge weights
        self.n = self.adj.shape[0]
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.rng = np.random.default_rng(seed)
        self.state = np.zeros(self.n, dtype=np.int8)
        self.time = 0
        self.history: list[tuple[int, int, int]] = []
        self._caught = np.zeros(self.n, dtype=bool)      # seeded or infected; immune nodes are not counted

    @property
    def ever_infected(self) -> int:
        """How many nodes have caught it so far, seeds included, each counted once."""
        return int(self._caught.sum())

    def positions(self, nodes) -> np.ndarray:
        """Where the nodes with these labels sit in ``state``."""
        index = {node: k for k, node in enumerate(self.nodes)}
        return np.array([index[node] for node in nodes], dtype=int)

    def seed_infection(self, n_infected: int = 1, nodes=None) -> None:
        """Infect ``n_infected`` random susceptible nodes (or the given node list).

        Random seeding skips immune nodes, so vaccinating a node and then
        seeding cannot infect it. An explicit ``nodes`` list of labels is
        honoured as given.
        """
        if nodes is None:
            susceptible = np.flatnonzero(self.state == SUSCEPTIBLE)
            chosen = self.rng.choice(susceptible, size=min(n_infected, susceptible.size), replace=False)
        else:
            chosen = self.positions(nodes)
        self.state[chosen] = INFECTED
        self._caught[chosen] = True
        self.history[-1:] = [self.counts()]            # the start, or the same moment of a run under way

    def step(self) -> tuple[int, int, int]:
        """One synchronous update; returns (S, I, R) counts."""
        infected = self.state == INFECTED
        infected_neighbours = self.adj @ infected
        infection_prob = 1.0 - (1.0 - self.beta) ** infected_neighbours
        new_infections = (self.state == SUSCEPTIBLE) & (self.rng.random(self.n) < infection_prob)
        recoveries = infected & (self.rng.random(self.n) < self.gamma)
        self.state[new_infections] = INFECTED
        self.state[recoveries] = RECOVERED
        self._caught |= new_infections
        self.time += 1
        counts = self.counts()
        self.history.append(counts)
        return counts

    def run(self, steps: int = 200) -> np.ndarray:
        """Run to completion or ``steps``; returns the history array."""
        for _ in range(steps):
            counts = self.step()
            if counts[1] == 0:  # epidemic over
                break
        return np.asarray(self.history)

    def counts(self) -> tuple[int, int, int]:
        return (
            int((self.state == SUSCEPTIBLE).sum()),
            int((self.state == INFECTED).sum()),
            int((self.state == RECOVERED).sum()),
        )

    @property
    def final_size(self) -> float:
        """Fraction of the population that was ever infected.

        Nodes that began immune (vaccinated) share the RECOVERED state but
        are not counted.
        """
        return float(self.ever_infected / self.n)


def final_size_curve(
    graph: nx.Graph,
    betas: np.ndarray,
    *,
    gamma: float = 0.1,
    n_seeds: int = 3,
    n_trials: int = 20,
    seed: int | None = None,
) -> np.ndarray:
    """Mean epidemic final size vs β, the infection probability per contact per step."""
    rng = np.random.default_rng(seed)
    sizes = np.empty(len(betas))
    for i, beta in enumerate(betas):
        trial_totals = []
        for trial in range(n_trials):
            model = SIRNetwork(graph, beta=beta, gamma=gamma, seed=int(rng.integers(2**31)))
            model.seed_infection(n_seeds)
            model.run(MAX_STEPS)
            trial_totals.append(model.final_size)
        sizes[i] = float(np.mean(trial_totals))
    return sizes


# ------------------------------------------------------ vaccination control


def vaccinate(
    graph: nx.Graph,
    strategy: str = "random",
    fraction: float = 0.2,
    *,
    seed: int | None = None,
) -> list:
    """Choose nodes to immunise; returns their labels.

    Strategies:
    - ``random``: uniform lottery.
    - ``targeted``: highest-degree hubs first (needs global knowledge).
    - ``acquaintance``: pick a random person, then a random *contact* of
      theirs — biases toward hubs without needing to know the network
      (Cohen, Havlin & ben-Avraham 2003). Nodes without contacts are never
      picked, so a graph with many of them can get fewer than asked for.
    """
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be in [0, 1]")
    rng = np.random.default_rng(seed)
    nodes = sorted(graph.nodes())
    n_vaccinate = int(round(fraction * len(nodes)))
    if n_vaccinate == 0:
        return []
    if strategy == "random":
        chosen = [nodes[k] for k in rng.choice(len(nodes), size=n_vaccinate, replace=False)]
    elif strategy == "targeted":
        degrees = dict(graph.degree())
        chosen = sorted(nodes, key=lambda n: degrees[n], reverse=True)[:n_vaccinate]
    elif strategy == "acquaintance":
        chosen = []
        seen = set()
        attempts = 0
        while len(chosen) < n_vaccinate and attempts < 100 * n_vaccinate:
            person = nodes[int(rng.choice(len(nodes)))]
            contacts = list(graph.neighbors(person))
            attempts += 1
            if not contacts:
                continue
            friend = contacts[int(rng.choice(len(contacts)))]
            if friend not in seen:
                seen.add(friend)
                chosen.append(friend)
    else:
        raise ValueError(f"unknown strategy {strategy!r}")
    return chosen


def vaccination_experiment(
    graph: nx.Graph,
    strategy: str,
    fraction: float,
    *,
    beta: float = 0.15,
    gamma: float = 0.1,
    n_seeds: int = 5,
    n_trials: int = 10,
    seed: int | None = None,
    nodes: list | None = None,
    details: bool = False,
):
    """Mean final size after immunising ``fraction`` of the network.

    ``nodes`` vaccinates that explicit set instead of a strategy (a player's choice), over
    the same seeded outbreaks every strategy gets for the same ``seed``. With
    ``details=True`` the result is ``(mean, infections)``: in how many of the outbreaks each
    node caught the disease, in the sorted order of the labels.
    """
    rng = np.random.default_rng(seed)
    sizes = []
    infections = np.zeros(graph.number_of_nodes(), dtype=int)
    for _ in range(n_trials):
        # Both numbers are drawn for every strategy, so the outbreaks line up.
        vaccine_seed = int(rng.integers(2**31))
        outbreak_seed = int(rng.integers(2**31))
        vaccinated = list(nodes) if nodes is not None else vaccinate(graph, strategy, fraction, seed=vaccine_seed)
        model = SIRNetwork(graph, beta=beta, gamma=gamma, seed=outbreak_seed)
        vaccinated = model.positions(vaccinated)
        model.state[vaccinated] = 2  # born immune
        model.seed_infection(n_seeds)
        model.run(MAX_STEPS)
        sizes.append(model.final_size)
        caught = model.state != SUSCEPTIBLE               # infected or recovered by now
        caught[vaccinated] = False
        infections += caught
    mean = float(np.mean(sizes))
    return (mean, infections) if details else mean
