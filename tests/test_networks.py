"""Sanity tests for networks and epidemics."""

import networkx as nx
import numpy as np
import pytest

from complexity_lab.networks.epidemics import SIRNetwork, final_size_curve
from complexity_lab.networks.graphs import (
    avg_clustering,
    avg_shortest_path,
    barabasi_albert,
    degree_sequence,
    erdos_renyi,
    mean_degree,
    preferential_attachment,
    small_world_profile,
    watts_strogatz,
)


class TestGraphs:
    def test_watts_strogatz_ring_degree(self):
        g = watts_strogatz(60, k=6, p=0.0, seed=0)
        assert g.number_of_nodes() == 60
        assert mean_degree(g) == pytest.approx(6.0)  # untouched ring is k-regular

    def test_small_world_regime(self):
        """Lattice: clustered but long paths. Rewired: clustering stays, paths collapse."""
        lattice = watts_strogatz(150, k=6, p=0.0, seed=1)
        rewired = watts_strogatz(150, k=6, p=0.15, seed=1)
        c_lattice, c_rewired = avg_clustering(lattice), avg_clustering(rewired)
        l_lattice, l_rewired = avg_shortest_path(lattice), avg_shortest_path(rewired)
        assert c_lattice > 0.45
        assert c_rewired > 0.6 * c_lattice  # clustering survives…
        assert l_rewired < 0.6 * l_lattice  # …while paths collapse

    def test_barabasi_albert_has_hubs(self):
        g = barabasi_albert(300, m=2, seed=2)
        degrees = degree_sequence(g)
        assert degrees.mean() == pytest.approx(2 * 2, rel=0.15)  # ~2m
        assert degrees.max() > 6 * degrees.mean()  # a heavy tail exists

    def test_barabasi_albert_heavy_tail(self):
        """Degree distribution drops far faster than any exponential tail."""
        degrees = degree_sequence(barabasi_albert(2000, m=2, seed=3))
        above_mean = degrees > degrees.mean()
        above_2x = degrees > 2 * degrees.mean()
        # For a power law P(k) ~ k^-3: P(2x)/P(x) ≈ 1/8; exponential would be e^-x.
        ratio = above_2x.sum() / above_mean.sum()
        assert 0.05 < ratio < 0.5

    def test_barabasi_albert_can_start_from_the_triangle(self):
        """networkx's default start is a star on m + 1 nodes; the web app starts from a triangle."""
        g = barabasi_albert(120, m=2, seed=0, initial_graph=nx.complete_graph(3))
        assert all(g.has_edge(*edge) for edge in [(0, 1), (0, 2), (1, 2)])
        assert g.number_of_edges() == 3 + 2 * 117                         # a star start gives one edge fewer
        assert barabasi_albert(120, m=2, seed=0).number_of_edges() == 2 + 2 * 117

    def test_preferential_attachment_follows_the_given_random_numbers(self):
        """The rule one link at a time: a node is picked in proportion to its degree, and a
        repeated pick is drawn again rather than doubled."""
        class Scripted:
            used = 0

            def __init__(self, draws):
                self.draws = list(draws)

            def random(self, size=None):
                assert size is None
                self.used += 1
                return self.draws[self.used - 1]

        # offered starts as [0, 1, 0, 2, 1, 2]. Newcomer 3 draws 0 (index 0), 0 again, then 2
        # (index 3); the list gains 0, 3, 2, 3. Newcomer 4 draws 0, 0 again, then 3 (index 7).
        rng = Scripted([0.0, 0.0, 0.5, 0.05, 0.65, 0.75])
        edges = preferential_attachment(5, 2, rng=rng)
        assert edges == [(0, 1), (0, 2), (1, 2), (3, 0), (3, 2), (4, 0), (4, 3)]
        assert rng.used == 6

    def test_preferential_attachment_gives_every_newcomer_m_distinct_earlier_nodes(self):
        edges = preferential_attachment(300, 2, rng=np.random.default_rng(1))
        assert edges[:3] == [(0, 1), (0, 2), (1, 2)]                       # the triangle the web app grows from
        assert len(edges) == 3 + 2 * 297
        for v in range(3, 300):
            targets = [b for a, b in edges if a == v]                      # edges are stored as (newcomer, earlier node)
            assert len(set(targets)) == 2 and all(u < v for u in targets)
        degrees = np.bincount(np.array(edges).ravel(), minlength=300)
        assert degrees.min() == 2 and degrees.max() > 6 * degrees.mean()    # hubs, as in networkx's version

    def test_preferential_attachment_agrees_with_networkx_as_a_distribution(self):
        """networkx draws from Python's generator and cannot be followed number by number, so
        the two generators are compared as distributions: the mean degrees of the biggest hubs,
        the next ranks and the rest are within a few standard errors."""
        count = 300
        library = np.array([np.sort([d for _, d in barabasi_albert(120, 2, seed=s, initial_graph=nx.complete_graph(3)).degree()])[::-1]
                            for s in range(count)])
        twin = np.array([np.sort(np.bincount(np.array(preferential_attachment(120, 2, rng=np.random.default_rng(s))).ravel(), minlength=120))[::-1]
                         for s in range(count)])
        for a, b in ((0, 5), (5, 20), (20, 60), (60, 120)):
            x, y = library[:, a:b].mean(axis=1), twin[:, a:b].mean(axis=1)
            assert abs(x.mean() - y.mean()) < 4 * np.sqrt(x.var(ddof=1) / count + y.var(ddof=1) / count)

    def test_erdos_renyi_thin_tail(self):
        degrees = degree_sequence(erdos_renyi(2000, mean_degree=4, seed=4))
        # Poisson tail tops out a few multiples of the mean — nothing like a
        # BA hub (which exceeds 6x the mean; see test_barabasi_albert_has_hubs).
        assert degrees.max() < 5 * degrees.mean()

    def test_small_world_profile_shape(self):
        ps = np.array([0.0, 0.01, 0.1, 1.0])
        profile = small_world_profile(ps, n=100, k=6, seed=5)
        assert profile["clustering"][0] == pytest.approx(1.0)
        assert profile["path"][0] == pytest.approx(1.0)
        assert profile["path"][-1] < profile["path"][0] / 2
        assert profile["clustering"][-1] < profile["clustering"][1]  # randomness kills C late


class TestSIR:
    def make_graph(self):
        return erdos_renyi(200, mean_degree=6, seed=10)

    def test_population_is_conserved(self):
        model = SIRNetwork(self.make_graph(), beta=0.4, gamma=0.1, seed=11)
        model.seed_infection(5)
        for _ in range(100):
            s, i, r = model.step()
            assert s + i + r == 200

    def test_zero_beta_never_spreads(self):
        model = SIRNetwork(self.make_graph(), beta=0.0, gamma=0.1, seed=12)
        model.seed_infection(3)
        model.run(50)
        assert (model.state == 1).sum() == 0  # seeds recovered; nobody infected

    def test_epidemic_dies_out(self):
        model = SIRNetwork(self.make_graph(), beta=0.5, gamma=0.3, seed=13)
        model.seed_infection(5)
        history = model.run(500)
        assert history.shape[0] < 500  # stopped early: I hit zero
        assert history[-1][1] == 0

    def test_strong_beta_causes_large_outbreak(self):
        model = SIRNetwork(self.make_graph(), beta=0.8, gamma=0.05, seed=14)
        model.seed_infection(5)
        model.run(500)
        assert model.final_size > 0.5

    def test_seeding_specific_nodes(self):
        star = nx.star_graph(20)
        model = SIRNetwork(star, beta=1.0, gamma=0.0, seed=15)
        model.seed_infection(nodes=[0])  # the hub
        for _ in range(3):
            model.step()
        assert (model.state == 1).sum() == 21  # hub seeds every leaf at β=1

    def test_final_size_curve_is_monotone_ish(self):
        g = self.make_graph()
        # Threshold here is R0 = beta*<k>/gamma = 1 -> beta ≈ 0.017 for <k>=6.
        betas = np.array([0.005, 0.01, 0.02, 0.05, 0.2, 0.8])
        sizes = final_size_curve(g, betas, gamma=0.1, n_seeds=3, n_trials=8, seed=16)
        assert sizes[0] < 0.1  # below threshold: dies out
        assert sizes[-1] > 0.4  # above threshold: epidemic
        assert np.all(np.diff(sizes) > -0.05)  # epidemic size grows with β

    def test_bad_probabilities_raise(self):
        with pytest.raises(ValueError):
            SIRNetwork(self.make_graph(), beta=1.5)
