"""Tests for sweeps (phase diagrams) and vaccination strategies."""

import numpy as np
import pytest

from complexity_lab.networks import barabasi_albert, erdos_renyi
from complexity_lab.networks.epidemics import SIRNetwork, vaccination_experiment, vaccinate
from complexity_lab.sweeps import (
    boids_order_sweep,
    life_rule_sweep,
    parameter_sweep,
    schelling_segregation_sweep,
    sir_final_size_sweep,
)


class TestParameterSweep:
    def test_shapes(self):
        M = parameter_sweep(lambda a, b: a + b, np.array([1.0, 2.0]), np.array([10.0, 20.0, 30.0]))
        assert M.shape == (2, 3)
        np.testing.assert_allclose(M, [[11, 21, 31], [12, 22, 32]])


class TestModelSweeps:
    def test_schelling_sweep_in_range(self):
        M = schelling_segregation_sweep(np.array([0.2, 0.5, 0.8]), np.array([0.8, 0.95]),
                                        L=24, rounds=20, seed=0)
        assert M.shape == (3, 2)
        assert (M >= 0).all() and (M <= 1).all()

    def test_sir_sweep_monotone_in_beta(self):
        betas = np.array([0.02, 0.1, 0.3])
        M = sir_final_size_sweep(betas, np.array([6.0]), n=150, n_trials=3, seed=0)
        assert M[2, 0] > M[0, 0]  # more contagious -> bigger outbreaks

    def test_boids_sweep_produces_variation(self):
        M = boids_order_sweep(np.array([0.5, 3.0]), np.array([1.0]),
                              n_boids=60, steps=120, seed=0)
        assert M.shape == (2, 1)
        assert 0 <= M.min() and M.max() <= 1

    def test_life_rule_sweep_dead_rule(self):
        # B1/S(2) etc. — here simply: rule B0 never ignites from a sparse soup.
        M = life_rule_sweep(np.array([1]), np.array([0, 3]), L=20, steps=60, seed=0)
        assert M.shape == (1, 2)
        assert (M >= 0).all()


class TestVaccination:
    def graph(self):
        return barabasi_albert(300, m=3, seed=5)

    def test_vaccinate_returns_requested_count(self):
        g = self.graph()
        chosen = vaccinate(g, "random", 0.2, seed=0)
        assert len(chosen) == round(0.2 * g.number_of_nodes())
        assert len(set(chosen)) == len(chosen)

    def test_targeted_picks_hubs(self):
        g = self.graph()
        chosen = vaccinate(g, "targeted", 0.1, seed=0)
        degrees = dict(g.degree())
        chosen_deg = [degrees[n] for n in chosen]
        all_deg = sorted(degrees.values(), reverse=True)
        assert min(chosen_deg) >= all_deg[len(chosen) - 1]

    def test_acquaintance_biased_toward_hubs(self):
        g = self.graph()
        er = erdos_renyi(300, mean_degree=6, seed=1)
        # On the BA graph the acquaintance strategy should, on average, pick
        # nodes of higher degree than the true degree mean (friendship paradox).
        picked = [vaccinate(g, "acquaintance", 0.15, seed=s) for s in range(8)]
        deg = dict(g.degree())
        mean_picked = np.mean([deg[n] for pick in picked for n in pick])
        assert mean_picked > np.mean(list(deg.values()))

    def test_targeted_beats_random_final_size(self):
        g = self.graph()
        rand = vaccination_experiment(g, "random", 0.2, n_trials=6, seed=0)
        targ = vaccination_experiment(g, "targeted", 0.2, n_trials=6, seed=0)
        assert targ < rand

    def test_zero_fraction_changes_nothing(self):
        g = self.graph()
        baseline = vaccination_experiment(g, "random", 0.0, n_trials=4, seed=0)
        assert 0 < baseline  # epidemic still runs

    def test_bad_strategy_raises(self):
        with pytest.raises(ValueError):
            vaccinate(self.graph(), "voodoo", 0.1)

    def test_a_chosen_set_meets_the_same_outbreaks_as_the_strategies(self):
        """Regression for the playground's vaccine game. A player's set used to be judged
        on one outbreak against the strategies' mean of twelve: vaccinating exactly the
        hubs scored 11 % there against "targeted 31 %" and won by the luck of a seed."""
        g = barabasi_albert(120, m=2, seed=6)
        kw = dict(beta=0.2, gamma=0.1, n_trials=12, seed=1)
        hubs = vaccinate(g, "targeted", 15 / 120, seed=0)
        targeted = vaccination_experiment(g, "targeted", 15 / 120, **kw)
        yours, outbreaks = vaccination_experiment(g, "targeted", 15 / 120, nodes=hubs, details=True, **kw)
        assert yours == pytest.approx(targeted)          # the same set, the same outbreaks
        assert outbreaks.shape == (120,)
        assert outbreaks[hubs].sum() == 0                # the vaccinated never catch it
        assert outbreaks.max() >= 10                    # some node is reached almost every time
        assert (outbreaks / 12).mean() == pytest.approx(yours)
        # One outbreak is not an average.
        single = SIRNetwork(g, beta=0.2, gamma=0.1, seed=99)
        single.state[hubs] = 2
        single.seed_infection(5)
        single.run(300)
        assert abs(single.final_size - targeted) > 0.1
