"""Tests for tipping points and grid cascades."""

import numpy as np
import pytest

from complexity_lab.criticality import (
    early_warning_signals,
    fold_rhs,
    simulate_drift,
    stable_equilibrium,
    tip_time,
)
from complexity_lab.networks import GridCascade, barabasi_albert, erdos_renyi, watts_strogatz


class TestTippingPoints:
    def test_fold_rhs_and_equilibrium(self):
        assert fold_rhs(-1.0, -0.5) == pytest.approx(0.5)
        assert stable_equilibrium(-0.25) == pytest.approx(-0.5)
        assert stable_equilibrium(0.0) is None
        assert stable_equilibrium(0.3) is None

    def test_drift_past_the_fold_tips(self):
        sim = simulate_drift(-1.5, 0.6, T=400, noise=0.0, seed=0)
        assert tip_time(sim) is not None

    def test_no_tip_if_parameter_stays_short(self):
        sim = simulate_drift(-1.5, -0.3, T=400, noise=0.0, seed=0)
        assert tip_time(sim) is None

    def test_no_tip_while_the_state_rides_the_branch_close_to_the_fold(self):
        """Stopping at r = -0.05 the state ends on the stable branch (x near -0.22), never past
        the saddle. tip_time used to fire here, at t = 552 on the notebook's dial, because it
        only asked how far x had moved from where it started (audit 2026-12-21)."""
        for r_end in (-0.05, -0.02):
            sim = simulate_drift(-1.5, r_end, T=600, noise=0.0)
            assert sim["x"][-1] < 0 and tip_time(sim) is None

    def test_the_tip_is_past_the_saddle(self):
        sim = simulate_drift(-1.5, 0.6, T=500, noise=0.05, seed=7)    # notebook 13's run
        t = tip_time(sim)
        i = int(np.searchsorted(sim["t"], t))
        saddle = np.sqrt(np.maximum(-sim["r"], 0.0))
        assert sim["x"][i] > saddle[i] + 0.5                                     # past the saddle, with the margin
        assert (sim["x"][:i] <= saddle[:i] + 0.5).all()                          # and not before
        assert (sim["x"][i:] > saddle[i:]).all()                                 # and it never comes back

    def test_early_warning_signals_rise_before_the_tip(self):
        # Noisy run drifting toward the fold: variance and AR(1) in the
        # final window on the branch must exceed the first window's —
        # critical slowing down is visible before the transition.
        sim = simulate_drift(-1.5, 0.5, T=800, noise=0.06, seed=3)
        t_tip = tip_time(sim)
        assert t_tip is not None
        branch = sim["x"][sim["t"] < t_tip - 30]
        ews = early_warning_signals(branch, window=len(branch) // 6)
        v, a = ews["variance"], ews["ar1"]
        valid = ews["valid"]
        vi, ai = v[valid], a[valid]
        assert vi[-1] > 1.8 * vi[0]
        assert ai[-1] > ai[0]

    def test_ar1_of_white_noise_is_low(self):
        rng = np.random.default_rng(0)
        ews = early_warning_signals(rng.normal(0, 1, 2000), window=200)
        valid = ews["valid"]
        assert abs(np.nanmean(ews["ar1"][valid])) < 0.15

    def test_early_warning_rejects_oversized_window(self):
        with pytest.raises(ValueError):
            early_warning_signals(np.zeros(10), window=10)


class TestGridCascade:
    """Motter-Lai proper: shortest-path loads, traffic re-routed after failures."""

    @staticmethod
    def graph():
        return barabasi_albert(150, m=2, seed=0)

    def test_robust_yet_fragile(self):
        model = GridCascade(self.graph(), tolerance=0.2)
        hub = model.trigger(attack="hub")
        random = model.cascade_sizes(12, attack="random", seed=1)
        assert hub > 0.5 * 150            # one well-aimed failure takes most of the network
        assert random.mean() < 0.10 * 150  # random failures barely spread
        assert hub > 8 * random.mean()

    def test_no_spare_capacity_lets_even_random_failures_cascade(self):
        model = GridCascade(self.graph(), tolerance=0.0)
        assert model.trigger(attack="hub") > 0.5 * 150
        assert model.cascade_sizes(8, attack="random", seed=1).mean() > 0.2 * 150

    def test_generous_spare_capacity_stops_cascades(self):
        sizes = GridCascade(self.graph(), tolerance=2.0).cascade_sizes(8, seed=1)
        assert sizes.mean() < 1.5

    def test_trigger_leaves_the_model_untouched(self):
        model = GridCascade(self.graph(), tolerance=0.2)
        before = model.initial_load.copy()
        assert model.trigger(attack="hub") == model.trigger(attack="hub")
        assert np.array_equal(before, model.initial_load)

    def test_sizes_within_bounds(self):
        model = GridCascade(watts_strogatz(60, k=4, p=0.2, seed=6), tolerance=0.1)
        sizes = model.cascade_sizes(6, seed=7)
        assert (sizes >= 1).all() and (sizes <= 60).all()

    def test_bad_arguments_raise(self):
        g = barabasi_albert(30, m=1, seed=8)
        with pytest.raises(ValueError):
            GridCascade(g, tolerance=-1)
        with pytest.raises(ValueError):
            GridCascade(g, load="magic")
        with pytest.raises(ValueError):
            GridCascade(g, redistribution="teleport")
        with pytest.raises(ValueError):
            GridCascade(g, load="degree", redistribution="shortest_paths")


class TestLocalSplitVariant:
    """Degree loads handed to neighbours: a cliff at alpha = 1 / k."""

    def test_cliff_on_a_regular_lattice(self):
        g = watts_strogatz(120, k=4, p=0.0, seed=4)      # every node has degree 4
        just_below = GridCascade(g, tolerance=0.25 - 0.01, load="degree", redistribution="split")
        at_and_above = GridCascade(g, tolerance=0.25, load="degree", redistribution="split")
        assert just_below.trigger(attack="hub") == 120
        assert at_and_above.trigger(attack="hub") == 1

    def test_cliff_where_most_nodes_have_degree_two(self):
        g = barabasi_albert(200, m=2, seed=5)
        assert min(d for _, d in g.degree()) == 2
        just_below = GridCascade(g, tolerance=0.5 - 0.01, load="degree", redistribution="split")
        at_and_above = GridCascade(g, tolerance=0.5, load="degree", redistribution="split")
        assert just_below.trigger(attack="hub") == 200
        assert at_and_above.trigger(attack="hub") == 1

    def test_random_failures_cascade_too(self):
        """Why this variant cannot show 'robust yet fragile'."""
        g = barabasi_albert(200, m=2, seed=5)
        sizes = GridCascade(g, tolerance=0.2, load="degree", redistribution="split").cascade_sizes(20, seed=1)
        assert sizes.mean() > 0.4 * 200
