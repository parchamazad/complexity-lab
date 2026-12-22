"""Tests for renormalization: Ising model, Onsager's exact results, block spins."""

import numpy as np
import pytest

from complexity_lab.renormalization import (
    IsingModel,
    T_c,
    coarsen,
    exact_finite_lattice,
    finite_size_magnetization,
    magnetization,
    magnetization_correlation_time,
    onsager_magnetization,
    rg_flow,
)


class TestExactResults:
    def test_critical_temperature_value(self):
        assert T_c == pytest.approx(2.269185, abs=1e-5)

    def test_onsager_magnetization_limits(self):
        assert onsager_magnetization(0.0) == 1.0
        assert onsager_magnetization(1.0) == pytest.approx(1.0, abs=2e-3)
        assert onsager_magnetization(T_c) == 0.0
        assert onsager_magnetization(3.0) == 0.0
        # vanishes with exponent exactly 1/8: m / (T_c - T)^(1/8) -> constant
        ratios = [onsager_magnetization(T_c - d) / d ** 0.125 for d in (0.2, 0.05, 0.005)]
        assert ratios[-1] == pytest.approx(ratios[0], rel=0.05)


class TestIsing:
    def test_cold_lattice_orders(self):
        model = IsingModel(64, T=1.2, seed=0, init="up")
        model.equilibrate(300)
        assert abs(model.magnetization()) > 0.97

    def test_hot_lattice_disorders(self):
        model = IsingModel(64, T=4.5, seed=0)
        model.equilibrate(300)
        assert abs(model.magnetization()) < 0.15

    def test_ordered_start_and_bad_init(self):
        assert IsingModel(16, T=2.0, init="up").magnetization() == 1.0
        with pytest.raises(ValueError):
            IsingModel(16, init="diagonal")

    def test_sweeps_preserve_spin_values(self):
        model = IsingModel(32, T=2.3, seed=1)
        model.run(20)
        assert set(np.unique(model.spins)) <= {-1, 1}

    def test_random_start_can_get_stuck_in_a_stripe_below_Tc(self):
        """Documents the equilibration trap that motivates init='up'.

        Starting hot at low T under periodic boundaries can leave two
        straight domain walls that barely repel: after 1500 sweeps the
        magnetization is still far below the equilibrium value 0.93.
        (Seed-specific, like the trap itself.)
        """
        model = IsingModel(96, T=1.4, seed=2)          # the seed that showed it
        model.equilibrate(1500)
        stuck = abs(model.magnetization())
        reference = IsingModel(96, T=1.4, seed=2, init="up")
        reference.equilibrate(1500)
        assert stuck < 0.5 * abs(reference.magnetization())

    @pytest.mark.parametrize("T", [1.6, 2.0, 2.2])
    def test_magnetization_matches_onsager(self, T):
        """The simulation reproduces the exact spontaneous magnetization."""
        m = IsingModel(64, T=T, seed=1, init="up")
        m.run(1000)
        measured = m.time_averaged_magnetization(20, 20)
        assert measured == pytest.approx(onsager_magnetization(T), abs=0.03)

    def test_finite_size_scaling_at_the_critical_point(self):
        """At T_c, <|m|> follows the exact finite-size law L^(-1/8).

        Below and above T_c it instead tends to a constant. Runs must be
        long and averaged over seeds: one realisation wanders by ±0.05.
        """
        m16 = finite_size_magnetization(16, sweeps=10_000, seeds=2, n_samples=60, every=20)
        m32 = finite_size_magnetization(32, sweeps=12_000, seeds=3, n_samples=60, every=20)
        assert m16 == pytest.approx(16 ** -0.125, abs=0.06)
        assert m32 == pytest.approx(32 ** -0.125, abs=0.06)
        assert m16 > m32

    def test_away_from_Tc_magnetization_does_not_follow_a_power_of_L(self):
        below = [abs(IsingModel(L, T=2.0, seed=0, init="up").run(600).mean()) for L in (16, 32)]
        assert abs(below[0] - below[1]) < 0.04          # a constant, not L^(-1/8)
        assert np.mean(below) == pytest.approx(onsager_magnetization(2.0), abs=0.03)

    def test_finite_size_magnetization_rejects_bad_seeds(self):
        with pytest.raises(ValueError):
            finite_size_magnetization(8, sweeps=1, seeds=0)


class TestBlockSpin:
    def test_coarsen_shape_and_values(self):
        g = np.array([[1, 1, -1, -1],
                      [1, 1, -1, -1],
                      [-1, -1, 1, 1],
                      [-1, -1, 1, 1]])
        c = coarsen(g, 2)
        assert c.shape == (2, 2)
        np.testing.assert_array_equal(c, [[1, -1], [-1, 1]])

    def test_tie_breaks_to_zero(self):
        g = np.array([[1, -1], [-1, 1]])
        assert coarsen(g, 2)[0, 0] == 0

    def test_odd_shape_rounds_down(self):
        assert coarsen(np.ones((5, 5)), 2).shape == (2, 2)

    def test_coarsen_rejects_non_2d(self):
        with pytest.raises(ValueError):
            coarsen(np.zeros(8))

    def test_order_survives_coarse_graining_disorder_stays_small(self):
        cold = IsingModel(128, T=1.5, seed=3, init="up").equilibrate(500)
        flow_cold = np.abs(rg_flow(cold, steps=3))
        hot = IsingModel(128, T=4.0, seed=2).equilibrate(500)
        flow_hot = np.abs(rg_flow(hot, steps=3))
        assert flow_cold[-1] > 0.95
        # A disordered block of N spins has |m| ~ N^(-1/2) from chance alone:
        # 1/8 after one blocking (64x64), 1/4 after three (16x16).
        assert flow_hot[-1] < 0.35

    def test_critical_lattice_keeps_far_more_order_than_a_hot_one(self):
        crit = IsingModel(128, T=T_c, seed=4, init="up")
        crit.equilibrate(1500)
        hot = IsingModel(128, T=3.6, seed=5)
        hot.equilibrate(1500)
        flow_crit = np.abs(rg_flow(crit.spins, steps=3))
        flow_hot = np.abs(rg_flow(hot.spins, steps=3))
        assert flow_crit[-1] > 2 * flow_hot[-1]


def test_magnetization_helper():
    assert magnetization(np.full((4, 4), 1)) == 1.0
    assert magnetization(np.array([[1, -1], [1, -1]])) == 0.0


class TestExactFiniteLattice:
    """Brute-force sums over all spin configurations: a rigorous check at T_c."""

    def test_matches_the_simulation_at_the_critical_point(self):
        exact = exact_finite_lattice(4, T_c)
        model = IsingModel(4, T_c, seed=1)
        model.run(20_000)
        simulated = model.time_averaged_magnetization(400, 50)
        assert exact["m"] == pytest.approx(0.8439, abs=1e-3)      # guards the brute force itself
        assert simulated == pytest.approx(exact["m"], abs=0.02)   # measured: 0.852 against 0.844

    def test_matches_away_from_the_critical_point(self):
        exact = exact_finite_lattice(4, 1.5)
        model = IsingModel(4, 1.5, seed=1)
        model.run(5_000)
        assert model.time_averaged_magnetization(400, 25) == pytest.approx(exact["m"], abs=0.003)

    def test_input_limits(self):
        with pytest.raises(ValueError):
            exact_finite_lattice(5)
        with pytest.raises(ValueError):
            exact_finite_lattice(4, 0.0)


class TestCriticalSlowingDown:
    def test_correlation_time_grows_with_size_at_the_critical_point(self):
        small = magnetization_correlation_time(8, T_c, sweeps=30_000)
        large = magnetization_correlation_time(32, T_c, sweeps=30_000)
        assert small == pytest.approx(2.9, rel=0.25)
        assert large > 5 * small                  # measured: about 41 against 2.9

    def test_it_barely_grows_away_from_the_critical_point(self):
        small = magnetization_correlation_time(8, 3.0, sweeps=30_000)
        large = magnetization_correlation_time(32, 3.0, sweeps=30_000)
        assert large < 2 * small                 # measured: about 1.8 against 1.5

    def test_rejects_too_few_sweeps(self):
        with pytest.raises(ValueError):
            magnetization_correlation_time(4, T_c, sweeps=100)
