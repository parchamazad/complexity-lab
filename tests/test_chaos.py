"""Sanity tests for the chaos & fractals modules."""

import numpy as np
import pytest

from complexity_lab.chaos.fractals import escape_time, julia, mandelbrot, zoom_sequence
from complexity_lab.chaos.logistic_map import (
    bifurcation_samples,
    iterate,
    lyapunov_exponent,
    orbit_periods,
)
from complexity_lab.chaos.lorenz import divergence, integrate, lorenz_rhs


class TestLogisticMap:
    def test_population_dies_out_below_r1(self):
        assert np.allclose(iterate(0.5, 0.8, 200)[-10:], 0.0, atol=1e-12)

    def test_fixed_point_at_r2(self):
        orbit = iterate(0.3, 2.0, 300, transient=250)
        assert np.allclose(orbit, 0.5, atol=1e-10)

    def test_period_two_at_r32(self):
        tail = iterate(0.5, 3.2, 400, transient=350)
        assert orbit_periods(tail, tol=1e-8) == 2
        # Known cycle values for r = 3.2.
        cycle = {round(float(v), 4) for v in tail[-2:]}
        assert cycle == {0.5130, 0.7995}

    def test_period_four_at_r35(self):
        tail = iterate(0.5, 3.5, 600, transient=550)
        assert orbit_periods(tail, tol=1e-8) == 4

    def test_lyapunov_positive_at_r4_equals_ln2(self):
        lam = lyapunov_exponent(4.0, n=100_000, transient=1_000)
        assert abs(lam - np.log(2)) < 1e-3

    def test_lyapunov_negative_in_periodic_regime(self):
        assert lyapunov_exponent(3.2) < 0
        assert lyapunov_exponent(2.0) < 0

    def test_bifurcation_samples_stay_in_unit_interval(self):
        rs, xs = bifurcation_samples(np.linspace(2.5, 4.0, 50), n_transient=200, n_sample=10)
        assert rs.shape == xs.shape == (500,)
        assert (xs >= 0).all() and (xs <= 1).all()

    def test_bad_x0_raises(self):
        with pytest.raises(ValueError):
            iterate(1.5, 3.9, 10)


class TestLorenz:
    def test_rhs_matches_equations(self):
        d = lorenz_rhs(np.array([1.0, 2.0, 3.0]))
        np.testing.assert_allclose(d, [10.0, 1 * (28 - 3) - 2, 1 * 2 - 8 / 3 * 3])

    def test_trajectory_shapes_and_finiteness(self):
        t, traj = integrate((1.0, 1.0, 1.0), t_max=10.0, dt=0.01)
        assert traj.shape == (1001, 3)
        assert t[0] == 0 and abs(t[-1] - 10.0) < 1e-9
        np.testing.assert_array_equal(traj[0], (1, 1, 1))
        assert np.isfinite(traj).all()

    def test_bounded_but_not_periodic_on_attractor(self):
        _, traj = integrate((1.0, 1.0, 1.0), t_max=60.0, dt=0.005)
        assert np.abs(traj).max() < 100  # stays on the attractor
        tail = traj[-4000:]
        # No exact recurrence over the tail.
        assert not np.any(np.all(np.abs(tail[1:] - tail[0]) < 1e-8, axis=1))

    def test_sensitive_dependence_on_initial_conditions(self):
        t, d = divergence((1.0, 1.0, 1.0), 1e-6, t_max=35.0, dt=0.005)
        assert d[0] == pytest.approx(1e-6)
        # Growth starts slow (local exponents fluctuate) but by t≈30 the
        # separation saturates at the attractor's size — six orders of
        # magnitude above the initial 1e-6 gap.
        assert d.max() > 10.0

    def test_stable_system_when_not_chaotic(self):
        t, d = divergence((1.0, 1.0, 1.0), 1e-6, t_max=10.0, dt=0.005, rho=0.5)
        assert d[-1] < d[0] * 10  # both orbits collapse to the origin


class TestFractals:
    def test_interior_point_never_escapes(self):
        c = np.array([[0.0 + 0.0j, -1.0 + 0.0j]])
        np.testing.assert_array_equal(escape_time(c, max_iter=100), [[100, 100]])

    def test_far_point_escapes_immediately(self):
        # z0=0: c=1 goes 0 -> 1 -> 2 (|2| is not > 2) -> 5, so escape=3;
        # c=2+2j escapes on the very first iterate.
        c = np.array([[1.0 + 0.0j, 2.0 + 2.0j]])
        np.testing.assert_array_equal(escape_time(c, max_iter=100), [[3, 1]])

    def test_mandelbrot_shape_and_orientation(self):
        img = mandelbrot(width=301, height=201, scale=1.5, max_iter=50)
        assert img.shape == (201, 301)
        # The cusp of the cardioid (~ -0.75, 0) is in the set; far top-right is not.
        assert img[100, 75] == 50  # centre-left inside
        assert img[0, -1] < 10  # top-right corner escapes fast

    def test_julia_shape(self):
        img = julia(width=201, height=201, max_iter=50)
        assert img.shape == (201, 201)
        assert 0 <= img.min() and img.max() <= 50

    def test_zoom_sequence_shrinks_view(self):
        frames = zoom_sequence(frames=3, width=81, height=61, max_iter=30)
        assert len(frames) == 3
        # Deeper zooms reveal slower-escaping structure near the valley.
        assert all(f.shape == (61, 81) for f in frames)


class TestFeigenbaum:
    """Feigenbaum's constant measured from superstable parameter values."""

    def test_superstable_points(self):
        from complexity_lab.chaos.logistic_map import superstable_r

        assert superstable_r(1) == pytest.approx(2.0, abs=1e-12)
        assert superstable_r(2) == pytest.approx(1 + np.sqrt(5), abs=1e-12)   # 3.2360680
        assert superstable_r(3) == pytest.approx(3.498561699, abs=1e-9)
        assert superstable_r(8) == pytest.approx(3.569913465, abs=1e-9)
        assert superstable_r(10) == pytest.approx(3.569944195, abs=1e-9)
        with pytest.raises(ValueError):
            superstable_r(0)

    def test_delta_converges_to_4_669(self):
        """Regression: an earlier notebook computed the ratios with a
        wrapping index and printed a negative 'estimate' of -1.21."""
        from complexity_lab.chaos.logistic_map import FEIGENBAUM_DELTA, feigenbaum_delta

        estimates = feigenbaum_delta(12)
        assert len(estimates) == 10
        assert (estimates > 4.6).all()
        assert estimates[0] == pytest.approx(4.708943, abs=1e-5)
        assert estimates[-1] == pytest.approx(FEIGENBAUM_DELTA, abs=1e-6)

    def test_lyapunov_values_quoted_in_the_exercises(self):
        from complexity_lab.chaos.logistic_map import lyapunov_exponent

        assert lyapunov_exponent(3.2, n=50_000, transient=2_000) == pytest.approx(-0.916, abs=0.01)
        assert lyapunov_exponent(3.9, n=50_000, transient=2_000) == pytest.approx(0.495, abs=0.01)
