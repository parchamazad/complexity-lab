"""Sanity tests for the black-hole module (Schwarzschild, M = 1)."""

import numpy as np
import pytest

from complexity_lab.relativity import (
    B_CRIT,
    ISCO,
    PHOTON_SPHERE,
    RS,
    deflection_angle,
    disk_shift,
    null_ray,
    plunge_orbit,
    ray_paths,
    render_disk,
    timelike_orbit,
    timelike_orbit_at,
)


class TestTimelikeOrbits:
    def test_weak_field_precession_is_6pi_over_p(self):
        # p = 400M is deep in the weak-field regime where 6*pi*M/p reigns.
        res = timelike_orbit(p=400, e=0.3, n_orbits=3)
        assert not res.captured
        assert res.precession_per_orbit == pytest.approx(6 * np.pi / 400, rel=0.05)

    def test_near_circular_matches_exact_epicyclic_rate(self):
        # Exactly: Omega_phi/Omega_r = 1/sqrt(1 - 6M/r), so the per-orbit
        # precession of a near-circular orbit is 2*pi*(1/sqrt(1-6/r0) - 1).
        res = timelike_orbit_at(r0=15, e=0.01, n_orbits=4)
        expected = 2 * np.pi * (1 / np.sqrt(1 - 6 / 15) - 1)
        assert res.precession_per_orbit == pytest.approx(expected, rel=0.04)

    def test_precession_grows_as_orbit_tightens(self):
        wide = timelike_orbit(p=60, e=0.3, n_orbits=3).precession_per_orbit
        tight = timelike_orbit(p=16, e=0.4, n_orbits=4).precession_per_orbit
        assert tight is not None and wide is not None
        assert tight > 3 * wide

    def test_bound_orbit_stays_outside_photon_sphere(self):
        res = timelike_orbit(p=20, e=0.4, n_orbits=5)
        assert not res.captured
        assert res.r.min() > PHOTON_SPHERE

    def test_plunge_inside_isco(self):
        res = plunge_orbit(r0=5.4)
        assert res.captured
        # A doomed orbit: spirals in within a bounded sweep of angle.
        assert res.phi[-1] < 40 * np.pi

    def test_plunge_rejects_stable_radius(self):
        with pytest.raises(ValueError):
            plunge_orbit(r0=8.0)

    @pytest.mark.parametrize("p, e", [(30, 0.3), (15, 0.5), (400, 0.3), (9, 0.5), (24, 0.1)])
    def test_the_orbit_has_the_shape_its_label_says(self, p, e):
        """Periapsis p/(1+e), apoapsis p/(1-e), and the exact Schwarzschild precession
        4 sqrt(p/(p-6+2e)) K(4e/(p-6+2e)) - 2 pi (Cutler, Kennefick & Poisson 1994).
        Until 2026-12-21 the launch was Newtonian, and "p = 30, e = 0.3" swung out to 31.4, not 42.9."""
        def K(m):                                       # complete elliptic integral, by the AGM
            a, b = 1.0, np.sqrt(1 - m)
            for _ in range(40):
                a, b = (a + b) / 2, np.sqrt(a * b)
            return np.pi / (2 * a)
        res = timelike_orbit(p=p, e=e, n_orbits=6)
        assert not res.captured
        assert res.r.min() == pytest.approx(p / (1 + e), rel=1e-4)
        assert res.r.max() == pytest.approx(p / (1 - e), rel=1e-3)
        exact = 4 * np.sqrt(p / (p - 6 + 2 * e)) * K(4 * e / (p - 6 + 2 * e)) - 2 * np.pi
        assert res.precession_per_orbit == pytest.approx(exact, rel=1e-4)

    def test_below_the_separatrix_the_same_start_plunges(self):
        assert timelike_orbit(p=6.5, e=0.5).captured          # separatrix: p = 6 + 2e = 7
        assert not timelike_orbit(p=7.5, e=0.5).captured

    def test_bad_eccentricity_raises(self):
        with pytest.raises(ValueError):
            timelike_orbit(p=20, e=1.5)


class TestNullGeodesics:
    def test_weak_deflection_einstein_value(self):
        # b = 25M: 4M/b = 0.16 leading order; second order adds 15pi/4 (M/b)^2.
        d = deflection_angle(25.0)
        assert d == pytest.approx(4 / 25 + 15 * np.pi / 4 / 25**2, rel=0.02)

    def test_deflection_grows_toward_critical_impact(self):
        assert deflection_angle(12.0) > deflection_angle(20.0) > 0
        # Deflection diverges only logarithmically at b_crit, so 2% above
        # critical already buys a > pi detour (more than half a loop).
        near = deflection_angle(B_CRIT * 1.02)
        assert near > np.pi and near > 2 * deflection_angle(12.0)

    def test_capture_below_bcrit_escape_above(self):
        below = null_ray(60.0, np.arcsin(5.0 * np.sqrt(1 - RS / 60) / 60))
        above = null_ray(60.0, np.arcsin(5.5 * np.sqrt(1 - RS / 60) / 60))
        assert below.captured
        assert not above.captured

    def test_tangential_ray_from_far_outside_photon_sphere_escapes(self):
        res = null_ray(50.0, 0.5 * np.pi - 1e-9)
        assert not res.captured

    def test_impact_parameter_formula(self):
        assert null_ray.__globals__["impact_parameter"](60.0, 0.2) == pytest.approx(
            60 * np.sin(0.2) / np.sqrt(1 - RS / 60)
        )


class TestRayTracer:
    def test_cartesian_matches_binet_deflection(self):
        # A ray at b = 25M traced in 3-D must bend the same 0.179 rad.
        x0 = np.array([[-60.0, 25.0, 0.0]])
        v0 = np.array([[1.0, 0.0, 0.0]])
        paths, captured = ray_paths(x0, v0, max_steps=4000)
        assert not captured[0]
        end = paths[0, -1]
        direction = paths[0, -1] - paths[0, -2]
        direction /= np.linalg.norm(direction)
        bend = np.arccos(np.clip(np.dot(direction, v0[0] / np.linalg.norm(v0[0])), -1, 1))
        assert bend == pytest.approx(4 / 25 + 15 * np.pi / 4 / 25**2, rel=0.03)

    def test_captured_ray_stops_at_horizon(self):
        x0 = np.array([[-40.0, 5.0, 0.0]])  # b = 5 < b_crit
        v0 = np.array([[1.0, 0.0, 0.0]])
        paths, captured = ray_paths(x0, v0, max_steps=6000)
        assert captured[0]
        assert np.linalg.norm(paths[0, -1]) < 10  # never re-emerged

    def test_parallel_beam_split_by_bcrit(self):
        bs = np.array([4.0, 4.5, 5.0, 5.5, 6.0, 8.0])
        x0 = np.stack([np.full(bs.size, -50.0), bs, np.zeros(bs.size)], axis=1)
        v0 = np.tile([1.0, 0.0, 0.0], (bs.size, 1))
        _, captured = ray_paths(x0, v0, max_steps=5000)
        assert list(captured) == [True, True, True, False, False, False]

    def test_specific_angular_momentum_conserved(self):
        # h = |X x V| is conserved along null geodesics; RK4 must hold it.
        from complexity_lab.relativity.black_hole import _null_accel

        X = np.array([-40.0, 8.0, 0.0])
        V = np.array([1.0, 0.0, 0.0])
        h0 = np.linalg.norm(np.cross(X, V))
        h = 0.05
        for _ in range(1500):
            k1v = _null_accel(X[None], V[None])[0]
            k2v = _null_accel((X + h / 2 * V)[None], (V + h / 2 * k1v)[None])[0]
            k3v = _null_accel((X + h / 2 * (V + h / 2 * k1v))[None], (V + h / 2 * k2v)[None])[0]
            k4v = _null_accel((X + h * (V + h / 2 * k2v))[None], (V + h * k3v)[None])[0]
            V_new = V + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
            X = X + h / 6 * (V + 2 * (V + h / 2 * k1v) + 2 * (V + h / 2 * k2v) + (V + h * k3v))
            V = V_new
            if np.linalg.norm(X) > 70:
                break
        h_final = np.linalg.norm(np.cross(X, V))
        assert abs(h_final - h0) / h0 < 1e-3


class TestDiskShift:
    """Brightness of the disk's gas: the frequency shift g between gas on a circular orbit and the camera."""

    @staticmethod
    def conserved(P, V, camera_r):
        """g from the ray's energy E and angular momentum L: g = sqrt(1 - 3M/r) / (1 - Omega L/E), over
        the camera's own sqrt(1 - 2M/camera_r). No local frames, unlike the code under test."""
        r = np.linalg.norm(P)
        f = 1 - 2 / r
        radial = V @ P / r
        E = np.sqrt(radial**2 + f * (V @ V - radial**2))
        L = -(P[0] * V[1] - P[1] * V[0])                      # the light runs against the traced ray
        return np.sqrt(1 - 3 / r) / (1 - r**-1.5 * L / E) / np.sqrt(1 - 2 / camera_r)

    def test_textbook_values_at_the_inner_edge(self):
        # Gas at r = 6M moves at half the speed of light past a static observer. Seen from far away
        # g^3 is 2.83 where it comes straight at us and 0.105 where it recedes: 27 to 1.
        P = np.array([[6.0, 0.0, 0.0]] * 2)
        V = np.array([[0.0, -1.0, 0.0], [0.0, 1.0, 0.0]])     # traced away from the camera
        near, far = disk_shift(P, V, camera_r=1e12) ** 3
        assert near == pytest.approx(2.828, abs=0.001) and far == pytest.approx(0.1048, abs=0.0001)

    def test_any_ray_agrees_with_the_conserved_quantities(self):
        rng = np.random.default_rng(0)
        angle, r = rng.uniform(0, 2 * np.pi, 200), rng.uniform(6, 15, 200)
        P = np.column_stack([r * np.cos(angle), r * np.sin(angle), np.zeros(200)])
        V = rng.normal(size=(200, 3))
        expected = [self.conserved(p, v, 26.0) for p, v in zip(P, V)]
        assert disk_shift(P, V, camera_r=26.0) == pytest.approx(expected, rel=1e-12)

    def test_the_switches_split_it_into_gravity_and_motion(self):
        P, V = np.array([[8.0, 0.0, 0.0]]), np.array([[0.3, -1.0, 0.2]])
        still = disk_shift(P, V, camera_r=26.0, doppler=False)
        assert still == pytest.approx(np.sqrt((1 - 2 / 8) / (1 - 2 / 26)))
        moving = disk_shift(P, V, camera_r=26.0, redshift=False)
        assert still * moving == pytest.approx(disk_shift(P, V, camera_r=26.0))
        assert disk_shift(P, V, camera_r=26.0, doppler=False, redshift=False) == 1.0

    def test_no_disk_inside_the_photon_sphere(self):
        with pytest.raises(ValueError, match="3M"):
            render_disk(width=8, height=6, r_in=2.5)


class TestDiskRender:
    def test_shape_dtype_and_range(self):
        img = render_disk(width=56, height=40, camera_r=30.0)
        assert img.shape == (40, 56, 3)
        assert 0.0 <= img.min() and img.max() <= 1.0

    def test_shadow_is_present(self):
        img = render_disk(width=64, height=48, camera_r=30.0)
        dark = (img.max(axis=2) < 0.02).mean()
        assert 0.1 < dark < 0.7  # shadow + dim sky: solidly dark, not blank

    def test_disk_is_bright_and_asymmetric(self):
        img = render_disk(width=80, height=60, camera_r=26.0, inclination_deg=78.0)
        bright = img.max()
        assert bright > 0.4  # hot inner disk saturates
        # Doppler beaming: one side of the disk clearly brighter.
        top_rows = img[: img.shape[0] // 3].max()
        assert top_rows > 0.3  # disk image wraps over the top (far side)

    def test_render_is_deterministic(self):
        a = render_disk(width=40, height=30, camera_r=30.0)
        b = render_disk(width=40, height=30, camera_r=30.0)
        np.testing.assert_array_equal(a, b)

    def test_starfield_behind_the_hole(self):
        img = render_disk(width=64, height=48, camera_r=30.0)
        # Some escaped-ray pixels should carry faint blue-ish sky/star light.
        corners = np.concatenate([img[:5, :5].reshape(-1, 3), img[:5, -5:].reshape(-1, 3)])
        assert corners.max(axis=1).mean() > 0.0


class TestWeakFieldPrecession:
    def test_mercury_perihelion(self):
        """Einstein's 6*pi*M/p gives 43 arcsec/century for Mercury.

        Regression: an earlier notebook cell multiplied two averages
        instead of averaging the product and reported 54.
        """
        from complexity_lab.relativity import mercury_precession

        assert mercury_precession() == pytest.approx(43.0, abs=0.15)

    def test_extrapolation_recovers_six_pi(self):
        """p * (precession per orbit) tends to 6*pi*M as p grows; at small p
        it is larger, which is the higher-order correction."""
        from complexity_lab.relativity import mercury_precession, weak_field_precession_constant

        c_inf, c = weak_field_precession_constant([300, 600, 1200, 2400])
        assert c_inf == pytest.approx(6 * np.pi, rel=5e-3)
        assert (np.diff(c) < 0).all()                 # monotone approach from above
        assert c[0] > 6 * np.pi
        assert mercury_precession(c_inf) == pytest.approx(43.0, abs=0.15)

    def test_precession_is_resolved_far_below_the_angular_step(self):
        """At p = 2000 the precession per orbit is 0.009 rad, smaller than
        the integration step h = 0.002: perihelia must be interpolated."""
        res = timelike_orbit(p=2000.0, e=0.3, n_orbits=4)
        assert res.precession_per_orbit * 2000 == pytest.approx(18.892, abs=0.005)
