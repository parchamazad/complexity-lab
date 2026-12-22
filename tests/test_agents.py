"""Sanity tests for the agent-based models."""

import numpy as np
import pytest

from complexity_lab.agents.boids import Boids
from complexity_lab.agents.predator_prey import (
    FISH,
    SHARK,
    Wator,
    lotka_volterra,
    lotka_volterra_invariant,
    lotka_volterra_rhs,
)
from complexity_lab.agents.schelling import Schelling


class TestBoids:
    def test_positions_stay_in_box(self):
        flock = Boids(n_boids=80, seed=1)
        for _ in range(120):
            flock.step()
        assert (flock.positions >= 0).all() and (flock.positions < 100.0).all()

    def test_speeds_are_capped(self):
        flock = Boids(n_boids=80, seed=2)
        for _ in range(50):
            flock.step()
        speeds = np.linalg.norm(flock.velocities, axis=1)
        assert np.allclose(speeds, flock.max_speed, atol=1e-6)

    def test_flocking_increases_order(self):
        flock = Boids(n_boids=150, seed=3)
        order0 = flock.order_parameter()
        for _ in range(250):
            flock.step()
        # A random start sits near order ≈ 0; a flock should align well above.
        assert order0 < 0.35
        assert flock.order_parameter() > 0.6

    def test_run_history_shapes(self):
        flock = Boids(n_boids=20, seed=4)
        history = flock.run(10)
        assert history.shape == (11, 20, 2)

    def test_seeded_determinism(self):
        a = Boids(n_boids=30, seed=7).run(20)
        b = Boids(n_boids=30, seed=7).run(20)
        np.testing.assert_array_equal(a, b)

    def test_separation_pushes_neighbours_apart(self):
        """Regression. The separation term had its sign inverted and pulled boids
        together: the flock settled 0.4 apart inside a separation radius of 4."""
        flock = Boids(n_boids=2, size=100, seed=0)
        flock.positions = np.array([[50.0, 50.0], [50.0, 52.0]])     # 2 apart, inside the radius
        flock.velocities = np.array([[3.0, 0.0], [3.0, 0.0]])       # moving in parallel
        flock.step()
        assert flock.positions[1, 1] - flock.positions[0, 1] > 2.1

    def test_a_flock_keeps_its_spacing(self):
        flock = Boids(n_boids=150, size=100, seed=7)
        flock.run(600)
        assert flock.mean_nearest_neighbour_distance() > 1.0      # was 0.45 with the sign inverted
        assert flock.order_parameter() > 0.8        # 0.945 at the lowest over 60 slightly moved starts


    def test_cohesion_does_not_see_the_seam(self):
        """Regression (audit 2026-12-21). Cohesion averaged raw coordinates before wrapping,
        so a neighbourhood straddling the edge pulled toward the middle of the box. The
        torus has no middle: moving every boid by the same amount must not change a step."""
        a = Boids(n_boids=150, size=100, seed=3)
        b = Boids(n_boids=150, size=100, seed=3)
        shift = np.array([37.3, 61.9])
        b.positions = (a.positions + shift) % 100
        for _ in range(5):
            a.step()
            b.step()
        np.testing.assert_allclose(b.velocities, a.velocities, atol=1e-9)
        d = (b.positions - a.positions - shift) % 100
        np.testing.assert_allclose(np.minimum(d, 100 - d), 0, atol=1e-9)

class TestLotkaVolterra:
    def test_rhs_signs(self):
        # Prey grows when predators are scarce; predators decline without prey.
        d = lotka_volterra_rhs(np.array([2.0, 0.5]))
        assert d[0] > 0 and d[1] < 0
        d = lotka_volterra_rhs(np.array([0.0, 3.0]))
        assert d[0] == 0 and d[1] < 0

    def test_orbit_is_closed_ish_and_positive(self):
        _, traj = lotka_volterra((10.0, 5.0), t_max=50.0, dt=0.001)
        assert (traj > 0).all()
        assert traj[:, 0].max() > 13 and traj[:, 0].min() < 4.5  # big swing
        # returns near its starting point after one loop (~t≈25 for defaults)
        dists = np.linalg.norm(traj - traj[0], axis=1)
        assert dists[int(20 / 0.001) : int(35 / 0.001)].min() < 0.5

    def test_invariant_is_conserved(self):
        _, traj = lotka_volterra((10.0, 5.0), t_max=30.0, dt=0.001)
        v = lotka_volterra_invariant(traj)
        assert np.max(np.abs(v - v[0])) < 0.05  # RK4 keeps V nearly flat


class TestWator:
    def test_fish_alone_fill_the_sea(self):
        sea = Wator(shape=(32, 32), n_fish=40, n_sharks=0, fish_breed=4, seed=0)
        for _ in range(120):
            sea.step()
        fish, sharks = sea.counts()
        assert sharks == 0
        assert fish > 900  # exponential growth fills most of the 1024 cells

    def test_predators_need_prey(self):
        sea = Wator(shape=(24, 24), n_fish=0, n_sharks=30, starvation=5, seed=0)
        for _ in range(60):
            sea.step()
        assert sea.counts() == (0, 0)  # every shark starves

    def test_coexistence_oscillation(self):
        # Params tuned so both species survive with boom-bust cycles.
        sea = Wator(shape=(48, 48), n_fish=300, n_sharks=30,
                    fish_breed=5, shark_breed=14, starvation=5, seed=42)
        history = [sea.counts() for _ in range(400) for _ in [sea.step()]]
        fish_counts = [f for f, s in history]
        shark_counts = [s for f, s in history]
        # Both species survive, and they oscillate rather than sit still.
        assert all(f > 0 for f in fish_counts) and all(s > 0 for s in shark_counts)
        assert max(shark_counts) > 2 * min(shark_counts) or max(fish_counts) > 2 * min(fish_counts)
        # Sharks track fish: populations end non-extinct and in sane ranges.
        assert 0 < history[-1][1] < 48 * 48

    def test_eaten_fish_disappear_immediately(self):
        sea = Wator(shape=(3, 3), n_fish=1, n_sharks=1, starvation=99,
                    fish_breed=999, shark_breed=999, seed=0)
        f0, s0 = sea.counts()
        sea.step()
        f1, s1 = sea.counts()
        assert (f0, s0) == (1, 1)
        assert s1 == 1 and f1 in (0, 1)  # shark eats or misses; fish never breed

    def test_grid_values_are_valid_species(self):
        sea = Wator(shape=(20, 20), n_fish=60, n_sharks=10, seed=1)
        for _ in range(50):
            sea.step()
        assert set(np.unique(sea.grid)) <= {0, FISH, SHARK}


class TestSchelling:
    def test_threshold_zero_never_moves(self):
        model = Schelling(shape=(30, 30), threshold=0.0, seed=0)
        assert model.step() == 0

    def test_segregation_intensifies(self):
        mild = Schelling(shape=(50, 50), threshold=0.3, seed=1)
        strong = Schelling(shape=(50, 50), threshold=0.7, seed=1)
        mild.run(80)
        strong.run(80)
        assert mild.segregation_index() > 0.55
        assert strong.segregation_index() > mild.segregation_index()
        assert strong.segregation_index() > 0.8

    def test_segregation_index_counts_agents_only(self):
        """Regression (audit 2026-12-21). Vacant cells entered the mean at 0, so a random city
        read 0.43 instead of 0.5. Two like agents side by side, the rest empty: index 1."""
        model = Schelling(shape=(3, 3), threshold=0.5, seed=0)
        model.grid = np.zeros((3, 3), dtype=model.grid.dtype)
        model.grid[1, 0] = model.grid[1, 1] = 1
        assert model.segregation_index() == 1.0

    def test_everyone_unhappy_keeps_moving(self):
        model = Schelling(shape=(20, 20), threshold=1.01, seed=2)
        moves = model.run(10)
        assert all(m > 0 for m in moves)  # never stabilises, never crashes

    def test_population_is_conserved(self):
        model = Schelling(shape=(40, 40), empty_fraction=0.2, threshold=0.4, seed=3)
        n1 = int((model.grid == 1).sum())
        n2 = int((model.grid == 2).sum())
        model.run(30)
        assert int((model.grid == 1).sum()) == n1
        assert int((model.grid == 2).sum()) == n2

    def test_dissatisfied_agents_relocate_to_empty_cells(self):
        model = Schelling(shape=(24, 24), threshold=0.8, seed=4)
        moved = model.step()
        assert moved > 0
        assert (model.grid == 0).sum() == int(0.15 * 24 * 24)  # empties unchanged

    def test_bad_empty_fraction_raises(self):
        with pytest.raises(ValueError):
            Schelling(shape=(10, 10), empty_fraction=1.0)
