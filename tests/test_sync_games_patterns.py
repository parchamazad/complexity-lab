"""Tests for synchronization, games, and patterns modules."""

import networkx as nx
import numpy as np
import pytest

from complexity_lab.chaos.double_pendulum import energy, integrate, positions
from complexity_lab.chaos.newton_fractal import newton_fractal
from complexity_lab.games import DEFECT, SpatialPrisonersDilemma
from complexity_lab.patterns import AntTrails, DLA, GrayScott, Physarum
from complexity_lab.synchronization import Kuramoto


class TestKuramoto:
    def graph(self):
        return nx.erdos_renyi_graph(80, 0.1, seed=0)

    def test_incoherent_at_zero_coupling(self):
        model = Kuramoto(self.graph(), K=0.0, seed=1)
        model.run(15)
        assert model.coherence() < 0.25  # random phases: r ~ 1/sqrt(N)

    def test_synchronizes_at_strong_coupling(self):
        model = Kuramoto(self.graph(), K=6.0, seed=1)
        model.run(30)
        assert model.coherence() > 0.9

    def test_identical_frequencies_lock(self):
        model = Kuramoto(self.graph(), K=1.0, omega_spread=1e-12, seed=2)
        model.run(10)
        assert model.coherence() > 0.95

    def test_deterministic(self):
        a = Kuramoto(self.graph(), K=2.0, seed=3).run(5)
        b = Kuramoto(self.graph(), K=2.0, seed=3).run(5)
        np.testing.assert_allclose(a, b)


class TestSpatialPD:
    def test_all_cooperators_stay(self):
        game = SpatialPrisonersDilemma(20, 1.5, seed=0)
        game.strategy[:] = 1
        game.step()
        assert game.cooperation_fraction == 1.0

    def test_cooperation_survives_at_moderate_b(self):
        game = SpatialPrisonersDilemma(40, 1.6, seed=1)
        game.seed_single_defector()
        game.run(30)
        assert game.cooperation_fraction > 0.3  # space shields cooperators

    def test_defection_wins_at_high_b(self):
        game = SpatialPrisonersDilemma(40, 2.0, seed=2)
        game.randomize(0.5)
        game.run(40)
        assert game.cooperation_fraction < 0.2

    def test_no_self_play_in_scores(self):
        """A lone cooperator surrounded by defectors scores 0, not 1."""
        game = SpatialPrisonersDilemma(5, 1.5, seed=0)
        game.strategy[:] = DEFECT
        game.strategy[2, 2] = 1
        payoff = game._payoff()
        assert payoff[2, 2] == 0.0
        # A defector adjacent to that cooperator earns b.
        assert payoff[2, 3] == pytest.approx(game.b)

    def test_bad_b_raises(self):
        with pytest.raises(ValueError):
            SpatialPrisonersDilemma(20, b=2.5)


class TestPhysarum:
    def test_field_grows_and_stays_finite(self):
        slime = Physarum(n_agents=300, shape=(60, 60), seed=0)
        slime.run(100)
        assert np.isfinite(slime.field).all()
        assert slime.field.max() > 0

    def test_agents_stay_in_bounds(self):
        slime = Physarum(n_agents=200, shape=(60, 60), seed=1)
        slime.run(150)
        assert ((slime.pos >= -0.5) & (slime.pos < 60.5)).all()          # never further out than the edge cells they round to
        assert ((slime.pos.round() >= 0) & (slime.pos.round() < 60)).all()

    def test_field_decays_without_agents(self):
        slime = Physarum(n_agents=0, shape=(40, 40), seed=2)
        slime.field[20, 20] = 100.0
        slime.run(200)
        assert slime.field.max() < 100.0  # evaporation wins

    def test_food_sites_keep_emitting(self):
        slime = Physarum(n_agents=2000, shape=(80, 80), seed=3)
        slime.run(300)
        img = slime.image()
        # The 5 food sites emit constantly: each has neighbours well above zero.
        for r, c in slime.food_sites.astype(int):
            patch = img[r - 2 : r + 3, c - 2 : c + 3]
            assert patch.max() > 1.0


class TestGrayScott:
    def test_stays_bounded_without_clipping(self):
        gs = GrayScott((60, 60), f=0.030, k=0.057, seed=0)
        gs.run(3000)
        assert 0 <= gs.U.min() and gs.U.max() <= 1 and 0 <= gs.V.min() and gs.V.max() <= 1

    def test_default_start_grows_into_a_pattern(self):
        gs = GrayScott((80, 80), seed=1)              # a central disc of activator
        gs.run(2000)
        assert gs.V.std() > 0.05

    def test_outside_the_pattern_band_vanishes_or_goes_uniform(self):
        """Regression. A notebook panel once labelled "waves" was a dead pattern
        that looked alive only because its colour scale was auto-ranged."""
        dead = GrayScott((70, 70), f=0.014, k=0.045, seed=2)
        dead.run(2000)
        assert dead.V.max() < 0.01
        uniform = GrayScott((64, 64), f=0.050, k=0.057, seed=3)
        uniform.seed_blobs(12)
        uniform.run(4000)
        assert uniform.V.std() < 1e-9 and uniform.V.mean() > 0.2

    def test_a_single_cell_dies_at_the_standard_constants(self):
        gs = GrayScott((64, 64), seed=3)
        gs.seed_specks(12)
        assert gs.U.min() == 1.0 and gs.V.sum() == 6.0     # a bath of U with twelve specks
        gs.run(2000)
        assert gs.V.max() < 0.01                          # diffuses away before it can react

    def test_specks_grow_only_at_low_diffusion(self):
        """seed_specks was the library's start while its diffusion constants were
        Du = 0.16, Dv = 0.08; it is kept for that regime."""
        gs = GrayScott((64, 64), f=0.030, k=0.057, Du=0.16, Dv=0.08, seed=3)
        gs.seed_specks(12)
        gs.run(4000)
        assert gs.V.std() > 0.05

    def test_laplacian_is_the_nearly_isotropic_nine_point_stencil(self):
        gs = GrayScott((5, 5), seed=0)
        spike = np.zeros((5, 5))
        spike[2, 2] = 1.0
        lap = gs._laplacian(spike)
        assert lap[2, 2] == -1.0
        assert lap[1, 2] == pytest.approx(0.2) and lap[3, 2] == pytest.approx(0.2)
        assert lap[1, 1] == pytest.approx(0.05) and lap[3, 3] == pytest.approx(0.05)
        # the 5-point stencil it replaced put 1 on the edges and 0 on the diagonals
        assert lap[1, 1] > 0 and lap[1, 2] < 1


class TestAntTrails:
    def test_food_pipeline_forms(self):
        at = AntTrails((40, 40), n_ants=80, seed=0)
        at.run(1000)
        assert at.food_delivered > 20
        assert sum(at.food_remaining.values()) < 800  # some food harvested

    def test_pheromone_laid_by_carriers(self):
        at = AntTrails((30, 30), n_ants=50, seed=1)
        at.run(600)
        assert at.pheromone.max() > 1.0

    def test_ants_stay_in_bounds(self):
        at = AntTrails((24, 24), n_ants=30, seed=2)
        at.run(300)
        assert (at.ant_pos >= 0).all() and (at.ant_pos < 24).all()


class TestDLA:
    def test_grows_to_target(self):
        dla = DLA(radius=30, seed=0)
        dla.grow(200)
        assert dla.n_stuck >= 201
        assert dla.cluster.sum() == dla.n_stuck

    def test_cluster_connected(self):
        dla = DLA(radius=25, seed=1)
        dla.grow(120)
        # Every stuck cell must be reachable from the seed via 8-connectivity.
        import networkx as nx

        g = nx.Graph()
        cells = list(zip(*np.nonzero(dla.cluster)))
        g.add_nodes_from(cells)
        for r, c in cells:
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if (dr, dc) and (r + dr, c + dc) in g:
                        g.add_edge((r, c), (r + dr, c + dc))
        assert nx.is_connected(g)

    def test_birth_order_increases(self):
        dla = DLA(radius=30, seed=2)
        dla.grow(150)
        order = dla.birth_order[dla.cluster]
        # Birth orders form 1..n exactly once each (seed = 1).
        assert sorted(order.tolist()) == list(range(1, dla.n_stuck + 1))

    def test_grows_by_exactly_the_number_asked(self):
        dla = DLA(radius=60, seed=3)
        dla.grow(500)
        assert dla.n_stuck == 501

    def test_walkers_start_on_a_circle_just_outside_the_cluster(self):
        """Notebook 09: walkers walk in from outside. They used to start anywhere in a disc of
        radius 0.75 R, a quarter of them on or next to the cluster."""
        dla = DLA(radius=100, seed=4)
        dla.grow(800)
        rows, cols = np.nonzero(dla.cluster)
        reach = np.hypot(rows - dla.center[0], cols - dla.center[1]).max()
        assert dla._spawn_ring == pytest.approx(reach + 5)
        r = np.linalg.norm(dla._spawn(5000) - np.array(dla.center), axis=1)
        assert np.allclose(r, reach + 5)

    def test_the_walk_has_no_drift(self):
        """A (0, 0) draw used to become a step down: a drift of 1/9 cell per step, which grew the
        cluster 23 to 28 rows off its seed (audit 2026-12-21), the same way every time: on these
        twelve seeds all twelve centres sat above the seed, by 9.8 rows on average. A branchy
        cluster's centre still wanders by chance, but now to either side."""
        offsets = []
        for seed in range(12):
            dla = DLA(radius=80, seed=seed)
            dla.grow(2000)
            rows, _ = np.nonzero(dla.cluster)
            offsets.append(rows.mean() - dla.center[0])
        assert min(offsets) < 0 < max(offsets) and abs(np.mean(offsets)) < 6


class TestDoublePendulum:
    def test_energy_conserved(self):
        _, traj = integrate((np.pi / 2 + 0.5, 0, np.pi / 2, 0), t_max=10, dt=0.0005)
        E = energy(traj)
        assert abs(E[-1] - E[0]) < 1e-8 * abs(E[0]) + 1e-6

    def test_chaotic_divergence(self):
        # Energetic initial conditions deep in the chaotic regime.
        state0 = (1.8, 0.0, -1.9, 0.5)
        _, a = integrate(state0, t_max=30, dt=0.0005)
        _, b = integrate((1.8 + 1e-6, 0.0, -1.9, 0.5), t_max=30, dt=0.0005)
        gap = np.linalg.norm(a - b, axis=1)
        assert gap[-1] > 1.0  # 1e-6 grows to complete decorrelation

    def test_small_oscillation_is_quasi_periodic(self):
        _, traj = integrate((0.2, 0, 0.2, 0), t_max=10, dt=0.001)
        t2 = traj[:, 2]
        # Second arm angle must return near its start many times.
        crossings = np.sum((np.abs(t2 - 0.2) < 0.05))
        assert crossings > 100

    def test_positions_follow_geometry(self):
        _, traj = integrate((0.0, 0, 0.0, 0), t_max=1, dt=0.01)
        p1, p2 = positions(traj)
        np.testing.assert_allclose(p1[0], [0.0, -1.0])  # arms straight down
        np.testing.assert_allclose(p2[0], [0.0, -2.0])


class TestNewtonFractal:
    def test_cubic_has_three_basins(self):
        basin, _ = newton_fractal([1, 0, 0, -1], width=121, height=101, scale=1.5, max_iter=40)
        found = set(basin.ravel().tolist())
        assert {0, 1, 2} <= found

    def test_quartic_has_four_basins(self):
        basin, _ = newton_fractal([1, 0, 0, 0, -1], width=121, height=101, scale=1.5, max_iter=40)
        assert len(set(basin.ravel().tolist()) - {-1}) == 4

    def test_pixels_at_roots_converge_to_that_root(self):
        coeffs = [1, 0, 0, -1]
        basin, iters = newton_fractal(coeffs, width=201, height=161, scale=1.5, max_iter=10)
        solver_roots = np.roots(coeffs)
        analytic = [np.exp(2j * np.pi * k / 3) for k in range(3)]
        H, W = basin.shape
        x_span = 3.0 * W / H  # re range width
        for root in analytic:
            k = int(np.argmin(np.abs(solver_roots - root)))
            row = int(round((1.5 - root.imag) / 3.0 * (H - 1)))
            col = int(round((root.real + x_span / 2) / x_span * (W - 1)))
            # A small patch around the root must all drain to that root,
            # and quickly.
            patch_basin = basin[row - 1 : row + 2, col - 1 : col + 2]
            patch_iters = iters[row - 1 : row + 2, col - 1 : col + 2]
            assert (patch_basin == k).all()
            assert patch_iters.max() <= 4

    def test_unconverged_pixels_are_rare(self):
        basin, _ = newton_fractal([1, 0, 0, -1], width=101, height=101, scale=1.5, max_iter=40)
        assert (basin == -1).sum() < 0.02 * basin.size
