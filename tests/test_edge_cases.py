"""Library inputs the notebooks do not reach, where the 2026-12-21 audit found wrong answers.

Every test here failed on the code before the fix it stands for.
"""

from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from complexity_lab.agents.predator_prey import FISH, SHARK, Wator, lotka_volterra
from complexity_lab.agents.schelling import Schelling
from complexity_lab.chaos.logistic_map import iterate, orbit_periods
from complexity_lab.chaos.double_pendulum import integrate as integrate_pendulum
from complexity_lab.chaos.lorenz import divergence, integrate as integrate_lorenz
from complexity_lab.economics import MarketWealth
from complexity_lab.evolution import ReplicatorDynamics, fixed_points
from complexity_lab.geopolitics import richardson_eigenvalues
from complexity_lab.networks import GridCascade
from complexity_lab.networks.epidemics import INFECTED, SIRNetwork, vaccinate, vaccination_experiment
from complexity_lab.patterns import AntTrails, GrayScott, Physarum, physarum_flow
from complexity_lab.renormalization import IsingModel, magnetization_correlation_time
from complexity_lab.renormalization import ising


class TestTubes:
    def test_a_source_cut_off_from_the_drain_carries_nothing(self):
        # The first of three tubes in a row starts shut, so nothing can reach the drain.
        # It used to divide by zero and leave NaN conductivities.
        flow = physarum_flow((1, 4), [(0, 0), (0, 3)], initial=[0.0005, 0.5, 0.5], steps=3)
        assert np.allclose(flow.conductivity, np.array([0.0005, 0.5, 0.5]) / 8)     # idle tubes halve each step

    def test_a_cut_off_source_leaves_the_others_flowing(self):
        # Row of 5, drain in the middle: the left source is cut off, the right one is not.
        flow = physarum_flow((1, 5), [(0, 2), (0, 0), (0, 4)], initial=[0.5, 0.0005, 0.5, 0.5], steps=40)
        assert flow.conductivity[0] < 1e-3 and np.allclose(flow.conductivity[2:], 1.0, atol=1e-6)


class TestAnts:
    def test_noise_changes_the_walk(self):
        fields = []
        for noise in (0.1, 10.0):
            colony = AntTrails((20, 20), n_ants=40, noise=noise, seed=3)
            colony.run(200)
            fields.append(colony.pheromone)
        assert not np.array_equal(*fields)

    def test_carriers_take_the_short_way_round_the_torus(self):
        # Nest at (0, 0) of a 10x10 torus, carrier at (8, 0): home is two steps down, across the seam.
        steps = []
        for seed in range(20):
            colony = AntTrails((10, 10), n_ants=1, nest=(0, 0), food_sites=[(5, 5)], seed=seed)
            colony.ant_pos[:] = (8, 0)
            colony.carrying[:] = True
            colony.step()
            steps.append(int(colony.ant_pos[0, 0]))
        assert steps.count(9) >= 14 and steps.count(7) <= 4          # homing is followed 80 % of the time


class TestPhysarum:
    def test_an_agent_rounded_onto_the_far_edge_stands_in_the_first_cell(self):
        # The old trail rules wrap in double precision and store in single: 9.9999999 becomes 10.0, one past the last cell.
        slime = Physarum(shape=(10, 10), n_agents=1, food_sites=[], seed=0, rules="trail", population="adapt")
        slime.field[:] = 0.0
        slime.field[0, 0] = 7.0
        slime.pos[:] = np.float32(9.9999999)
        assert slime._strength_underfoot()[0] == 7.0

    def test_a_child_is_not_born_through_the_wall(self):
        box = Physarum(shape=(10, 10), n_agents=1, boundary="wall", food_sites=[], seed=0)
        box.cell = np.array([5])                                     # the top row
        assert box._first_free_cells(np.array([0])).tolist() == [6]  # east: north is outside the box
        ring = Physarum(shape=(10, 10), n_agents=1, boundary="torus", food_sites=[], seed=0)
        ring.cell = np.array([5])
        assert ring._first_free_cells(np.array([0])).tolist() == [95]

    def test_sites_that_share_a_small_trail_are_joined(self):
        box = Physarum(shape=(40, 40), n_agents=1, food_sites=[(20, 10), (20, 30)], seed=0)
        box.field[:] = 0.0
        box.field[20, 8:33] = box.deposit                            # 25 cells, touching both sites
        box.field[0:19, 10] = box.deposit                            # and beside the first site ...
        box.field[0, 10:40] = box.deposit                            # ... a longer trail that misses the second
        assert box.network()["joined"] == 1


def test_seed_blobs_cover_an_oblong_grid():
    wide = GrayScott((40, 200), seed=0)
    wide.seed_blobs(12)
    columns = np.flatnonzero(wide.V.any(axis=0))
    assert columns.max() > 100
    tall = GrayScott((200, 40), seed=0)
    tall.seed_blobs(12, radius=2.0)
    assert tall.V.sum() > 9 * 12                                     # a disc covers 9 to 14 cells; off-grid centres gave none


class TestSplitCascade:
    @staticmethod
    def survivors(a, b):
        """Node 0 feeds a and b, which are neighbours and overload in the same round; a leads on to p = 3,
        b to q = 4. Returns which of a, b, p, q are left when node 0 fails."""
        p, q = 3, 4
        g = nx.Graph([(0, a), (0, b), (a, b), (a, p), (b, q)])
        g.add_edges_from((leaf, 10 * leaf + k) for leaf in (p, q) for k in range(9))
        alive = GridCascade(g, tolerance=0.2, load="degree", redistribution="split").trigger(0, return_survivors=True)[1]
        return {name for name, node in zip("abpq", (a, b, p, q)) if node in alive}

    def test_the_order_of_the_nodes_does_not_matter(self):
        assert self.survivors(1, 2) == self.survivors(2, 1)

    def test_a_node_failing_in_the_same_round_receives_nothing(self):
        # Node 0 (load 2) gives a and b 1 each: 4 against a capacity of 3.6, so both fail together and each
        # hands its whole 4 to p or q (load 10, capacity 12), which break too. The first to fail used
        # to give half of its 4 to the other, which was failing already, and spared p or q.
        assert self.survivors(1, 2) == set()


class TestLabels:
    """Graphs whose nodes are not called 0 ... n-1."""

    def test_vaccinating_a_named_hub_protects_the_hub(self):
        star = nx.Graph([(1, 2), (1, 3)])                            # the hub is node 1, not position 1
        assert vaccinate(star, "targeted", 1 / 3) == [1]
        # With the hub immune, the one seed cannot reach anybody: 1 of 3 is ever infected.
        assert vaccination_experiment(star, "targeted", 1 / 3, beta=1.0, gamma=0.5, n_seeds=1, n_trials=5, seed=0) \
            == pytest.approx(1 / 3)

    def test_string_labels_work(self):
        star = nx.Graph([("hub", "a"), ("hub", "b"), ("hub", "c")])
        assert vaccinate(star, "targeted", 0.25) == ["hub"]
        assert set(vaccinate(star, "acquaintance", 0.5, seed=0)) <= set(star)
        model = SIRNetwork(star, seed=0)
        model.seed_infection(nodes=["hub"])
        assert model.state[model.nodes.index("hub")] == INFECTED and model.counts() == (3, 1, 0)


class TestMarket:
    def test_a_unanimous_round_keeps_the_money(self):
        for seed in range(200):
            market = MarketWealth(3, 1, 1, redivision_rate=0.0, seed=seed)
            market.run(20)
            assert market.money.sum() == pytest.approx(market.total)

    def test_a_tie_pays_the_side_the_game_scored(self):
        ties = 0
        for seed in range(20):
            market = MarketWealth(4, 2, 2, stake_fraction=0.1, redivision_rate=0.0, seed=seed)
            for _ in range(20):
                game, before = market.game, market.money.copy()
                played = game.strategies[np.arange(4), game.scores.argmax(axis=1), game.history]
                attendance, _ = market.step()
                if attendance == 0:
                    ties += 1
                    won_side = 1 if game.history & 1 else -1         # the game's own record of who won
                    assert np.all(market.money[played == won_side] > before[played == won_side])
        assert ties > 20


@pytest.mark.parametrize("run", [
    lambda: lotka_volterra(t_max=1.0, dt=0.3)[0],
    lambda: integrate_lorenz((1.0, 1.0, 1.0), 1.0, 0.3)[0],
    lambda: divergence((1.0, 1.0, 1.0), 1e-6, 1.0, 0.3)[0],
    lambda: integrate_pendulum((0.1, 0.0, 0.1, 0.0), 1.0, 0.3)[0],
    lambda: ReplicatorDynamics("stag_hunt").trajectory(0.4, 1.0, 0.3)[0],
], ids=["lotka_volterra", "lorenz", "divergence", "double_pendulum", "replicator"])
def test_times_are_the_times_of_the_steps(run):
    assert run() == pytest.approx([0.0, 0.3, 0.6, 0.9])              # not 0 ... 1 stretched over three steps


def test_a_short_orbit_has_no_made_up_period():
    assert orbit_periods(np.asarray(iterate(0.4, 4.0, 30))) is None
    assert orbit_periods(np.asarray(iterate(0.4, 3.9, 60))) is None
    assert orbit_periods(np.array([])) is None
    assert orbit_periods(np.tile([0.2, 0.7], 5)) == 2


def test_a_stable_point_near_zero_is_called_stable():
    game = np.array([[-99.5, 1.0], [0.0, 0.5]])                      # x* = 0.005
    flow = ReplicatorDynamics(game)
    assert flow.dx(0.0025) > 0 > flow.dx(0.01)                       # the flow runs into it from both sides
    assert fixed_points(game)[0.005] == "stable"


def test_complex_arms_race_eigenvalues():
    ours = sorted(richardson_eigenvalues(1.0, 1.0, -1.0, 1.0), key=lambda z: z.imag)
    assert ours == pytest.approx([-1 - 1j, -1 + 1j])


class TestIsing:
    def test_an_odd_lattice_is_refused(self):
        with pytest.raises(ValueError, match="even"):
            IsingModel(3)

    def test_a_frozen_lattice_has_no_correlation_time(self):
        assert np.isnan(magnetization_correlation_time(4, 0.3, sweeps=1000))

    def test_a_slow_series_is_not_reported_as_the_fastest(self):
        # AR(1) with a memory of 600 steps: its correlation falls to 0.05 only after about 1,800 lags,
        # past the 1,000 that used to be searched, and the answer came back as 0.5.
        rng = np.random.default_rng(0)
        keep = np.exp(-1 / 600)
        series = np.empty(1_000_000)
        value = 0.0
        for k, kick in enumerate(rng.standard_normal(series.size)):
            value = keep * value + kick
            series[k] = value
        assert ising._integrated_time(series) == pytest.approx(600 * 0.95, rel=0.15)

    def test_a_run_too_short_for_its_answer_is_refused(self):
        with pytest.raises(ValueError, match="longer"):
            ising._integrated_time(np.r_[np.zeros(500), np.ones(100)])     # one flip in the whole run


def test_a_schelling_threshold_ignores_rounding():
    # np.arange(0.15, 0.86, 0.1) holds 0.7500000000000001, and 6 like neighbours of 8 used to fall short of it.
    exact, rounded = (Schelling((30, 30), threshold=t, seed=0) for t in (0.75, 0.7500000000000001))
    exact.run(20), rounded.run(20)
    assert np.array_equal(exact.grid, rounded.grid)


def test_the_readme_s_library_example_runs():
    text = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    code = text.split("## Using the library directly")[1].split("```python\n")[1].split("```")[0]
    names = {}
    exec(code, names)
    assert names["life"].population > 0


class TestWatorTurns:
    def test_a_shark_moves_one_cell_a_tick(self):
        # A row of fish on a 1 x 12 ring-like strip: a shark that ate a fish still waiting for its
        # turn used to act again in that fish's place.
        for seed in range(30):
            sea = Wator((3, 30), n_fish=0, n_sharks=0, seed=seed, starvation=99, fish_breed=99, shark_breed=99)
            for c in range(3, 28):
                sea.grid[1, c] = FISH
                sea.breed_clock[(1, c)] = 0
            sea.grid[1, 2] = SHARK
            sea.breed_clock[(1, 2)] = sea.starve_clock[(1, 2)] = 0
            sea.step()
            assert sea.counts()[0] >= 24                             # at most one fish eaten
            assert list(sea.breed_clock[p] for p in sea.starve_clock) == [1]    # one turn taken


# ---------------------------------------------------------------- the audit's low-severity items


class TestChaosAndEvolution:
    def test_the_bifurcation_diagram_reaches_chaos_at_r_4(self):
        from complexity_lab.chaos.logistic_map import bifurcation_samples
        _, xs = bifurcation_samples(np.array([4.0]))
        assert xs.max() > 0.9 and xs.std() > 0.2           # x0 = 0.5 gave 0.5 -> 1 -> 0 and one dot

    def test_a_replicator_tie_is_settled_by_the_flow_next_to_it(self):
        from complexity_lab.evolution.replicator import fixed_points
        assert fixed_points(np.array([[-1.0, 0.0], [0.0, 0.0]]))[0.0] == "stable"       # dx < 0 just above 0
        assert fixed_points(np.array([[1.0, 0.0], [0.0, 0.0]]))[0.0] == "unstable"
        assert set(fixed_points(np.ones((2, 2))).values()) == {"neutral"}               # nothing ever moves

    def test_a_one_bit_genome_can_evolve(self):
        from complexity_lab.evolution import GeneticAlgorithm
        ga = GeneticAlgorithm(1, lambda pop: pop.sum(axis=1), pop_size=10, crossover=1.0, seed=0)
        ga.run(3)
        assert ga.pop.shape == (10, 1)

    def test_wator_rejects_a_negative_head_count(self):
        from complexity_lab.agents.predator_prey import Wator
        with pytest.raises(ValueError):
            Wator((10, 10), n_fish=-1, n_sharks=4)


class TestMarketsAndOpinions:
    def test_the_market_and_its_game_draw_different_random_numbers(self):
        from complexity_lab.economics.coupled import MarketWealth
        market = MarketWealth(51, seed=3)
        states = [m.bit_generator.state["state"]["inc"] for m in (market.rng, market.game.rng)]
        assert states[0] != states[1]

    @pytest.mark.parametrize("bad", [dict(mu=3.0), dict(mu=0.0), dict(propaganda=-0.1), dict(propaganda=1.5), dict(target=2.0)])
    def test_settings_that_leave_the_unit_interval_are_refused(self, bad):
        from complexity_lab.geopolitics import DeffuantOpinions
        with pytest.raises(ValueError):
            DeffuantOpinions(10, **bad)

    def test_snapshots_include_the_last_round(self):
        from complexity_lab.geopolitics import DeffuantOpinions
        model = DeffuantOpinions(40, seed=1)
        snaps = model.run(rounds=20, n_pairs=50, record_every=10)
        assert len(snaps) == 2 and np.array_equal(snaps[-1], model.opinions)

    def test_the_gini_history_includes_the_last_round(self):
        from complexity_lab.economics import AssetExchange, gini
        eco = AssetExchange(50, seed=1)
        hist = eco.run(rounds=20, n_transactions=100, record_every=10)
        assert len(hist) == 2 and hist[-1] == pytest.approx(gini(eco.money))


class TestCriticalSystems:
    def test_a_drop_that_topples_nothing_lasts_no_time(self):
        from complexity_lab.criticality import AbelianSandpile
        assert AbelianSandpile(5).drop() == (0, 0, 0)

    def test_a_drop_outside_the_pile_is_refused(self):
        from complexity_lab.criticality import AbelianSandpile
        with pytest.raises(ValueError):
            AbelianSandpile(3).drop((-1, 1))

    def test_an_odd_window_uses_all_its_points(self):
        from complexity_lab.criticality.tipping_points import early_warning_signals
        ews = early_warning_signals(np.arange(5.0), window=3)
        assert ews["variance"][2] == pytest.approx(2 / 3)

    def test_the_time_axis_steps_by_dt(self):
        from complexity_lab.criticality.tipping_points import simulate_drift
        sim = simulate_drift(T=1.0, dt=0.4, noise=0.0)
        assert np.allclose(np.diff(sim["t"]), 0.4)

    def test_a_drift_that_starts_past_the_fold_needs_a_start(self):
        from complexity_lab.criticality.tipping_points import simulate_drift
        with pytest.raises(ValueError):
            simulate_drift(r_start=0.0)
        assert np.isfinite(simulate_drift(r_start=0.0, x0=0.0, T=10)["x"]).all()

    @pytest.mark.parametrize("bad", [dict(p_growth=1.5), dict(f_ignite=-0.1), dict(initial_tree_density=2.0)])
    def test_forest_fire_takes_probabilities_only(self, bad):
        from complexity_lab.criticality import ForestFire
        with pytest.raises(ValueError):
            ForestFire((5, 5), **bad)

    def test_ising_needs_a_positive_temperature(self):
        from complexity_lab.renormalization.ising import IsingModel, onsager_magnetization
        for T in (0.0, -1.0):
            with pytest.raises(ValueError):
                IsingModel(4, T=T)
        with pytest.raises(ValueError):
            onsager_magnetization(-1.0)

    def test_blocking_goes_down_to_one_spin(self):
        from complexity_lab.renormalization.block_spin import rg_flow
        assert len(rg_flow(np.ones((4, 4)), steps=5)) == 3         # 4x4, 2x2, 1x1


class TestNetworksAndEpidemics:
    def test_seeding_twice_counts_everyone_once(self):
        import networkx as nx
        from complexity_lab.networks.epidemics import SIRNetwork
        model = SIRNetwork(nx.path_graph(2), beta=0.0, gamma=1.0, seed=0)
        model.seed_infection(nodes=[0])
        model.step()                                               # node 0 recovers
        model.seed_infection(nodes=[1])
        assert model.final_size == 1.0

    def test_edge_weights_do_not_change_the_exposure(self):
        import networkx as nx
        from complexity_lab.networks.epidemics import SIRNetwork
        g = nx.Graph()
        g.add_edge(0, 1, weight=2.0)
        assert SIRNetwork(g).adj.max() == 1.0

    def test_attachment_refuses_what_it_cannot_finish(self):
        from complexity_lab.networks.graphs import preferential_attachment
        with pytest.raises(ValueError):
            preferential_attachment(6, 3, [(0, 2)])                # two nodes on offer, three wanted
        with pytest.raises(ValueError):
            preferential_attachment(6, 0)

    def test_the_small_world_profile_needs_triangles(self):
        from complexity_lab.networks.graphs import small_world_profile
        with pytest.raises(ValueError):
            small_world_profile([0.1], n=20, k=2, seed=0)

    def test_a_victim_must_be_on_the_grid(self):
        import networkx as nx
        from complexity_lab.networks.grid_cascade import GridCascade
        with pytest.raises(ValueError):
            GridCascade(nx.path_graph(4)).trigger(victim=99)

    def test_the_sweep_refuses_an_unknown_topology(self):
        from complexity_lab.sweeps import sir_final_size_sweep
        with pytest.raises(ValueError):
            sir_final_size_sweep([0.1], [4], n=20, n_trials=1, topology="ring", seed=0)


class TestBlackHoleEdges:
    def test_a_ray_aimed_straight_in_is_captured(self):
        from complexity_lab.relativity.black_hole import deflection_angle, null_ray
        ray = null_ray(20.0, 0.0)
        assert ray.captured and np.isfinite(ray.r).all() and ray.r[-1] == 2.0
        assert deflection_angle(0.0) == np.inf
        assert not null_ray(20.0, np.pi).captured                  # straight out

    def test_looking_down_the_axis_still_shows_the_disk(self):
        from complexity_lab.relativity.black_hole import render_disk
        assert render_disk(24, 24, inclination_deg=0.0, max_steps=400).max() > 0.2

    def test_a_circle_inside_the_isco_is_refused_and_one_near_it_is_measured(self):
        from complexity_lab.relativity.black_hole import timelike_orbit_at
        with pytest.raises(ValueError):
            timelike_orbit_at(4.5)
        exact = 2 * np.pi * (1 / np.sqrt(1 - 6 / 7.0) - 1)
        assert timelike_orbit_at(7.0, e=1e-4).precession_per_orbit == pytest.approx(exact, rel=0.01)

    def test_bad_starts_are_refused(self):
        from complexity_lab.relativity.black_hole import null_ray, plunge_orbit, weak_field_precession_constant
        with pytest.raises(ValueError):
            plunge_orbit(5.4, l_factor=1.2)                        # this one flies off
        with pytest.raises(ValueError):
            null_ray(1.5, 0.3)                                     # inside the horizon
        with pytest.raises(ValueError):
            null_ray(20.0, 0.3, h=0.0)                             # would never end
        with pytest.raises(ValueError, match="bound"):
            weak_field_precession_constant([6.2, 100.0], e=0.3)    # the first one plunges


class TestGamesScalingAndAutomata:
    def test_a_tied_payoff_is_an_exact_tie(self):
        from complexity_lab.games.spatial_pd import COOPERATE, DEFECT, SpatialPrisonersDilemma
        game = SpatialPrisonersDilemma(5, b=4 / 3)
        game.strategy[:] = COOPERATE
        game.strategy[2, 2] = game.strategy[1, 1] = game.strategy[1, 2] = DEFECT
        assert game._payoff()[2, 2] == 6 * (4 / 3) == 8.0          # added up one at a time: 7.999999999999999

    def test_the_lattice_must_hold_eight_different_neighbours(self):
        from complexity_lab.games.spatial_pd import SpatialPrisonersDilemma
        with pytest.raises(ValueError):
            SpatialPrisonersDilemma(2)

    def test_a_flat_line_has_no_r_squared(self):
        from complexity_lab.scaling.power_laws import ccdf_exponent, power_law_fit
        for value in range(2, 40):                 # 6 gave -10.7 and 8 gave -49.7: the mean of equal logs is rounded
            assert np.isnan(power_law_fit([1, 2, 3], [value] * 3)[2])
        with pytest.raises(ValueError):
            ccdf_exponent([100], 1, 10)

    def test_the_survival_fit_reads_its_window_from_the_exact_ends(self):
        """np.logspace turns 12 into 12.000000000000002, and P(X >= 12) then left out every 12."""
        from complexity_lab.scaling.power_laws import ccdf_exponent
        values = np.repeat([12, 40, 300, 2500, 9000], [50, 20, 10, 5, 2])
        assert ccdf_exponent(values, 12, 2500) == pytest.approx(ccdf_exponent(values, 12 - 1e-6, 2500 - 1e-6), rel=1e-6)

    def test_yule_simon_needs_an_item(self):
        from complexity_lab.scaling.yule_simon import yule_simon
        with pytest.raises(ValueError):
            yule_simon(0)

    def test_ant_rules_take_lower_case_and_no_spaces(self):
        from complexity_lab.cellular_automata import LangtonsAnt
        assert LangtonsAnt((5, 5), rules="rl").rules == "RL"
        with pytest.raises(ValueError):
            LangtonsAnt((5, 5), rules="R L")

    def test_a_seed_or_pattern_outside_the_grid_changes_nothing(self):
        from complexity_lab.cellular_automata import ElementaryCA, GameOfLife
        with pytest.raises(ValueError):
            ElementaryCA(30, 11).single_seed(-1)
        life = GameOfLife((4, 4))
        with pytest.raises(ValueError):
            life.add_pattern([(0, 0), (9, 9)])
        assert life.population == 0


class TestPatternEdges:
    def test_a_wall_stops_a_food_disc(self):
        slime = Physarum(n_agents=2, shape=(10, 10), food_sites=[(0, 0)], seed=0)
        assert sorted(slime.food_cells.tolist()) == [0, 1, 10]
        ring = Physarum(n_agents=2, shape=(10, 10), food_sites=[(0, 0)], boundary="torus", seed=0)
        assert sorted(ring.food_cells.tolist()) == [0, 1, 9, 10, 90]

    def test_a_band_does_not_reach_through_a_wall(self):
        slime = Physarum(n_agents=40, shape=(40, 40), food_sites=[], seed=0)
        slime.pos = np.array([(0, c) for c in range(20)] + [(39, c) for c in range(20, 40)], dtype=np.float32)
        slime.shape = (40, 1000)                                   # so that only the row bands count
        assert slime.on_densest_band() == 0.5

    def test_the_band_share_never_passes_one(self):
        assert Physarum(n_agents=1, shape=(1, 1), food_sites=[], boundary="torus", seed=0).on_densest_band() == 1.0

    def test_population_limits_are_checked_at_the_start(self):
        with pytest.raises(ValueError):
            Physarum(n_agents=10, shape=(10, 10), max_agents=5)
        with pytest.raises(ValueError):
            Physarum(n_agents=101, shape=(10, 10))
        assert Physarum(n_agents=40_000, shape=(300, 300), seed=0).n_agents == 40_000    # a fixed population needs no room

    def test_an_empty_field_is_not_trail(self):
        slime = Physarum(n_agents=0, shape=(10, 10), deposit=0.0, seed=0)
        with pytest.raises(ValueError):
            slime.network()
        assert slime.network(threshold=1.0)["cells"] == 0

    def test_snapshots_are_taken_when_asked_for(self):
        from complexity_lab.patterns import trail_history
        history, images = trail_history(0, steps=5, every=5, snapshots=(0, 3, 5), n_agents=5, shape=(12, 12))
        assert set(images) == {0, 3, 5} and [row["t"] for row in history] == [5]
        with pytest.raises(ValueError):
            trail_history(0, steps=5, every=0, n_agents=5, shape=(12, 12))

    def test_the_food_control_runs_every_step_asked_for(self):
        from complexity_lab.patterns.physarum import food_control
        rows = food_control(0, steps=5, every=2, n_agents=5, shape=(12, 12))
        assert [row["t"] for row in rows] == [2, 4, 5]

    def test_dla_refuses_an_empty_crowd(self):
        from complexity_lab.patterns import DLA
        with pytest.raises(ValueError):
            DLA(10, seed=0).grow(1, batch=0)
        with pytest.raises(ValueError):
            DLA(0)

    def test_tube_sites_are_checked_and_added_up(self):
        import networkx as nx
        from complexity_lab.patterns import physarum_flow
        with pytest.raises(ValueError):
            physarum_flow((3, 3), [(0, 3), (2, 2)], steps=1)
        line = nx.path_graph(2)
        one = physarum_flow(line, [0, 1], mu=1.0, steps=1, initial=[1.0]).conductivity[0]
        two = physarum_flow(line, [0, 1, 1], mu=1.0, steps=1, initial=[1.0]).conductivity[0]
        assert (one, two) == (1.0, 1.5)
        assert np.isnan(physarum_flow(line, [0, 1], steps=1).measure()["ratio"])      # no positions, no tree

    def test_twelve_specks_are_twelve_cells(self):
        from complexity_lab.patterns import GrayScott
        soup = GrayScott((4, 4), seed=0)
        soup.seed_specks(12)
        assert int((soup.V > 0).sum()) == 12
