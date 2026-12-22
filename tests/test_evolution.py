"""Tests for the evolution package: replicator, NK landscapes, GA + IPD."""

import numpy as np
import pytest

from complexity_lab.evolution import (
    GAMES,
    GeneticAlgorithm,
    NKLandscape,
    ReplicatorDynamics,
    fixed_points,
    ipd_match,
)


class TestReplicator:
    def test_pd_converges_to_defection_from_almost_anywhere(self):
        rd = ReplicatorDynamics("prisoners_dilemma")
        _, x = rd.trajectory(0.99, t_max=30)
        assert x[-1] < 0.02

    def test_hawk_dove_has_stable_mixed_equilibrium(self):
        rd = ReplicatorDynamics("hawk_dove")
        _, up = rd.trajectory(0.9, t_max=60)
        _, down = rd.trajectory(0.1, t_max=60)
        assert up[-1] == pytest.approx(0.5, abs=0.02)   # x* = V/C = 2/4
        assert down[-1] == pytest.approx(0.5, abs=0.02)

    def test_stag_hunt_is_bistable(self):
        rd = ReplicatorDynamics("stag_hunt")
        _, hi = rd.trajectory(0.6, t_max=40)
        _, lo = rd.trajectory(0.4, t_max=40)
        assert hi[-1] > 0.99
        assert lo[-1] < 0.01

    def test_fixed_points_labels(self):
        fp = fixed_points("hawk_dove")
        assert fp[0.5] == "stable" and fp[0.0] == "unstable" and fp[1.0] == "unstable"
        fp_pd = fixed_points("prisoners_dilemma")
        assert fp_pd[0.0] == "stable" and fp_pd[1.0] == "unstable"
        fp_sh = fixed_points("stag_hunt")
        assert fp_sh[0.5] == "unstable"

    def test_trajectory_stays_in_unit_interval(self):
        rd = ReplicatorDynamics("stag_hunt")
        _, x = rd.trajectory(0.5, t_max=20)
        assert ((x >= 0) & (x <= 1)).all()


class TestNKLandscape:
    def test_fitness_range(self):
        nk = NKLandscape(12, 4, seed=0)
        for _ in range(50):
            assert 0.0 <= nk.fitness(nk.random_genotype()) < 1.0

    def test_flat_landscape_has_single_peak(self):
        # K = 0: contributions are independent, the greedy walk always
        # reaches the unique global optimum.
        nk = NKLandscape(10, 0, seed=1)
        seen = set()
        for _ in range(20):
            peak, _ = nk.greedy_walk()
            seen.add(nk.fitness(peak))
        assert len(seen) == 1

    def test_ruggedness_grows_with_K(self):
        smooth = NKLandscape(14, 0, seed=2).autocorrelation(300)
        rough = NKLandscape(14, 13, seed=2).autocorrelation(300)
        assert smooth > 0.8
        assert rough < 0.4
        assert smooth > rough

    def test_greedy_walk_reaches_local_optimum(self):
        nk = NKLandscape(16, 4, seed=3)
        peak, _ = nk.greedy_walk()
        neighbours = nk.fitness_population(nk.one_bit_neighbours(peak))
        assert neighbours.max() <= nk.fitness(peak) + 1e-12

    def test_bad_K_raises(self):
        with pytest.raises(ValueError):
            NKLandscape(10, 10)


class TestGeneticAlgorithm:
    def test_ties_for_the_elite_do_not_depend_on_the_processor(self):
        """Regression (2026-12-22). numpy's default sort leaves equal scores in an order that differs
        between processors, so the same seed bred different populations. Ties go to the later genome."""
        for pop_size in (30, 100, 600):
            ga = GeneticAlgorithm(12, lambda pop: pop[:, 0].astype(float), pop_size=pop_size, elitism=8, seed=0)
            before = ga.pop.copy()
            ga.step()
            latest = np.flatnonzero(before[:, 0])[::-1][:8]          # the eight last of the many best
            assert np.array_equal(ga.pop[:8], before[latest])

    def test_elitism_makes_best_monotone(self):
        ga = GeneticAlgorithm(20, lambda pop: pop.sum(axis=1) ** 1.5,
                              pop_size=40, elitism=2, seed=0)
        hist = ga.run(30)
        assert (np.diff(hist[:, 0]) >= -1e-12).all()

    def test_solves_ones_max(self):
        ga = GeneticAlgorithm(24, lambda pop: pop.sum(axis=1), pop_size=50, seed=1)
        ga.run(40)
        genome, fit = ga.best()
        assert fit == 24 and genome.sum() == 24

    def test_ipd_match_payoffs(self):
        all_c = np.array([1, 1, 1, 1, 1], np.int8)
        all_d = np.array([0, 0, 0, 0, 0], np.int8)
        a, b = ipd_match(all_c, all_d, rounds=50)
        assert a == 0.0 and b == 50 * 5.0
        a, b = ipd_match(all_c, all_c, rounds=50)
        assert a == b == 50 * 3.0

    def test_ipd_match_player_b_answers_the_right_history(self):
        """Regression. move_a was updated before player b's response was
        looked up, so b answered a history that never happened. Tit-for-Tat
        and Suspicious-TFT locked into mutual defection at about 1 point a
        round each instead of alternating sucker and temptation."""
        from complexity_lab.evolution import BENCHMARK_POOL

        tft, stft = BENCHMARK_POOL["tit_for_tat"], BENCHMARK_POOL["suspicious_tft"]
        assert ipd_match(tft, stft, rounds=100) == (250.0, 250.0)
        assert ipd_match(tft, BENCHMARK_POOL["all_d"], rounds=100) == (99.0, 104.0)

    def test_ipd_match_is_a_mirror_image_when_the_players_are_swapped(self):
        rng = np.random.default_rng(0)
        for _ in range(500):
            a, b = rng.integers(0, 2, 5).astype(np.int8), rng.integers(0, 2, 5).astype(np.int8)
            x, y = ipd_match(a, b, rounds=60), ipd_match(b, a, rounds=60)
            assert x[0] == y[1] and x[1] == y[0]

    def test_ipd_noise_is_seen_by_both_players(self):
        """Regression. The next moves were looked up from the intended moves,
        so an implementation error changed one payoff and no state. Two
        Tit-for-Tats that see each other's errors echo them back and forth."""
        from complexity_lab.evolution import BENCHMARK_POOL

        tft = BENCHMARK_POOL["tit_for_tat"]
        noisy = [ipd_match(tft, tft, rounds=2000, noise=0.01, rng=np.random.default_rng(s))[0] / 2000
                 for s in range(5)]
        assert max(noisy) < 2.9
        assert ipd_match(tft, tft, rounds=2000)[0] == 2000 * 3.0

    def test_tit_for_tat_is_the_best_of_all_32_memory_1_strategies(self):
        from complexity_lab.evolution import BENCHMARK_POOL, score_against_pool

        every = ((np.arange(32)[:, None] >> np.arange(4, -1, -1)) & 1).astype(np.int8)
        scores = np.array([score_against_pool(s) for s in every])
        assert every[int(scores.argmax())].tolist() == BENCHMARK_POOL["tit_for_tat"].tolist()
        assert scores.max() == pytest.approx(2.498, abs=0.001)
        assert scores.mean() == pytest.approx(2.006, abs=0.001)

    def test_evolved_population_outplays_random(self):
        """Evolution discovers reciprocation: GA-evolved strategies beat
        random ones when scored against the fixed benchmark ecology
        (where TFT rewards reciprocation and starves exploitation)."""
        from complexity_lab.evolution import score_against_pool

        rng = np.random.default_rng(7)
        baseline = np.mean([score_against_pool((rng.random(5) < 0.5).astype(np.uint8))
                            for _ in range(30)])

        ga = GeneticAlgorithm(5, lambda pop: np.array(
            [score_against_pool(s) for s in pop]), pop_size=24, mutation=0.02, seed=5)
        ga.run(30)
        evolved = np.mean([score_against_pool(s) for s in ga.pop])
        assert evolved > baseline + 0.3


    def test_uncorrelated_landscape_has_about_one_local_optimum_per_genotype_class(self):
        """Regression: an exercise answer claimed that at K = N-1 *every*
        genotype is a local optimum. Kauffman-Levin: the fraction is
        1/(N+1). Exhaustive check on all 2^12 genotypes.
        """
        N = 12
        nk = NKLandscape(N, N - 1, seed=0)
        bits = ((np.arange(2**N)[:, None] >> np.arange(N)) & 1).astype(np.int8)
        fits = nk.fitness_population(bits)
        best_neighbour = np.full(2**N, -1.0)
        for b in range(N):
            flipped = bits.copy()
            flipped[:, b] ^= 1
            best_neighbour = np.maximum(best_neighbour, nk.fitness_population(flipped))
        fraction = float((fits > best_neighbour).mean())
        assert fraction == pytest.approx(1 / (N + 1), rel=0.15)

    def test_greedy_walks_on_a_mildly_rugged_landscape_end_in_many_places(self):
        nk = NKLandscape(20, 4, seed=0)
        endpoints = {nk.fitness(peak) for peak, _ in (nk.greedy_walk() for _ in range(200))}
        assert len(endpoints) > 80            # measured: 119 distinct endpoints


class TestNKLandscapePopulationEvaluation:
    def test_fitness_population_is_bit_identical_to_single_fitness(self):
        import time

        rng = np.random.default_rng(0)
        for N, K in ((16, 0), (16, 5), (16, 15), (12, 3), (20, 19), (130, 4)):
            nk = NKLandscape(N, K, seed=0)
            pop = rng.integers(0, 2, size=(300, N)).astype(np.int8)
            np.testing.assert_array_equal(nk.fitness_population(pop), np.array([nk.fitness(g) for g in pop]))
        # vectorised so that a whole 16-bit landscape can be enumerated (a per-genotype loop took 1.3 s)
        bits = ((np.arange(2 ** 16)[:, None] >> np.arange(16)) & 1).astype(np.int8)
        started = time.perf_counter()
        NKLandscape(16, 5, seed=0).fitness_population(bits)
        assert time.perf_counter() - started < 0.5

    def test_fitness_population_rejects_the_wrong_width(self):
        with pytest.raises(ValueError):
            NKLandscape(16, 5, seed=0).fitness_population(np.zeros((3, 15), np.int8))

    def test_fitness_population_does_not_depend_on_row_order(self):
        nk = NKLandscape(10, 3, seed=1)
        pop = np.random.default_rng(2).integers(0, 2, size=(5, 10)).astype(np.int8)
        np.testing.assert_array_equal(nk.fitness_population(pop), nk.fitness_population(pop[::-1])[::-1])


def test_noise_is_tit_for_tats_weak_spot():
    """genetic_algorithm.ipd_match docstring: two TFTs earn 3.0 a round without noise and
    about 2.3 with 5 % noise, the echo of retaliation (Molander 1985). It used to say noise
    made TFT robust."""
    from complexity_lab.evolution.genetic_algorithm import ipd_match
    tft = np.array([1, 1, 0, 1, 0])
    assert ipd_match(tft, tft, rounds=100)[0] / 100 == 3.0
    rng = np.random.default_rng(0)
    noisy = np.mean([ipd_match(tft, tft, rounds=1000, noise=0.05, rng=rng)[0] / 1000 for _ in range(20)])
    assert 2.2 < noisy < 2.4
