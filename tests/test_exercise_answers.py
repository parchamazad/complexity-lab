"""The numbers quoted in notebooks/17_exercises.ipynb.

Each test is named for the question whose answer it guards. An earlier
version of that notebook said its answers were verified; several were
written from memory and were wrong. They are not memorable facts, they
are outputs, so they are pinned here.
"""

import os
from concurrent.futures import ProcessPoolExecutor

import networkx as nx
import numpy as np
import pytest

from complexity_lab.cellular_automata import ElementaryCA, GameOfLife
from complexity_lab.chaos.logistic_map import superstable_r, feigenbaum_delta, lyapunov_exponent
from complexity_lab.criticality import early_warning_signals, simulate_drift, tip_time
from complexity_lab.evolution import NKLandscape
from complexity_lab.games import SpatialPrisonersDilemma
from complexity_lab.networks import GridCascade, barabasi_albert, erdos_renyi
from complexity_lab.networks.epidemics import final_size_curve, vaccinate, vaccination_experiment
from complexity_lab.relativity import deflection_angle, timelike_orbit, weak_field_precession_constant
from complexity_lab.renormalization import IsingModel, T_c, magnetization_correlation_time
from complexity_lab.scaling import yule_simon


def test_Q1_vertical_blinker_turns_horizontal():
    life = GameOfLife(shape=(11, 11))
    life.add_pattern([(0, 0), (1, 0), (2, 0)], (5, 4))            # (5,4), (6,4), (7,4)
    life.step()
    np.testing.assert_array_equal(np.argwhere(life.grid), [[6, 3], [6, 4], [6, 5]])


def test_Q2_rule_4_settles_at_once_into_static_dots():
    ca = ElementaryCA(rule=4, width=15)
    ca.random_row(seed=0)
    history = ca.evolve(3)
    np.testing.assert_array_equal(history[1], history[2])        # nothing changes after step 1
    isolated = np.diff(np.concatenate([[0], history[2], [0]]))
    assert all(isolated[i] == 1 or isolated[i + 1] == 1 for i in range(15) if history[2][i])  # no adjacent pair


def test_Q3_lyapunov_exponents():
    assert lyapunov_exponent(3.2, n=50_000, transient=2_000) == pytest.approx(-0.92, abs=0.02)
    assert lyapunov_exponent(3.9, n=50_000, transient=2_000) == pytest.approx(0.50, abs=0.02)
    assert np.log(1e6) / 0.50 == pytest.approx(28, abs=1)          # predictability horizon in iterations


def test_Q4_superstable_points_and_their_gap_ratio():
    assert [round(superstable_r(n), 7) for n in (2, 3, 4, 5, 6)] == [
        3.2360680, 3.4985617, 3.5546409, 3.5666674, 3.5692435]   # the fifth is 3.56666738…
    assert np.round(feigenbaum_delta(6), 4).tolist() == [4.7089, 4.6808, 4.6630, 4.6684]


def test_Q5_where_the_epidemic_takes_off():
    graph = erdos_renyi(300, mean_degree=6, seed=1)
    # Near the threshold the mean moves a lot between sets of 40 trials
    # (0.19 against 0.31 at beta = 0.025), so it takes hundreds of trials.
    betas = np.array([0.014, 0.020, 0.030, 0.040])
    sizes = final_size_curve(graph, betas, gamma=0.1, n_seeds=3, n_trials=100, seed=2)
    for measured, expected, tolerance in zip(sizes, (0.038, 0.121, 0.459, 0.714), (0.012, 0.03, 0.05, 0.05)):
        assert measured == pytest.approx(expected, abs=tolerance)


def test_Q6_vaccination_on_a_hub_network():
    graph = barabasi_albert(200, m=3, seed=0)
    kwargs = dict(beta=0.2, gamma=0.1, seed=1)
    # Vaccinated nodes must not be counted as cases: an earlier version of this
    # test pinned 0.975 / 0.975 / 0.71 / 0.43, every one inflated by the doses.
    assert vaccination_experiment(graph, "random", 0.0, n_trials=20, **kwargs) == pytest.approx(0.989, abs=0.01)
    assert vaccination_experiment(graph, "random", 0.15, n_trials=20, **kwargs) == pytest.approx(0.82, abs=0.02)
    assert vaccination_experiment(graph, "targeted", 0.01, n_trials=30, **kwargs) == pytest.approx(0.96, abs=0.02)
    assert vaccination_experiment(graph, "targeted", 0.15, n_trials=20, **kwargs) == pytest.approx(0.48, abs=0.03)
    assert vaccination_experiment(graph, "targeted", 0.30, n_trials=12, **kwargs) == pytest.approx(0.07, abs=0.03)
    pieces = {}
    for share in (0.15, 0.30):                                 # what is left once the doses are given
        rest = graph.copy()
        rest.remove_nodes_from(vaccinate(graph, "targeted", share, seed=1))
        pieces[share] = sorted(map(len, nx.connected_components(rest)), reverse=True)
    assert sum(pieces[0.15]) == 170 and pieces[0.15][0] == 143
    assert sum(pieces[0.30]) == 140 and len(pieces[0.30]) == 65 and pieces[0.30][0] == 17


def test_Q7_deflection_at_b_equal_to_10M():
    assert deflection_angle(10.0) == pytest.approx(0.589, abs=0.002)
    assert deflection_angle(10.0) / 0.4 == pytest.approx(1.47, abs=0.01)   # against Einstein's 4M/b


def test_Q8_precession_on_a_tight_orbit():
    measured = timelike_orbit(30, 0.3, n_orbits=4).precession_per_orbit
    assert measured == pytest.approx(0.742, abs=0.002)
    assert measured / (6 * np.pi / 30) == pytest.approx(1.18, abs=0.01)
    _, c = weak_field_precession_constant([200, 400, 800, 1600, 3200, 6400], e=0.2056)
    assert np.round(100 * (c / (6 * np.pi) - 1), 2).tolist() == [2.31, 1.14, 0.57, 0.28, 0.14, 0.07]


@pytest.mark.parametrize("seed", range(10))
def test_Q9_early_warning_signals(seed):
    sim = simulate_drift(-1.5, 0.5, T=800, noise=0.06, seed=seed)
    t_tip = tip_time(sim)
    branch = sim["x"][sim["t"] < t_tip - 30]
    ews = early_warning_signals(branch, window=len(branch) // 6)
    variance, ar1 = ews["variance"][ews["valid"]], ews["ar1"][ews["valid"]]
    # The tip is the saddle crossing since 2026-12-21, so the branch runs closer to the fold.
    assert 4.7 <= round(variance[-1] / variance[0], 2) <= 9.0
    assert ar1[0] == pytest.approx(0.88, abs=0.04) and ar1[-1] == pytest.approx(0.98, abs=0.01)
    # white noise: nothing rises
    noise = np.random.default_rng(seed).normal(0, 0.06, 4000)
    flat = early_warning_signals(noise, window=600)
    assert abs(flat["variance"][flat["valid"]][-1] / flat["variance"][flat["valid"]][0] - 1) < 0.25
    assert abs(np.nanmean(flat["ar1"][flat["valid"]])) < 0.15


def test_Q10_cascade_sizes_against_spare_capacity():
    graph = barabasi_albert(150, m=2, seed=0)
    share_lost = {a: GridCascade(graph, tolerance=a).trigger(attack="hub") / 150
                  for a in (0.0, 0.2, 0.5, 0.8, 1.2)}
    assert share_lost[0.0] == pytest.approx(0.79, abs=0.02)
    assert share_lost[0.2] == pytest.approx(0.71, abs=0.02)
    assert share_lost[0.5] == pytest.approx(0.50, abs=0.02)
    assert share_lost[0.8] == pytest.approx(0.37, abs=0.02)
    assert share_lost[1.2] == pytest.approx(0.22, abs=0.02)
    random_01 = GridCascade(graph, tolerance=0.1).cascade_sizes(12, attack="random", seed=1).mean() / 150
    random_02 = GridCascade(graph, tolerance=0.2).cascade_sizes(12, attack="random", seed=1).mean() / 150
    assert random_01 == pytest.approx(0.069, abs=0.02)
    assert random_02 == pytest.approx(0.031, abs=0.01)


def test_Q11_cooperation_survives_a_single_defector_in_space():
    game = SpatialPrisonersDilemma(64, b=1.85, seed=3)
    game.seed_single_defector()
    history = game.run(40)
    assert round(history[-1].mean(), 2) == 0.87
    assert (history[-1] == history[-2]).all()              # "the pattern has stopped changing"
    game.seed_single_defector()
    assert game._payoff()[32, 32] == pytest.approx(14.8)   # the lone defector: eight cooperating neighbours
    assert (game.step() == 0).sum() == 9                   # it takes all eight
    edge = game._payoff()
    assert (edge[31, 31], edge[31, 32]) == pytest.approx((9.25, 5.55))   # a corner beats the 8 of an interior cooperator, a side does not
    game.run(39)
    assert game._payoff()[game.strategy == 0].max() == pytest.approx(7.4)


def test_Q12_local_optima_on_NK_landscapes():
    N = 16
    bits = ((np.arange(2**N)[:, None] >> np.arange(N)) & 1).astype(np.int8)

    def fitness(nk, genotypes):
        total = np.zeros(genotypes.shape[0])
        for i in range(N):
            index = np.zeros(genotypes.shape[0], dtype=np.int64)
            for j in range(nk.K + 1):
                index = (index << 1) | genotypes[:, (i + j) % N]
            total += nk.tables[i, index]
        return total / N

    def n_optima(K):
        nk = NKLandscape(N, K, seed=0)
        own, best_neighbour = fitness(nk, bits), np.full(2**N, -1.0)
        for b in range(N):
            flipped = bits.copy()
            flipped[:, b] ^= 1
            best_neighbour = np.maximum(best_neighbour, fitness(nk, flipped))
        return int((own > best_neighbour).sum())

    assert n_optima(0) == 1
    assert n_optima(15) == pytest.approx(2**16 / 17, rel=0.05)       # measured: 3884 against 3855


def test_Q13_kleibers_rule_as_a_calculator():
    mouse, elephant = 70 * 0.02**0.75, 70 * 4000**0.75            # kcal per day
    assert mouse == pytest.approx(3.7, abs=0.1) and elephant == pytest.approx(35_200, abs=100)
    assert elephant / mouse == pytest.approx(9_470, rel=0.01)
    assert 4000 / 0.02 == 200_000


def test_Q14_first_group_dominates_when_few_new_groups_form():
    for p_new, share in ((0.02, 0.795), (0.2, 0.151)):
        shares = [yule_simon(20_000, p_new=p_new, seed=s)[0] / 20_000 for s in range(12)]
        assert np.mean(shares) == pytest.approx(share, abs=0.005)
    assert 1 - 0.02 == 0.98 and 1 - 0.2 == 0.80                   # predicted rank-size slopes


def test_Q15_time_to_forget_the_magnetization():
    assert magnetization_correlation_time(32, T_c, sweeps=20_000) > \
        2.5 * magnetization_correlation_time(16, T_c, sweeps=20_000)
    hot = [magnetization_correlation_time(L, 3.0, sweeps=20_000) for L in (16, 32)]
    assert max(hot) < 3 and hot[1] < 1.5 * hot[0]


def test_Q16_the_numbers_are_the_ones_notebook_16_prints():
    """Q16 quotes the committed output of notebook 16 rather than a library call."""
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "notebooks" / "16_renormalization.ipynb"
    printed = "".join(
        "".join(output.get("text", ""))
        for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]
        for output in cell.get("outputs", [])
    )
    assert " 64 |       0.649    0.599 |    0.595 |" in printed
    assert "aligned 0.630 0.668   random 0.541 0.658" in printed     # single runs scatter as widely as the two starts differ


def _critical_run(job):
    init, seed = job
    model = IsingModel(64, T_c, seed=seed, init=init)
    model.run(30_000)
    return model.time_averaged_magnetization(100, 30)


@pytest.mark.skipif(not os.environ.get("COMPLEXITY_LAB_SLOW"), reason="slow: 48 long runs at T_c (set COMPLEXITY_LAB_SLOW=1)")
def test_Q16_with_twenty_four_seeds_the_two_starts_agree():
    with ProcessPoolExecutor() as pool:
        aligned, mixed = (np.array(list(pool.map(_critical_run, [(init, s) for s in range(24)]))) for init in ("up", "random"))
    error = [runs.std(ddof=1) / np.sqrt(24) for runs in (aligned, mixed)]
    assert [round(runs.mean(), 3) for runs in (aligned, mixed)] == [0.591, 0.584] and [round(e, 3) for e in error] == [0.010, 0.015]
    assert abs(aligned.mean() - mixed.mean()) < np.hypot(*error)                      # one standard error of the difference
    assert all(abs(runs.mean() - 64 ** -0.125) < e for runs, e in zip((aligned, mixed), error))
