"""Numbers quoted in the notebooks.

Each test is named for the notebook whose prose depends on it. Most of
these claims were written into the notebooks before anything had measured
them, and several turned out to be false (a "power law" that was a curved
rank plot, a Gini of "0.5" that was 0.47 in the one run shown, epidemics
that "sweep" a hub network when the figure showed 14 %). The tests pin what
the cells print now.

Where a notebook's own cell is slow, the test repeats the computation on a
smaller problem and pins the smaller numbers. The behaviour is guarded
either way; only the suite's running time changes.

Some models are chaotic in floating point (boids, the double pendulum). The
last digit of a sine differs between processors, and such a run grows that
into a different ending, so its numbers are tested as ranges that hold over
many seeds and nudged starts, never as one run's digits.
"""

import numpy as np
import pytest

# --------------------------------------------------------------------- 02


def test_02_lorenz_twins_part_near_t_22():
    from complexity_lab.chaos.lorenz import integrate

    t, a = integrate((1.0, 1.0, 1.0), t_max=35.0, dt=0.005)
    _, b = integrate((1.0, 1.0, 1.0) + np.array([1e-5, 0, 0]), t_max=35.0, dt=0.005)
    gap = np.sqrt(((a - b) ** 2).sum(axis=1))
    radius = np.sqrt(((a - a.mean(axis=0)) ** 2).sum(axis=1)).mean()
    parting = t[np.flatnonzero(gap > 0.1 * radius)[0]]
    assert parting == pytest.approx(21.6, abs=1.0)       # the old title said 12
    assert radius == pytest.approx(12.3, abs=0.2)
    assert gap.max() == pytest.approx(42.0, abs=1.5)


# --------------------------------------------------------------------- 03


def test_03_boids_spacing_settles_after_about_step_500():
    from complexity_lab.agents.boids import Boids

    late = []
    for seed in (7, 8, 9):                                # 7 is the notebook's flock
        flock = Boids(n_boids=150, size=100, seed=seed)
        spacing = []
        for _ in range(600):
            flock.step()
            spacing.append(flock.mean_nearest_neighbour_distance())
        spacing = np.array(spacing)
        assert spacing[:100].mean() > 3.5                 # loose at first
        assert spacing[500:].std() < 0.2                  # and flat at the end
        late.append(spacing[500:].mean())
    # They settle a little under half the separation radius of 4: 1.82 on average over 100 seeds,
    # from 1.45 to 2.13. One seed is no guide: moving one boid of seed 7 by a trillionth gives
    # anything from 1.56 to 2.04, and GitHub's machines printed 1.86 where this one printed 1.62.
    # (0.4 while the separation rule had its sign inverted.)
    assert 1.3 < min(late) and max(late) < 2.3


# --------------------------------------------------------------------- 04


def test_04_hub_network_carries_outbreaks_below_the_classic_threshold():
    from complexity_lab.networks import barabasi_albert, erdos_renyi
    from complexity_lab.networks.epidemics import final_size_curve

    er = erdos_renyi(400, mean_degree=6, seed=10)
    ba = barabasi_albert(400, m=3, seed=10)
    # the notebook's own grid: the trial seeds depend on the whole list
    betas = np.round(np.concatenate([np.linspace(0.008, 0.02, 7), np.linspace(0.03, 0.12, 10)]), 4)
    s_er = final_size_curve(er, betas, gamma=0.1, n_seeds=3, n_trials=40, seed=1)
    s_ba = final_size_curve(ba, betas, gamma=0.1, n_seeds=3, n_trials=40, seed=2)
    assert s_er[[0, 2, 4]] == pytest.approx([0.015, 0.024, 0.040], abs=0.005)   # beta = 0.008, 0.012, 0.016
    assert s_ba[[0, 2, 4]] == pytest.approx([0.017, 0.063, 0.141], abs=0.005)
    assert s_ba[4] > 2.5 * s_er[4]
    assert s_ba[0] < 0.03                                  # deep below the line they are close


def test_04_vaccination_on_hubs_and_on_a_flat_network():
    from complexity_lab.networks import barabasi_albert, erdos_renyi
    from complexity_lab.networks.epidemics import vaccination_experiment

    hub = barabasi_albert(400, m=3, seed=8)
    flat = erdos_renyi(400, mean_degree=6, seed=8)
    kw = dict(beta=0.15, gamma=0.1, n_trials=8, seed=100)
    assert vaccination_experiment(hub, "targeted", 0.20, **kw) == pytest.approx(0.04, abs=0.02)
    assert vaccination_experiment(hub, "acquaintance", 0.35, **kw) == pytest.approx(0.09, abs=0.03)
    assert vaccination_experiment(hub, "random", 0.50, **kw) == pytest.approx(0.38, abs=0.05)
    for strategy, expected in (("random", 0.65), ("acquaintance", 0.63), ("targeted", 0.51)):
        assert vaccination_experiment(flat, strategy, 0.30, **kw) == pytest.approx(expected, abs=0.03)
    assert vaccination_experiment(flat, "targeted", 0.50, **kw) == pytest.approx(0.07, abs=0.03)


# --------------------------------------------------------------------- 06


def test_06_policy_plane_tax_matters_with_or_without_advantage():
    from complexity_lab.sweeps import wealth_gini_sweep

    advs = np.array([0.0, 0.2, 0.4, 0.6, 0.8])
    taxes = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
    gini = wealth_gini_sweep(advs, taxes, n_agents=250, rounds=25, n_transactions=2500, seed=11)
    # The prose once said tax "barely matters" without advantage. It drives
    # the bottom row from 0.48 down to 0.03.
    np.testing.assert_allclose(gini[0], [0.476, 0.271, 0.151, 0.069, 0.032], atol=0.005)
    np.testing.assert_allclose(gini[:, 0], [0.476, 0.528, 0.539, 0.615, 0.664], atol=0.005)
    assert 0.03 < gini[:, -1].min() and gini[:, -1].max() < 0.14


def test_06_opinion_map_tolerance_does_not_absorb_two_sided_media():
    from complexity_lab.sweeps import opinion_spread_sweep

    epsilons = np.array([0.2, 0.35, 0.5, 0.7, 0.95])
    props = np.array([0.0, 0.01, 0.02, 0.04])
    spread = opinion_spread_sweep(epsilons, props, n_agents=250, rounds=30, seed=12)
    assert spread[0, 0] == pytest.approx(0.225, abs=0.01)        # low tolerance fragments on its own
    np.testing.assert_allclose(spread[1:, 0], 0.0, atol=1e-6)     # the rest reach consensus
    # with propaganda on, the spread is set by its strength, not by tolerance
    for column, level in ((1, 0.14), (2, 0.23), (3, 0.346)):
        assert np.ptp(spread[1:, column]) < 0.03
        assert spread[1:, column].mean() == pytest.approx(level, abs=0.02)


# --------------------------------------------------------------------- 07


def test_07_sandpile_sizes_are_broad_but_not_a_straight_line():
    from complexity_lab.criticality import AbelianSandpile

    pile = AbelianSandpile(51)
    pile.drop_n(4000)
    sizes = np.array(pile.avalanche_sizes)
    sizes = sizes[sizes > 0]
    assert len(sizes) == 1000 and sizes.max() == 10936
    assert np.mean(sizes == 1) == pytest.approx(0.49, abs=0.005)
    assert np.median(sizes) == 6 and np.round(np.percentile(sizes, 90)) == 592
    edges = np.logspace(0, np.log10(sizes.max()), 14)
    edges[-1] = sizes.max()
    hist, _ = np.histogram(sizes, bins=edges)
    assert hist.sum() == 1000                         # rounding used to leave the largest out
    centres = np.sqrt(edges[:-1] * edges[1:])
    keep = hist > 0
    assert round(np.polyfit(np.log10(centres[keep]), np.log10(hist[keep]), 1)[0], 2) == -0.32
    r2 = np.corrcoef(np.log10(centres[keep]), np.log10(hist[keep]))[0, 1] ** 2
    assert r2 == pytest.approx(0.85, abs=0.01)        # a line, but not a good one


def test_07_forest_fire_counts_trees_burned_per_step():
    from complexity_lab.criticality import ForestFire

    ff = ForestFire((60, 60), p_growth=0.05, f_ignite=1e-3, seed=5)
    for _ in range(1200):
        ff.step()
    burned = np.array(ff.run(1200))
    assert len(burned) == 1200                          # something burns every step
    assert burned.min() == 61 and burned.max() == 222 and np.median(burned) == 125
    assert ff.counts()[1] == 923
    # run() returns per-step totals over the whole forest, not sizes of
    # individual fires; the notebook says so and makes no power-law claim.


# --------------------------------------------------------------------- 08


def test_08_kuramoto_coherence_is_a_ramp_not_a_jump():
    from complexity_lab.networks import watts_strogatz
    from complexity_lab.synchronization import Kuramoto

    net = watts_strogatz(120, k=6, p=0.1, seed=5)
    Ks = np.linspace(0.5, 8.0, 12)
    late = {k: np.array([np.mean(Kuramoto(net, K=Ks[k], seed=seed).run(40.0)[200:]) for seed in range(10)])
            for k in (0, 2, 5, 6, 11)}
    means = [round(float(late[k].mean()), 2) for k in (0, 2, 5, 11)]
    np.testing.assert_allclose(means, [0.10, 0.26, 0.60, 0.86], atol=0.011)      # K = 0.5, 1.86, 3.91, 8
    assert late[6].min() == pytest.approx(0.30, abs=0.01) and late[6].max() == pytest.approx(0.90, abs=0.01)   # 4.59
    chance = np.abs(np.exp(2j * np.pi * np.random.default_rng(0).random((4000, 120))).mean(axis=1)).mean()
    assert chance == pytest.approx(0.08, abs=0.005)                              # 120 unrelated phases


def test_08_where_cooperation_survives_depends_on_how_the_fight_starts():
    from complexity_lab.games import SpatialPrisonersDilemma

    def one_defector(b):
        game = SpatialPrisonersDilemma(50, b=b, seed=0)
        game.seed_single_defector()
        game.run(60)
        return round(float(game.cooperation_fraction), 2)

    assert [one_defector(b) for b in (1.5, 1.7, 1.8, 1.9, 2.0)] == [1.0, 0.03, 0.83, 0.83, 0.03]

    def most_defectors(b):
        game = SpatialPrisonersDilemma(50, b=b, seed=0)
        game.seed_single_defector()
        return max(int((game.step() == 0).sum()) for _ in range(60)), int((game.strategy == 0).sum())

    assert most_defectors(1.0)[1] == 0                                     # eliminated
    assert all(1 <= most_defectors(b)[1] <= most_defectors(b)[0] <= 9 for b in (1.1, 1.2, 1.3, 1.4, 1.5))

    def even_mix(b, seed):
        game = SpatialPrisonersDilemma(50, b=b, seed=seed)
        game.randomize(0.5)
        game.run(60)
        return round(float(game.cooperation_fraction), 2)

    assert even_mix(1.7, 0) == 0.0                      # extinct from 1.7 upward
    assert sorted(even_mix(1.6, seed) for seed in range(6)) == [0.0, 0.0, 0.0, 0.45, 0.52, 0.75]


# --------------------------------------------------------------------- 09


def test_09_gray_scott_gallery_from_discs():
    """The notebook's gallery: one protocol (30 discs, 8,000 steps, default
    constants, which are the standard ones and the web app's) and four looks."""
    from complexity_lab.patterns import GrayScott

    def share(f, k):
        gs = GrayScott((120, 120), f=f, k=k, seed=9)
        gs.seed_blobs(30)
        gs.run(8_000)
        return float((gs.V > 0.2).mean())

    assert (GrayScott((8, 8)).Du, GrayScott((8, 8)).Dv) == (1.0, 0.5)        # = the web app's constants
    assert share(0.014, 0.051) == pytest.approx(0.14, abs=0.01)               # isolated spots
    assert share(0.058, 0.065) == pytest.approx(0.32, abs=0.01)               # parallel stripes
    assert share(0.037, 0.060) == pytest.approx(0.45, abs=0.01)               # labyrinth
    assert share(0.062, 0.061) == pytest.approx(0.71, abs=0.01)               # holes


def test_09_ant_delivery_rate_is_steady():
    from complexity_lab.patterns import AntTrails

    colony = AntTrails(shape=(50, 50), n_ants=120, seed=8)
    colony.run(1500)
    history = [colony.food_delivered]
    for _ in range(1500):
        colony.step()
        history.append(colony.food_delivered)
    history = np.array(history)
    rates = [(history[b] - history[a]) / (b - a) for a, b in ((0, 500), (500, 1000), (1000, 1500))]
    assert rates == pytest.approx([0.13, 0.15, 0.13], abs=0.01)     # not "compounding"
    assert sorted(colony.food_remaining.values()) == [108, 261]


def test_schelling_cities_settle_up_to_three_quarters_and_never_above():
    """Notebook 03's dial and notebook 06's map, run on past their 50 and 30 rounds."""
    from complexity_lab.agents import Schelling

    def rounds_to_settle(limit, shape, threshold, seed, empty=0.15):
        city = Schelling(shape=shape, empty_fraction=empty, threshold=threshold, seed=seed)
        for n in range(limit):
            if city.step() == 0:
                return n, city.segregation_index()
        return None, city.segregation_index()

    dial = {t: rounds_to_settle(400, (44, 44), t, 11) for t in (0.6, 0.65, 0.7, 0.75)}
    assert [n for n, _ in dial.values()] == [67, 53, 195, 252]
    assert min(index for _, index in dial.values()) > 0.96                 # almost perfectly divided
    for threshold in (0.8, 0.9):
        n, index = rounds_to_settle(400, (44, 44), threshold, 11)
        assert n is None and 0.48 < index < 0.54                           # (3,000 rounds when the text was written)
    for empty in (0.3, 0.1):                                               # the map's 40 x 40 cities
        n, index = rounds_to_settle(400, (40, 40), 0.75, 0, empty)
        assert 90 < n < 290 and index > 0.9965
    assert rounds_to_settle(400, (40, 40), 0.85, 0, 0.1)[0] is None


def test_06_the_four_maps_say_what_the_prose_says():
    """Notebook 06's heatmaps, the same sweeps and seeds. Matrices are [x, y]: x along the axis."""
    from complexity_lab.sweeps import (boids_order_sweep, life_rule_sweep,
                                       schelling_segregation_sweep, sir_final_size_sweep)

    sch = schelling_segregation_sweep(np.arange(0.15, 0.86, 0.1), np.array([0.70, 0.80, 0.90, 0.97]),
                                      L=40, rounds=30, seed=1).round(2)
    assert 0.53 <= sch[0].min() and sch[0].max() <= 0.57                   # threshold 0.15
    assert 0.92 <= sch[4:6, :3].min() and sch[4:6].max() <= 0.99           # 0.55-0.65, up to 90 % full
    assert sch[5, 3] == 0.85                                               # the fullest city at 0.65
    assert 0.57 <= sch[6].min() and sch[6].max() <= 0.72                   # 0.75: cut off by the 30 rounds
    assert 0.50 <= sch[7].min() and sch[7].max() <= 0.51                   # 0.85: mixed for good

    boids = boids_order_sweep(np.arange(0.2, 2.81, 0.4), np.arange(0.1, 1.61, 0.3),
                              n_boids=100, steps=150, seed=2).round(2)
    assert boids.min() < 0.5 and boids.max() > 0.9                         # (0.36, 0.96) here, (0.35, 0.96) on GitHub

    betas = np.linspace(0.01, 0.12, 9)
    sir = sir_final_size_sweep(betas, np.array([2.0, 3.0, 4.0, 6.0, 9.0]), n=250, n_trials=4, seed=3)
    assert betas[5] < 0.08 and sir[:6, 0].max() <= 0.14                    # <k> = 2 comes late
    assert sir[3, 2] > 0.2 and sir[2, 3] > 0.7 and sir[1, 4] > 0.3         # <k> = 4, 6, 9: near the line
    for j, k in enumerate((2.0, 3.0, 4.0, 6.0, 9.0)):                      # Newman's onset, T<k> = 1
        onset = 0.1 / (k - 1 + 0.1)
        i = int((betas < onset).sum())
        assert sir[i - 1, j] <= 0.13 and sir[i + 1, j] >= 0.2               # quiet below it, an outbreak two steps above

    life = life_rule_sweep(np.array([2, 3, 4]), np.array([1, 2, 3, 4]), L=40, steps=100, seed=4).round(2)
    assert 0.22 <= life[0].min() and life[0].max() <= 0.27                 # B2
    assert life[1:].max() <= 0.04                                          # B3, B4


def test_06_tau_lands_within_three_percent_at_every_size():
    """Notebook 06: τ from clusters counted on a torus, the notebook's four lattices and windows."""
    from complexity_lab.criticality import TAU_2D, critical_cluster_exponent

    cases = [(50, 8, 150, 800), (100, 10, 600, 400), (200, 12, 2500, 250), (400, 15, 10_000, 50)]
    off = [round(100 * (critical_cluster_exponent(L, lo, hi, n, seed=10_000) / TAU_2D - 1), 1)
           for L, lo, hi, n in cases]
    assert off == [-1.8, -1.6, -2.9, 0.8]


def test_09_jones_s_rules_link_the_food_sites_on_the_notebook_s_seed():
    """Notebook 09's first table: seed 4 in the 200 x 200 box under the defaults. All ten pairs
    of food sites stay joined while the trail shortens from 7.7 to 2.4 times the minimum
    spanning tree. (The twenty-seed surveys behind the section's other numbers are in
    tests/test_physarum.py, behind COMPLEXITY_LAB_SLOW.)"""
    from complexity_lab.patterns import Physarum
    from complexity_lab.patterns.physarum import minimum_spanning_tree

    slime = Physarum(2000, (200, 200), seed=4)
    seen = {}
    for t in (250, 1000, 3000, 6000):
        slime.run(t - slime.time)
        net = slime.network()
        seen[t] = (net["joined"], net["pairs"], round(net["ratio"], 2), net["cells"])
    # The ratios fell with the 2026-12-21 skeleton fix: a corner counts two steps, not 1 + √2.
    assert seen == {250: (10, 10, 7.72, 11052), 1000: (10, 10, 5.28, 8772),
                    3000: (10, 10, 3.20, 5687), 6000: (10, 10, 2.44, 4941)}
    assert minimum_spanning_tree(slime.food_sites) == [(0, 2), (0, 1), (1, 3), (1, 4)]      # the dashed lines


def test_09_the_lab_s_first_rules_join_nothing_on_the_same_seed():
    """The foil: ``OLD_RULES``, the app until 2026-12, and the library's first update and boundary."""
    from complexity_lab.patterns.physarum import OLD_RULES, old_food_sites, trail_history

    colony = dict(n_agents=6000, shape=(200, 200), food_sites=old_food_sites((200, 200)), **OLD_RULES)
    history, _ = trail_history(4, steps=6000, every=1000, **colony)               # the app until 2026-12
    assert [row["linked"] for row in history] == [0.0] * 6
    assert [(row["trail_cells"], row["trails"]) for row in history if row["t"] in (1000, 3000, 6000)] == [(2718, 4), (1604, 1), (1600, 1)]
    assert history[-1]["on_densest_band"] == 1.0 and history[-1]["near_food"] == 0.0

    history, images = trail_history(4, steps=3000, every=250, snapshots=(250, 1000, 3000),
                                    update="parallel", boundary="torus", **colony)         # the library before
    at = {row["t"]: (row["trail_cells"], row["trails"]) for row in history}
    assert [at[t] for t in (250, 1000, 3000)] == [(5557, 7), (3369, 2), (3069, 3)]
    assert history[-1]["on_densest_band"] == pytest.approx(0.28, abs=0.01)     # not one line
    assert history[-1]["near_food"] == 0.0 and history[-1]["linked"] == 0.0
    assert list(images) == [250, 1000, 3000] and all(image.shape == (200, 200) for image in images.values())


# --------------------------------------------------------------------- 10


def test_10_pendulum_energy_drift_stays_under_two_parts_in_ten_million():
    from complexity_lab.chaos.double_pendulum import energy, integrate

    _, traj = integrate((1.8, 0.0, -1.9, 0.5), t_max=30, dt=0.001)
    total = energy(traj)
    assert total[0] == pytest.approx(7.754, abs=0.001)
    # not "1e-12". 5.3e-8 at 30 s here; starts nudged in the last digits give 5.3e-8 to 6.5e-8,
    # and up to 9.8e-8 on the way, so the notebook states a bound and not a figure.
    assert 1e-9 < abs(total - total[0]).max() < 2e-7


# --------------------------------------------------------------------- 12


def test_12_advantage_empties_the_bottom_and_builds_no_oligarchy():
    from complexity_lab.economics import AssetExchange, gini

    fair = AssetExchange(n_agents=600, seed=7)
    fair.run(50, 4000)
    biased = AssetExchange(n_agents=600, seed=7)
    biased.run(50, 4000, advantage=0.6)
    taxed = AssetExchange(n_agents=600, seed=7)
    taxed.run(50, 4000, advantage=0.6, tax_rate=0.20)
    money = np.sort(biased.money)
    assert int(np.sum(money == 0)) == 96                 # 16 % own nothing
    assert gini(money) == pytest.approx(0.60, abs=0.01)
    assert biased.top_share(0.01) == pytest.approx(0.07, abs=0.005)
    assert fair.top_share(0.01) == pytest.approx(0.05, abs=0.005)     # the elite barely moves
    assert gini(fair.money) == pytest.approx(0.47, abs=0.01)          # 0.47 in this run,
    assert gini(taxed.money) == pytest.approx(0.33, abs=0.01) and (taxed.money > 0).all()


def test_12_wealth_tail_is_not_one_power_law():
    """Checked over four sample sizes. For fair exchange an exponential fits
    better in both windows, every time. With advantage the two fits are
    within a hundredth of each other and which one leads changes from sample
    to sample. What never changes is that the fitted power-law exponent falls
    to about half in the narrower window, which no single power law does."""
    from complexity_lab.economics import AssetExchange

    def pooled(advantage):
        out = []
        for s in range(10):
            eco = AssetExchange(500, seed=100 + s)
            eco.run(40, 2000, advantage=advantage)
            out.append(eco.money)
        return np.sort(np.concatenate(out))

    def fit(w, lo_p, hi_p):
        above = 1 - np.arange(1, w.size + 1) / w.size
        lo, hi = np.percentile(w, [lo_p, hi_p])
        m = (w >= lo) & (w <= hi)
        lx, ly = np.log(w[m]), np.log(above[m])
        return (np.polyfit(lx, ly, 1)[0],
                np.corrcoef(lx, ly)[0, 1] ** 2, np.corrcoef(w[m], ly)[0, 1] ** 2)

    for advantage in (0.0, 0.6):
        w = pooled(advantage)
        wide, narrow = fit(w, 90, 99), fit(w, 99, 99.9)
        assert 0.4 < wide[0] / narrow[0] < 0.75        # the "exponent" roughly halves
        if advantage == 0.0:
            assert wide[2] > wide[1] and narrow[2] > narrow[1]     # exponential: both windows
        else:
            assert abs(wide[2] - wide[1]) < 0.012                   # too close to call


def test_12_two_sided_media_splits_opinion_at_every_tolerance():
    from complexity_lab.geopolitics import DeffuantOpinions

    def clusters(epsilon, seed, **media):
        model = DeffuantOpinions(400, mu=0.3, epsilon=epsilon, seed=seed, **media)
        model.run(rounds=50, n_pairs=3000)
        return model.n_clusters()

    for seed in range(3):
        for epsilon in (0.15, 0.25, 0.4, 0.6, 0.8, 1.0):
            assert clusters(epsilon, seed, propaganda=0.02, two_sided=True) >= 2, (epsilon, seed)
        assert clusters(0.15, seed) >= 2                    # a small tolerance does it alone
        assert clusters(0.6, seed) == 1                     # a large one does not, without the media


def test_12_minority_game_curve_against_a_baseline_of_one():
    from complexity_lab.economics import MinorityGame

    vols = []
    for m in (2, 3, 4, 5, 6, 7, 8):
        mg = MinorityGame(101, n_strategies=2, memory=m, seed=11)
        mg.run(3000)
        vols.append(mg.attendance[1500:].astype(float).var() / 101)
    assert np.round(vols, 2).tolist() == [3.57, 2.87, 2.99, 0.14, 0.29, 0.44, 0.66]
    assert min(vols[4:6]) < 0.3 < 0.5 * max(vols[:3])     # far below 1.0 in the window


# --------------------------------------------------------------------- 14


def test_14_pool_arena_finds_tit_for_tat_without_dipping():
    from complexity_lab.evolution import BENCHMARK_POOL, GeneticAlgorithm, score_against_pool

    pool_fitness = lambda pop: np.array([score_against_pool(s) for s in pop])
    ga = GeneticAlgorithm(5, pool_fitness, pop_size=30, mutation=0.02, seed=11)
    hist = ga.run(60)
    tft = BENCHMARK_POOL["tit_for_tat"]
    assert int(np.all(ga.pop == tft, axis=1).sum()) == 27
    assert hist[0, 1] == pytest.approx(2.02, abs=0.01) and hist[-1, 1] == pytest.approx(2.43, abs=0.01)
    assert hist[:, 1].min() == hist[0, 1]                # never below its starting score


def test_14_round_robin_falls_into_defection_then_climbs_out():
    from complexity_lab.evolution import GeneticAlgorithm, ipd_match

    def round_robin_fitness(pop):
        scores = np.zeros(pop.shape[0])
        for i in range(pop.shape[0]):
            for j in range(i + 1, pop.shape[0]):
                s_i, s_j = ipd_match(pop[i], pop[j], rounds=60)
                scores[i] += s_i
                scores[j] += s_j
        return scores

    falls, climbs, final = [], [], []
    for seed in range(12):
        ga = GeneticAlgorithm(5, round_robin_fitness, pop_size=30, mutation=0.02, seed=seed)
        per_round = ga.run(120)[:, 1] / 29 / 60
        down = per_round < 2.0
        fall = int(down.argmax())
        falls.append(fall)
        out = np.flatnonzero(~down[fall:])
        climbs.append(fall + int(out[0]) if out.size else None)
        final.append(round(float(per_round[-1]), 2))
    assert all(f in (1, 2) for f in falls)               # every population falls at once
    assert None not in climbs and sorted(climbs)[-4:] == [36, 41, 51, 61]   # the slowest escapes
    assert final.count(1.04) == 1 and all(v >= 2.88 for v in final if v != 1.04)


def test_14_hill_climbs_rarely_reach_the_global_peak():
    from complexity_lab.evolution import NKLandscape

    N = 16
    bits = ((np.arange(2 ** N)[:, None] >> np.arange(N)) & 1).astype(np.int8)
    reached = []
    for K in (2, 4, 8, 15):
        land = NKLandscape(N, K, seed=0)
        own = land.fitness_population(bits)
        best_neighbour = np.full(2 ** N, -1.0)
        for b in range(N):
            flipped = bits.copy()
            flipped[:, b] ^= 1
            best_neighbour = np.maximum(best_neighbour, land.fitness_population(flipped))
        assert int((own > best_neighbour).sum()) == {2: 12, 4: 175, 8: 893, 15: 3884}[K]
        ends = np.array([land.fitness(land.greedy_walk()[0]) for _ in range(200)])
        reached.append(round(float(np.isclose(ends, own.max()).mean()), 2))
    assert reached == [0.21, 0.04, 0.02, 0.0]


# ---- audit group 4 (2026-12-21): wording corrected, numbers pinned ----

def test_01_the_highway_on_the_wrapped_grid_breaks_near_step_14300():
    from complexity_lab.cellular_automata import LangtonsAnt
    ant = LangtonsAnt(shape=(101, 101), wrap=True)
    c = []
    for _ in range(16_000):
        ant.step(); c.append(ant.black_cells)
    highway = [t for t in range(104, len(c)) if c[t] - c[t - 104] == 12]   # +12 black cells per 104-step cycle
    runs, start = [], highway[0]
    for prev, t in zip(highway, highway[1:] + [None]):
        if t != prev + 1:
            if prev - start > 500:                                   # a sustained highway, not a chance match
                runs.append((start, prev))
            start = t
    assert len(runs) == 1
    assert 9_977 <= runs[0][0] <= 10_100 and 14_200 <= runs[0][1] <= 14_400


def test_04_a_ring_breaks_under_random_failure_too():
    import networkx as nx
    rng = np.random.default_rng(0)
    ring = nx.watts_strogatz_graph(3000, 4, 0.0)
    left = []
    for _ in range(20):
        h = ring.copy()
        h.remove_nodes_from(rng.choice(3000, 150, replace=False))
        left.append(max(len(c) for c in nx.connected_components(h)) / 3000)
    assert 0.28 < np.mean(left) < 0.40                  # "keeps only a third"


def test_08_the_temptation_dial():
    from complexity_lab.games.spatial_pd import SpatialPrisonersDilemma

    def coop(b, t):
        g = SpatialPrisonersDilemma(64, b=b, seed=4)
        g.seed_single_defector()
        g.run(t)
        return g.cooperation_fraction

    def defectors(b, ts):
        return [round((1 - coop(b, t)) * 64 * 64) for t in ts]

    assert defectors(1.0, (40,)) == [0]
    for b in (1.05, 1.15):
        assert defectors(b, (40, 41, 42, 43)) == [1, 9, 1, 9]          # pulses, period 2
    for b in (1.2, 1.35):
        assert defectors(b, (40, 41, 42, 43)) == [9, 5, 1, 9]          # pulses, period 3
    for b in (1.4, 1.55):
        assert defectors(b, (40, 41, 100)) == [9, 9, 9]                # a still 3 x 3 block
    assert [round(coop(b, 40), 2) for b in (1.6, 1.65, 1.7, 1.75)] == [0.82, 0.25, 0.0, 0.39]
    assert [round(coop(b, 100), 2) for b in (1.6, 1.65, 1.7, 1.75)] == [0.49, 0.11, 0.0, 0.07]
    assert all(round(coop(b, 40), 3) == 0.866 for b in (1.8, 1.85, 1.9, 1.95))
    assert coop(2.0, 40) < 0.06


def test_spatial_pd_without_self_play_freezes_where_self_play_keeps_moving():
    from complexity_lab.games.spatial_pd import COOPERATE, SpatialPrisonersDilemma

    class WithSelfPlay(SpatialPrisonersDilemma):
        def _payoff(self):
            return super()._payoff() + (self.strategy == COOPERATE)

    for cls, lo, hi in ((SpatialPrisonersDilemma, 0.91, 0.92), (WithSelfPlay, 0.15, 0.47)):
        g = cls(99, b=1.85, seed=0)
        g.seed_single_defector()
        late = []
        for t in range(400):
            g.step()
            if t >= 200:
                late.append(g.cooperation_fraction)
        assert lo <= min(late) and max(late) <= hi
    assert max(late) - min(late) > 0.25                     # self-play keeps changing


slow = pytest.mark.skipif(not __import__("os").environ.get("COMPLEXITY_LAB_SLOW"),
                          reason="slow: minutes of tube flow or cascades (set COMPLEXITY_LAB_SLOW=1)")


@slow
def test_09_at_mu_1_the_lattice_thins_slowly_and_never_nears_a_tree():
    from complexity_lab.patterns import physarum_flow
    from complexity_lab.patterns.physarum import food_layout
    sites = food_layout((100, 100))
    early = physarum_flow((100, 100), sites, 1.0, 100).measure()
    late = physarum_flow((100, 100), sites, 1.0, 1000).measure()
    assert early["edges_kept"] == 3054 and round(early["ratio"]) == 29
    assert late["edges_kept"] == 2045 and round(late["ratio"]) == 20


@slow
def test_13_the_average_random_failure_hides_a_tail():
    from complexity_lab.networks import barabasi_albert, erdos_renyi
    from complexity_lab.networks.grid_cascade import GridCascade
    sf = barabasi_albert(150, m=2, seed=0)
    er = erdos_renyi(150, mean_degree=4, seed=0)
    s = GridCascade(sf, tolerance=0.1).cascade_sizes(200, attack="random", seed=1) / 150
    assert 0.06 < s.mean() < 0.08 and 0.18 < (s > 0.1).mean() < 0.22        # "7 %", "one in five"
    for g in (sf, er):
        s = GridCascade(g, tolerance=0.2).cascade_sizes(200, attack="random", seed=1) / 150
        assert 0.04 < s.mean() < 0.055 and 0.09 < (s > 0.1).mean() < 0.13   # "about 5 %", "one in ten"


def test_13_the_toy_rule_is_robust_yet_fragile_on_an_uneven_network():
    from complexity_lab.networks import barabasi_albert
    from complexity_lab.networks.grid_cascade import GridCascade
    m = GridCascade(barabasi_albert(150, m=2, seed=0), tolerance=0.4, load="degree", redistribution="split")
    assert m.trigger(attack="hub") == 150
    assert (m.cascade_sizes(200, attack="random", seed=1) == 1).mean() > 0.5


def test_14_the_ga_mean_climbs_but_not_smoothly():
    from complexity_lab.evolution.genetic_algorithm import GeneticAlgorithm, score_against_pool
    ga = GeneticAlgorithm(5, lambda pop: np.array([score_against_pool(s) for s in pop]),
                          pop_size=30, mutation=0.02, seed=11)
    mean = ga.run(60)[:, 1]
    steps = np.diff(mean)
    assert round(mean[0], 2) == 2.02 and round(mean[-1], 2) == 2.43
    assert (steps < 0).sum() == 29 and round(-steps.min(), 2) == 0.07 and mean.min() == mean[0]


def test_06_echo_chambers_alone_barely_spread_opinion():
    from complexity_lab.sweeps import opinion_spread_sweep
    eps = np.array([0.5, 0.7, 0.95])
    echo = np.array([opinion_spread_sweep(eps, np.array([1e-9]), n_agents=250, rounds=30, seed=s).ravel() for s in range(10)])
    pulled = np.array([opinion_spread_sweep(eps, np.array([0.01]), n_agents=250, rounds=30, seed=s).ravel() for s in range(10)])
    assert echo.max() < 0.04 and abs(np.median(echo) - 0.01) < 0.005
    assert pulled.min() > 0.105


def test_10_energy_makes_the_pendulum_more_chaotic_up_to_a_point():
    """Notebook 10's energy dial: average growth rate of a small gap, for random settings of its three sliders."""
    from complexity_lab.chaos.double_pendulum import _rhs, energy

    rng = np.random.default_rng(0)
    n, h, eps = 400, 0.005, 1e-7
    state = np.array([rng.uniform(-3.1, 3.1, n), np.zeros(n), rng.uniform(-3.1, 3.1, n), rng.uniform(-2, 2, n)])
    level = energy(state.T)
    gap = rng.normal(size=state.shape)
    twin = state + eps * gap / np.linalg.norm(gap, axis=0)

    def step(s):
        f = lambda x: _rhs(x, 1.0, 1.0, 1.0, 1.0, 9.81)
        a = f(s); b = f(s + h / 2 * a); c = f(s + h / 2 * b); d = f(s + h * c)
        return s + h / 6 * (a + 2 * b + 2 * c + d)

    grown = np.zeros(n)
    for k in range(1, 24_001):                                  # 120 time units, the first 40 discarded
        state, twin = step(state), step(twin)
        if k % 20 == 0:
            size = np.linalg.norm(twin - state, axis=0)
            if k > 8_000:
                grown += np.log(size / eps)
            twin = state + (twin - state) * eps / size
    rate = grown / 80
    band = lambda lo, hi: rate[(level >= lo) & (level < hi)]
    assert level.min() > -29.5 and level.max() < 31.5
    assert (band(-30, -15) < 0.1).mean() > 0.9
    middle, high, top = (np.median(band(*b)) for b in ((-6, 0), (15, 22), (25, 32)))
    assert 0.6 < middle < 1.0 and 1.3 < high < 1.6 and middle < top < high


def test_12_more_rounds_do_not_build_an_oligarchy():
    """The same economy ten times longer than notebook 12 runs it: the richest 1 % still hold about 7 %."""
    from complexity_lab.economics import AssetExchange

    runs = []
    for seed in range(4):
        economy = AssetExchange(600, seed=seed)
        economy.run(500, 4000, advantage=0.6)
        runs.append((economy.top_share(0.01), (economy.money == 0).mean()))
    top, broke = np.mean(runs, axis=0)
    assert 0.06 < top < 0.10 and 0.15 < broke < 0.21


def test_15_the_shallow_yule_fit_is_a_finite_size_effect():
    from complexity_lab.scaling import ccdf_exponent, yule_simon, yule_tail_exponent

    def low(p_new, n_items):
        pooled = np.concatenate([yule_simon(n_items, p_new=p_new, seed=s) for s in range(20)])
        return 1 - ccdf_exponent(pooled, 10, 300)[0] / yule_tail_exponent(p_new)

    for p_new in (0.05, 0.1, 0.2):
        assert low(p_new, 20_000) > 0.04 and abs(low(p_new, 200_000)) < 0.0105
    assert 0.09 < low(0.5, 20_000) < 0.11 and 0.04 < low(0.5, 200_000) < 0.05


def test_the_fire_tab_s_forest_settles_wherever_it_starts():
    """The web tour says so; p = 0.02 and f = 0.0003 on 170 x 170 are the tab's settings."""
    from complexity_lab.criticality import ForestFire

    for start in (0.0, 0.45, 1.0):
        forest = ForestFire((170, 170), p_growth=0.02, f_ignite=0.0003, initial_tree_density=start, seed=1)
        forest.run(1500)
        assert np.mean([forest.run(1) and forest.counts()[1] / 170**2 for _ in range(300)]) == pytest.approx(0.266, abs=0.01)


@slow
def test_14_most_populations_escape_defection_but_not_all_in_time():
    """The 400 starting populations quoted under notebook 14's twelve. Fitness is read from the
    32 x 32 table of matches, which gives the notebook's scores exactly."""
    from complexity_lab.evolution import GeneticAlgorithm, ipd_match

    genomes = ((np.arange(32)[:, None] >> np.arange(4, -1, -1)) & 1).astype(np.int8)
    table = np.array([[ipd_match(a, b, rounds=60)[0] for b in genomes] for a in genomes])

    def round_robin_fitness(pop):
        i = pop.astype(int) @ (16, 8, 4, 2, 1)
        scores = table[np.ix_(i, i)]
        return scores.sum(axis=1) - scores.diagonal()

    fell = early = stuck = stuck_400 = relapsed = 0
    for seed in range(400):
        ga = GeneticAlgorithm(5, round_robin_fitness, pop_size=30, mutation=0.02, seed=seed)
        down = ga.run(400)[:, 1] / 29 / 60 < 2.0
        if not down[:120].any():
            continue
        fell += 1
        fall = int(down.argmax())
        out = np.flatnonzero(~down[fall:])
        climb = fall + int(out[0]) if out.size else 400
        early += climb <= 36
        stuck += climb >= 120
        stuck_400 += climb >= 400
        relapsed += climb < 120 and bool(down[climb:120].any())
    assert (fell, early, stuck, stuck_400, relapsed) == (385, 293, 22, 0, 52)
