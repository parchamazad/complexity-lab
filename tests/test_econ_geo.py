"""Tests for the economics and geopolitics modules."""

import numpy as np
import pytest

from complexity_lab.economics import AssetExchange, MinorityGame, gini
from complexity_lab.geopolitics import (
    ArmsRace,
    DeffuantOpinions,
    richardson_eigenvalues,
    richardson_fixed_point,
)
from complexity_lab.networks import barabasi_albert, erdos_renyi
from complexity_lab.networks.epidemics import INFECTED, RECOVERED, SIRNetwork, vaccination_experiment


class TestAssetExchange:
    def test_money_exactly_conserved(self):
        for kwargs in (dict(), dict(advantage=0.5), dict(advantage=0.5, tax_rate=0.2)):
            eco = AssetExchange(200, seed=1)
            eco.run(20, 1000, **kwargs)
            assert eco.money.sum() == pytest.approx(eco.total, rel=1e-9)

    def test_money_never_negative(self):
        eco = AssetExchange(200, seed=2)
        eco.run(30, 2000, advantage=0.8)
        assert (eco.money >= 0).all()

    def test_fair_coin_gives_boltzmann_gini(self):
        # Exponential (Boltzmann-Gibbs) wealth has Gini exactly 0.5.
        eco = AssetExchange(500, seed=3)
        hist = eco.run(40, 4000)
        assert hist[-1] == pytest.approx(0.5, abs=0.05)

    def test_advantage_concentrates_wealth(self):
        fair = AssetExchange(400, seed=4)
        fair.run(30, 3000)
        biased = AssetExchange(400, seed=4)
        biased.run(30, 3000, advantage=0.8)
        assert gini(biased.money) > gini(fair.money) + 0.08
        assert biased.top_share(0.01) > fair.top_share(0.01)

    def test_tax_reduces_inequality(self):
        taxed = AssetExchange(400, seed=5)
        taxed.run(30, 3000, advantage=0.8, tax_rate=0.3)
        free = AssetExchange(400, seed=5)
        free.run(30, 3000, advantage=0.8)
        assert gini(taxed.money) < gini(free.money)

    def test_lorenz_curve_monotone_and_endpoints(self):
        eco = AssetExchange(150, seed=6)
        eco.run(20, 1000)
        pop, cum = eco.lorenz_curve()
        assert pop[0] == 0 and pop[-1] == 1
        assert cum[0] == 0 and cum[-1] == pytest.approx(1.0)
        assert (np.diff(cum) >= -1e-12).all()


class TestMinorityGame:
    def test_crowded_regime_is_worse_than_random(self):
        mg = MinorityGame(101, 2, 2, seed=1)
        mg.run(2000)
        assert mg.attendance[1000:].var() / 101 > 1.0

    def test_coordination_beats_coin_flipping(self):
        # N agents choosing at random give σ²/N = 1 (attendance is a sum of
        # ±1). At the right memory adaptive agents get well below that.
        mg = MinorityGame(101, 2, 6, seed=2)
        mg.run(4000)
        assert mg.attendance[2000:].var() / 101 < 0.4

    def test_coin_flipping_baseline_is_one(self):
        # Attendance is a sum of ±1 choices: Var(A) = N, so σ²/N = 1.
        # (The notebooks once drew the baseline at 0.25, a factor of 4 low.)
        rng = np.random.default_rng(0)
        flips = rng.choice((-1, 1), size=(50_000, 101)).sum(axis=1)
        assert flips.var() / 101 == pytest.approx(1.0, abs=0.03)

    def test_attendance_is_not_fat_tailed_when_crowded(self):
        # The crowded regime is wide but flat, not fat-tailed.
        kurtosis = []
        for seed in (11, 12, 13):
            mg = MinorityGame(101, 2, 3, seed=seed)
            mg.run(3000)
            kurtosis.append(mg.excess_kurtosis())
        assert max(kurtosis) < 0

    def test_attendance_symmetry(self):
        mg = MinorityGame(101, 2, 4, seed=3)
        mg.run(2000)
        assert abs(mg.attendance[500:].mean()) < 3.0

    def test_bad_memory_raises(self):
        with pytest.raises(ValueError):
            MinorityGame(101, memory=0)


class TestArmsRace:
    @pytest.mark.parametrize("a, b, g, outlook", [
        (1.0, 2.2, 0.3, "settles"), (2.5, 1.0, 0.2, "escalates"),
        (1.0, 1.0, 0.0, "settles"),      # a·c = b·d, no grievance: the web tab used to say "runaway"
        (1.0, 1.0, 0.3, "escalates"), (1.0, 1.0, -0.3, "disarms"),
        (1.05, 1.0, -1.0, "disarms"),    # unstable, but it runs down: the tab used to say "escalation"
    ])
    def test_the_outlook_is_what_the_trajectory_does(self, a, b, g, outlook):
        from complexity_lab.geopolitics import richardson_outlook

        assert richardson_outlook(a, b, a, b, g, g, 20, 12) == outlook
        _, traj = ArmsRace(20, 12, a=a, b=b, c=a, d=b, g=g, h=g).run(60, dt=0.05)
        total = traj[:, 0] + traj[:, 1]
        moved = total[-1] - total[-200]                       # over the last 10 time units
        assert {"settles": abs(moved) < 1e-3, "escalates": moved > 1, "disarms": moved < -1}[outlook]

    def test_fixed_point_matches_cramer(self):
        from numpy import linalg as la

        a, b, c, d, g, h = 1.0, 2.2, 1.1, 2.0, 0.4, -0.2
        fp = richardson_fixed_point(a, b, c, d, g, h)
        M = np.array([[b, -a], [-c, d]])
        ref = la.solve(M, np.array([g, h]))
        np.testing.assert_allclose(fp, ref)

    def test_stable_race_converges_to_fixed_point(self):
        race = ArmsRace(20, 5, a=1.0, b=2.2, c=1.0, d=2.2, g=0.5, h=0.5)
        fp = richardson_fixed_point(1.0, 2.2, 1.0, 2.2, 0.5, 0.5)
        _, traj = race.run(60)
        assert np.allclose(traj[-1], fp, atol=0.02)
        assert race.is_stable()

    def test_runaway_escalation(self):
        race = ArmsRace(10, 10, a=2.5, b=1.0, c=2.5, d=1.0)
        assert not race.is_stable()
        _, traj = race.run(8)
        assert traj[-1].max() > 100  # blows up without a fixed point

    def test_eigenvalues_decide_stability(self):
        # fatigue beats defense -> stable
        lam = richardson_eigenvalues(a=1.0, b=2.2, c=1.0, d=2.2)
        assert all(l.real < 0 for l in lam)
        # defense beats fatigue -> unstable
        lam = richardson_eigenvalues(a=2.5, b=1.0, c=2.5, d=1.0)
        assert max(l.real for l in lam) > 0

    def test_goodwill_drives_disarmament(self):
        race = ArmsRace(30, 30, a=1.0, b=2.0, c=1.0, d=2.0, g=-1.0, h=-1.0)
        _, traj = race.run(30)
        assert traj[-1].max() < 2.0  # negative grievance -> near-zero arms


class TestMarketWealth:
    def test_money_conserved(self):
        from complexity_lab.economics import MarketWealth

        mw = MarketWealth(201, stake_fraction=0.03, redivision_rate=1.0, seed=1)
        out = mw.run(100)
        assert mw.money.sum() == pytest.approx(mw.total, rel=1e-9)

    def test_market_pay_couples_into_inequality(self):
        from complexity_lab.economics import MarketWealth

        mw = MarketWealth(201, memory=3, stake_fraction=0.05, redivision_rate=0.0, seed=2)
        out = mw.run(300)
        assert out["gini"][-1] > 0.3  # market luck alone drives inequality
        assert 0.0 <= out["gini"][-1] <= 1.0

    def test_redivisions_mix_the_distribution(self):
        from complexity_lab.economics import MarketWealth

        mw = MarketWealth(201, redivision_rate=4.0, seed=3)
        mw.run(200)
        # heavy fair re-division keeps Gini near the Boltzmann value
        assert mw.gini_history[-1] < 0.65


class TestMultiBlocArmsRace:
    def test_mutual_rivalry_can_be_unstable(self):
        from complexity_lab.geopolitics import MultiBlocArmsRace

        # three rivals, each provoked by both others
        W = 2.5 * np.ones((3, 3)) - 2.5 * np.eye(3)  # off-diagonal 2.5
        race = MultiBlocArmsRace(W, fatigue=1.0)
        assert not race.is_stable()
        _, traj = race.run(6)
        assert traj[-1].max() > 100

    def test_alliance_web_stabilises(self):
        from complexity_lab.geopolitics import MultiBlocArmsRace

        # everyone allies (reassured, −1.5) except blocs 0 and 2 who rival
        W = -1.5 * (np.ones((3, 3)) - np.eye(3))
        W[0, 2] = W[2, 0] = 1.0
        race = MultiBlocArmsRace(W, fatigue=3.0)
        assert race.is_stable()
        _, traj = race.run(20)
        assert traj[-1].max() < 60

    def test_everyone_disarms_with_goodwill(self):
        from complexity_lab.geopolitics import MultiBlocArmsRace

        W = np.zeros((4, 4))
        race = MultiBlocArmsRace(W, fatigue=2.0, grievance=-1.0)
        _, traj = race.run(20)
        assert traj[-1].max() < 1.5

    def test_bad_matrix_raises(self):
        from complexity_lab.geopolitics import MultiBlocArmsRace

        with pytest.raises(ValueError):
            MultiBlocArmsRace(np.ones((3, 4)))


class TestEconGeoSweeps:
    def test_wealth_sweep_shape_and_range(self):
        from complexity_lab.sweeps import wealth_gini_sweep

        M = wealth_gini_sweep(np.array([0.0, 0.8]), np.array([0.0, 0.3]),
                              n_agents=150, rounds=15, n_transactions=1500, seed=0)
        assert M.shape == (2, 2)
        assert (M >= 0).all() and (M <= 1).all()
        # high advantage + no tax is the most unequal corner
        assert M[1, 0] == M.max()

    def test_opinion_sweep_consensus_to_polarised(self):
        from complexity_lab.sweeps import opinion_spread_sweep

        M = opinion_spread_sweep(np.array([0.3, 0.95]), np.array([0.0]),
                                 n_agents=200, rounds=25, seed=0)
        assert M.shape == (2, 1)
        assert M[0, 0] > M[1, 0]  # narrow tolerance spreads opinions wider


class TestDeffuantOpinions:
    def test_large_epsilon_gives_consensus(self):
        model = DeffuantOpinions(300, epsilon=0.9, seed=1)
        model.run(40)
        assert model.n_clusters() == 1
        assert model.spread < 0.05

    def test_small_epsilon_polarizes(self):
        model = DeffuantOpinions(300, epsilon=0.15, seed=2)
        model.run(40)
        assert model.n_clusters() >= 2

    def test_propaganda_shifts_the_mean(self):
        model = DeffuantOpinions(300, epsilon=0.4, propaganda=0.02, target=1.0, seed=3)
        model.run(60)
        assert model.opinions.mean() > 0.75

    def test_opinions_stay_in_unit_interval(self):
        model = DeffuantOpinions(200, epsilon=0.6, propaganda=0.1, seed=4)
        model.run(30)
        assert model.opinions.min() >= 0.0 and model.opinions.max() <= 1.0

    def test_two_sided_media_hardens_blocs(self):
        model = DeffuantOpinions(400, epsilon=0.25, propaganda=0.02, two_sided=True, seed=5)
        model.run(50)
        # Each half pulled to its own pole: overall spread stays high.
        assert model.spread > 0.3


class TestVaccinatedNodesAreNotCases:
    """Regression. Vaccinated nodes share the RECOVERED state, and final_size
    used to count them: every vaccinated node was reported as infected, so no
    vaccination could ever beat the fraction vaccinated. Random seeding also
    picked from the whole population and overwrote immune nodes."""

    def test_random_seeding_skips_immune_nodes(self):
        g = barabasi_albert(200, m=3, seed=0)
        model = SIRNetwork(g, beta=0.2, gamma=0.1, seed=1)
        immune = list(range(100))                      # half the network
        model.state[immune] = RECOVERED
        model.seed_infection(5)
        assert (model.state[immune] == RECOVERED).all()
        assert (model.state == INFECTED).sum() == 5

    def test_final_size_excludes_the_vaccinated(self):
        g = barabasi_albert(200, m=3, seed=0)
        immune = list(range(100))
        model = SIRNetwork(g, beta=0.0, gamma=0.1, seed=1)   # never transmits
        model.state[immune] = RECOVERED
        model.seed_infection(5)
        model.run(50)
        assert model.final_size == pytest.approx(5 / 200)

    def test_total_vaccination_leaves_nothing_to_infect(self):
        g = erdos_renyi(100, mean_degree=6, seed=1)
        model = SIRNetwork(g, beta=0.5, gamma=0.1, seed=1)
        model.state[:] = RECOVERED
        model.seed_infection(5)                        # no susceptible node left
        model.run(20)
        assert model.final_size == 0

    def test_without_vaccination_final_size_is_the_recovered_share(self):
        g = erdos_renyi(300, mean_degree=8, seed=2)
        model = SIRNetwork(g, beta=0.2, gamma=0.1, seed=3)
        model.seed_infection(5)
        model.run(300)
        assert model.final_size == pytest.approx((model.state == RECOVERED).sum() / model.n)

    def test_targeted_vaccination_beats_its_own_fraction(self):
        # the number that used to be impossible: fewer cases than doses
        g = barabasi_albert(400, m=3, seed=8)
        infected = vaccination_experiment(g, "targeted", 0.3, beta=0.15, gamma=0.1, n_trials=8, seed=100)
        assert infected < 0.15
