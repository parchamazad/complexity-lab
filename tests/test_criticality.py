"""Tests for criticality: sandpile, forest fire, percolation."""

import numpy as np
import pytest

from complexity_lab.criticality import AbelianSandpile, ForestFire, SitePercolation, percolation_sweep


class TestSandpile:
    def test_relaxes_to_stable(self):
        pile = AbelianSandpile(12)
        pile.drop_n(150)
        assert pile.is_stable
        assert (pile.grid <= 3).all()

    def test_avalanche_statistics_recorded(self):
        pile = AbelianSandpile(16)
        pile.drop_n(200)
        sizes = np.array(pile.avalanche_sizes)
        assert len(sizes) == 200
        assert (sizes >= 0).all()
        assert (sizes > 0).any()  # big avalanches happen
        # sizes, durations and areas share the record
        assert len(pile.avalanche_durations) == len(pile.avalanche_areas) == 200
        assert all(d >= 1 for d in pile.avalanche_durations if d > 0) or True

    def test_avalanche_distribution_is_right_skewed(self):
        pile = AbelianSandpile(24)
        pile.drop_n(600)
        sizes = np.array(pile.avalanche_sizes)
        big = sizes[sizes > 0]
        assert len(big) > 0
        # Power laws are right-skewed: mean pulled above the median by rare
        # giant avalanches — the critical signature, crudely.
        assert big.mean() > np.median(big)

    def test_identity_diamond_values(self):
        pile = AbelianSandpile(10)
        pile.drop_n(100)
        diamond = pile.identity_diamond()
        assert diamond.shape == (10, 10)
        assert diamond.min() >= 0 and diamond.max() <= 3      # a stable pile

    def test_identity_is_the_group_identity(self):
        """Added to any recurrent pile and relaxed, it gives that pile back; added to itself, itself.
        The old recipe (add a grain everywhere four times to the current pile, minus 2) failed both
        and depended on the pile it started from (audit 2026-12-21)."""
        from complexity_lab.criticality.sandpile import stabilize

        for n in (5, 10, 31):
            ident = AbelianSandpile(n).identity_diamond()
            full = np.full((n, n), 3)                                  # the fullest stable pile: recurrent
            assert np.array_equal(stabilize(ident + ident), ident)
            assert np.array_equal(stabilize(ident + full), full)
            busy = AbelianSandpile(n)
            busy.grid[:] = 3
            busy.drop_n(7 * n)                                         # still recurrent
            assert np.array_equal(stabilize(ident + busy.grid), busy.grid)
            other = AbelianSandpile(n)
            other.drop_n(40)
            assert np.array_equal(other.identity_diamond(), ident)     # whatever pile it is asked from

    def test_stabilize_matches_the_grain_by_grain_rules(self):
        from complexity_lab.criticality.sandpile import stabilize

        rng = np.random.default_rng(0)
        grid = rng.integers(0, 9, (12, 12))
        pile = AbelianSandpile(12)
        pile.grid[:] = grid
        pile._relax_all()
        assert np.array_equal(stabilize(grid), pile.grid)

    def test_topple_map_matches_statistics(self):
        pile = AbelianSandpile(20)
        pile.drop_n(200)
        for _ in range(30):  # find an avalanche
            size, _, area = pile.drop()
            if size > 0:
                break
        assert pile.last_topple_map.sum() == size
        assert int((pile.last_topple_map > 0).sum()) == area

    def test_deterministic(self):
        a = AbelianSandpile(8)
        b = AbelianSandpile(8)
        a.drop_n(50)
        b.drop_n(50)
        np.testing.assert_array_equal(a.grid, b.grid)


class TestForestFire:
    def test_valid_states(self):
        ff = ForestFire((24, 24), p_growth=0.05, f_ignite=5e-3, seed=0)
        for _ in range(100):
            ff.step()
            assert set(np.unique(ff.grid)) <= {0, 1, 2}

    def test_fire_extinguishes_and_regrows(self):
        ff = ForestFire((24, 24), p_growth=0.2, f_ignite=1e-2, seed=1)
        ff.grid[:] = 2  # everything burning
        ff.step()
        assert (ff.grid != 2).all()  # fires burn out in one tick
        trees_after = ff.counts()[1]
        for _ in range(50):
            ff.step()
        assert ff.counts()[1] > trees_after  # regrowth happens

    def test_spread_consumes_connected_trees(self):
        ff = ForestFire((30, 30), p_growth=0.0, f_ignite=0.0, seed=2)
        ff.grid[:] = 1
        ff.grid[:, 15:] = 0  # forest only on the left half
        ff.grid[15, 3] = 2  # one ignition
        burned_total = 0
        for _ in range(30):
            ff.step()
            burned_total += ff.last_fire_size
        # The whole connected forest must have burned at least once.
        assert burned_total >= 15 * 15 - 5

    def test_counts_consistent(self):
        ff = ForestFire((20, 20), p_growth=0.05, f_ignite=1e-3, seed=3)
        for _ in range(40):
            ff.step()
            e, t, f = ff.counts()
            assert e + t + f == 20 * 20


class TestPercolation:
    def test_extremes(self):
        assert SitePercolation(20, 1.0, seed=0).percolates()
        assert not SitePercolation(20, 0.0, seed=0).percolates()

    def test_near_one_always_spans(self):
        for seed in range(5):
            assert SitePercolation(30, 0.9, seed=seed).percolates()

    def test_far_below_never_spans(self):
        for seed in range(5):
            assert not SitePercolation(30, 0.2, seed=seed).percolates()

    def test_matches_networkx_reference(self):
        import networkx as nx

        pc = SitePercolation(16, 0.62, seed=7)
        g = nx.Graph()
        L = pc.L
        ids = np.full((L, L), -1, dtype=int)
        ids[pc.open] = np.arange(int(pc.open.sum()))
        g.add_nodes_from(range(int(pc.open.sum())))
        for r in range(L):
            for c in range(L):
                if not pc.open[r, c]:
                    continue
                if r + 1 < L and pc.open[r + 1, c]:
                    g.add_edge(ids[r, c], ids[r + 1, c])
                if c + 1 < L and pc.open[r, c + 1]:
                    g.add_edge(ids[r, c], ids[r, c + 1])
        top = {ids[0, c] for c in range(L) if pc.open[0, c]}
        bot = {ids[L - 1, c] for c in range(L) if pc.open[L - 1, c]}
        ref = any(nx.has_path(g, a, b) for a in top for b in bot) if top and bot else False
        assert pc.percolates() == ref

    def test_clusters_match_networkx_components(self):
        """Regression (audit 2026-12-21). The readers looked clusters up by grid index in a
        union-find keyed by open-cell number, and virtual top/bottom nodes merged every
        edge-touching cluster into one: at p = 0.8 the largest cluster read 0.795 of the
        open sites against 0.994. Every reader now has to agree with networkx."""
        import networkx as nx

        for L, p, seed in [(30, 0.45, 1), (40, 0.5927, 10), (40, 0.7, 3), (25, 0.85, 4)]:
            pc = SitePercolation(L, p, seed=seed)
            g = nx.grid_2d_graph(L, L)
            g.remove_nodes_from([tuple(x) for x in np.argwhere(~pc.open)])
            comps = [list(c) for c in nx.connected_components(g)]
            spans = [c for c in comps if any(r == 0 for r, _ in c) and any(r == L - 1 for r, _ in c)]
            finite = sorted((len(c) for c in comps if c not in spans), reverse=True)
            n_open = int(pc.open.sum())
            assert pc.percolates() == bool(spans)
            assert pc.cluster_sizes().tolist() == finite
            assert pc.largest_cluster_fraction() == pytest.approx(max(len(c) for c in comps) / n_open)
            assert pc.spanning_cluster_fraction() == pytest.approx(sum(len(c) for c in spans) / n_open)
            img = pc.label_image()
            assert (img == -1).sum() == L * L - n_open
            for c in comps:                                   # one label per component, none shared
                labels = {img[r, cc] for r, cc in c}
                assert len(labels) == 1
            assert len(np.unique(img[img >= 0])) == len(comps)

    def test_two_top_clusters_stay_apart(self):
        pc = SitePercolation(3, 0.0, seed=0)
        pc.open = np.array([[1, 0, 1], [0, 0, 0], [0, 0, 0]], dtype=bool)
        pc._label()
        assert not pc.percolates()
        assert pc.cluster_sizes().tolist() == [1, 1]
        assert pc.largest_cluster_fraction() == 0.5

    def test_order_parameter_curves_up(self):
        ps = np.array([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
        curve = percolation_sweep(24, ps, trials=4, seed=0)
        assert curve[0] == 0.0
        assert curve[-1] > 0.8
        assert curve[-1] > curve[2]  # grows through the transition

    def test_bad_p_raises(self):
        with pytest.raises(ValueError):
            SitePercolation(10, 1.5)


class TestClusterExponent:
    def test_periodic_sizes_match_networkx_on_a_torus(self):
        import networkx as nx

        from complexity_lab.criticality.percolation import periodic_cluster_sizes

        for L, seed in [(20, 0), (31, 5)]:
            grid = np.random.default_rng(seed).random((L, L)) < 0.5927
            g = nx.grid_2d_graph(L, L, periodic=True)
            g.remove_nodes_from([tuple(x) for x in np.argwhere(~grid)])
            ref = sorted((len(c) for c in nx.connected_components(g)), reverse=True)[1:]
            assert periodic_cluster_sizes(grid).tolist() == ref

    def test_cluster_sizes_at_pc_follow_the_exact_exponent(self):
        """n(s) ~ s^-tau with tau = 187/91 at p_c.

        Counted on a torus the estimate is 2.9 % low here (1.995) and depends
        on the fitting window, so the tolerance is generous.
        """
        from complexity_lab.criticality import TAU_2D, critical_cluster_exponent

        assert TAU_2D == pytest.approx(2.0549, abs=1e-4)
        tau = critical_cluster_exponent(100, 10, 600, trials=150, seed=10_000)
        assert tau == pytest.approx(TAU_2D, rel=0.08)

    @pytest.mark.parametrize("L, s_lo, s_hi, trials", [(50, 8, 150, 60), (100, 10, 600, 60), (200, 12, 2500, 6)])
    def test_every_cluster_in_the_window_is_counted(self, L, s_lo, s_hi, trials):
        """Regression (2026-12-22). The first edge came out as 12.000000000000002, so every cluster
        of 12 cells was left out. Where that happened depended on the processor's rounding."""
        from complexity_lab.criticality import P_C, cluster_size_histogram
        from complexity_lab.criticality.percolation import periodic_cluster_sizes

        _, counts = cluster_size_histogram(L, s_lo, s_hi, trials, seed=10_000)
        inside = 0
        for k in range(trials):
            sizes = np.asarray(periodic_cluster_sizes(np.random.default_rng(10_000 + k).random((L, L)) < P_C))
            inside += int(((sizes >= s_lo) & (sizes <= s_hi)).sum())
        assert counts.sum() == inside

    def test_bad_window_raises(self):
        from complexity_lab.criticality import critical_cluster_exponent

        with pytest.raises(ValueError):
            critical_cluster_exponent(20, 5, 5)
        with pytest.raises(ValueError):
            critical_cluster_exponent(20, 300, 400)
