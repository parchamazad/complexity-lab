"""Sanity tests for the cellular automata modules."""

import numpy as np
import pytest

from complexity_lab.cellular_automata import ElementaryCA, GameOfLife, LangtonsAnt
from complexity_lab.cellular_automata.game_of_life import PATTERNS


class TestGameOfLife:
    def test_lonely_cell_dies(self):
        life = GameOfLife(shape=(5, 5))
        life.grid[2, 2] = 1
        life.step()
        assert life.population == 0

    def test_block_is_still_life(self):
        life = GameOfLife(shape=(6, 6))
        life.add_pattern("block", (2, 2))
        before = life.grid.copy()
        for _ in range(5):
            life.step()
        np.testing.assert_array_equal(life.grid, before)

    def test_blinker_has_period_two(self):
        life = GameOfLife(shape=(5, 5))
        life.add_pattern("blinker", (2, 1))
        start = life.grid.copy()
        life.step()
        assert life.population == 3
        vertical = np.zeros((5, 5), dtype=np.uint8)
        vertical[1:4, 2] = 1  # horizontal blinker rotates to vertical about its centre
        np.testing.assert_array_equal(life.grid, vertical)
        life.step()
        np.testing.assert_array_equal(life.grid, start)

    def test_glider_translates_one_cell_per_four_generations(self):
        life = GameOfLife(shape=(16, 16))
        life.add_pattern("glider", (2, 2))
        start = life.grid.copy()
        for _ in range(4):
            life.step()
        np.testing.assert_array_equal(life.grid, np.roll(start, (1, 1), axis=(0, 1)))

    def test_gosper_gun_population_grows(self):
        life = GameOfLife(shape=(40, 40))
        life.add_pattern("gosper_glider_gun", (1, 1))
        p0 = life.population
        for _ in range(200):
            life.step()
        assert life.population > p0  # gliders keep escaping on the torus

    def test_no_wrap_border_counts_as_dead(self):
        life = GameOfLife(shape=(3, 3), wrap=False)
        life.grid[:, :] = 1  # 3x3 all alive: corners have 3 neighbours, edges 5, centre 8
        life.step()
        # Centre dies (8 neighbours), corners survive (3), edges die (5).
        expected = np.array([[1, 0, 1], [0, 0, 0], [1, 0, 1]], dtype=np.uint8)
        np.testing.assert_array_equal(life.grid, expected)

    def test_custom_rule_replicator_seed_survives_highlife(self):
        # HighLife (B36/S23) has a replicator; just check the rule runs and
        # differs from Conway's on the same seed.
        seed = np.random.default_rng(0).random((10, 10))
        a = GameOfLife(shape=(10, 10), birth=(3, 6), survive=(2, 3), wrap=True)
        b = GameOfLife(shape=(10, 10), wrap=True)
        a.grid = (seed < 0.5).astype(np.uint8)
        b.grid = (seed < 0.5).astype(np.uint8)
        a.run(10)
        b.run(10)
        assert not np.array_equal(a.grid, b.grid)

    def test_pattern_outside_grid_raises(self):
        life = GameOfLife(shape=(4, 4))
        with pytest.raises(ValueError):
            life.add_pattern("glider", (3, 3))

    def test_every_builtin_pattern_stamps(self):
        for name in PATTERNS:
            life = GameOfLife(shape=(48, 48))
            life.add_pattern(name, (5, 5))
            assert life.population == len(PATTERNS[name])

    # What each pattern must do, not only how many cells it has: (period, shift per period).
    # The pulsar and the LWSS used to be neither (audit 2026-12-21).
    BEHAVIOUR = {"block": (1, (0, 0)), "beehive": (1, (0, 0)),
                 "blinker": (2, (0, 0)), "toad": (2, (0, 0)), "pulsar": (3, (0, 0)),
                 "glider": (4, (1, 1)), "lwss": (4, (0, 2))}

    @pytest.mark.parametrize("name", sorted(BEHAVIOUR))
    def test_every_still_life_oscillator_and_spaceship_does_what_its_name_says(self, name):
        period, (dr, dc) = self.BEHAVIOUR[name]
        life = GameOfLife(shape=(40, 40))
        life.add_pattern(name, (12, 12))
        start = life.grid.copy()
        for t in range(1, period + 1):
            life.step()
            moved = np.roll(np.roll(start, dr, 0), dc, 1)
            assert np.array_equal(life.grid, moved) == (t == period), f"{name} at t = {t}"


class TestElementaryCA:
    def test_rule_30_first_rows_from_single_seed(self):
        ca = ElementaryCA(rule=30, width=11)
        hist = ca.evolve(2, initial=np.eye(1, 11, 5, dtype=np.uint8)[0])
        # Rule 30: new = left XOR (center OR right).
        np.testing.assert_array_equal(hist[1], np.array([0] * 4 + [1, 1, 1] + [0] * 4, dtype=np.uint8))
        np.testing.assert_array_equal(hist[2], np.array([0] * 3 + [1, 1, 0, 0, 1] + [0] * 3, dtype=np.uint8))

    def test_rule_90_makes_sierpinski_rows(self):
        ca = ElementaryCA(rule=90, width=9)
        hist = ca.evolve(2, initial=np.eye(1, 9, 4, dtype=np.uint8)[0])
        np.testing.assert_array_equal(hist[1], np.array([0] * 3 + [1, 0, 1] + [0] * 3, dtype=np.uint8))
        np.testing.assert_array_equal(hist[2], np.array([0] * 2 + [1, 0, 0, 0, 1] + [0] * 2, dtype=np.uint8))

    def test_rule_table_bits_match_wolfram_numbering(self):
        # Rule 110 = 0b01101110 -> output 1 for neighbourhoods 1,2,3,5,6.
        ca = ElementaryCA(rule=110, width=3, wrap=True)
        ones = {i for i in range(8) if ca.table[i] == 1}
        assert ones == {1, 2, 3, 5, 6}

    def test_rule_255_fills_everything(self):
        ca = ElementaryCA(rule=255, width=8, wrap=True)
        ca.single_seed()
        hist = ca.evolve(1)
        np.testing.assert_array_equal(hist[1], np.ones(8, dtype=np.uint8))

    def test_rule_0_clears_everything(self):
        ca = ElementaryCA(rule=0, width=8, wrap=True)
        ca.random_row(density=1.0)
        hist = ca.evolve(1)
        np.testing.assert_array_equal(hist[1], np.zeros(8, dtype=np.uint8))

    def test_bad_rule_raises(self):
        with pytest.raises(ValueError):
            ElementaryCA(rule=256)

    def test_wrap_differs_from_dead_edges(self):
        row = np.array([1, 0, 0, 1], dtype=np.uint8)
        ring = ElementaryCA(rule=90, width=4, wrap=True).evolve(1, initial=row)[1]
        dead = ElementaryCA(rule=90, width=4, wrap=False).evolve(1, initial=row)[1]
        # Ring: leftmost sees rightmost (1 XOR 0); dead-edge: leftmost sees 0.
        assert ring[0] == 1 and dead[0] == 0


class TestLangtonsAnt:
    def test_first_five_moves_match_hand_simulation(self):
        ant = LangtonsAnt(shape=(5, 5), wrap=True)
        # Hand-simulated from centre (2,2) facing up on an empty grid.
        expected = [
            ((2, 3), 1),  # white: turn right (east), flip, step
            ((3, 3), 2),  # white: turn right (south), flip, step
            ((3, 2), 3),  # white: turn right (west), flip, step
            ((2, 2), 0),  # white: turn right (north), flip, step
            ((2, 1), 3),  # black: turn left (west), flip, step
        ]
        for pos, direction in expected:
            ant.step()
            assert ant.pos == pos
            assert ant.direction == direction

    def test_grid_tracks_flipped_cells(self):
        ant = LangtonsAnt(shape=(5, 5), wrap=True)
        for _ in range(4):
            ant.step()
        # The four cells visited so far were white and flipped to black.
        assert ant.black_cells == 4
        assert ant.grid[2, 2] == 1 and ant.grid[2, 3] == 1
        assert ant.grid[3, 3] == 1 and ant.grid[3, 2] == 1

    def test_highway_emerges_after_chaos(self):
        ant = LangtonsAnt(shape=(100, 100), wrap=True)
        chaos = None
        counts = []
        for _ in range(11_000):
            ant.step()
            counts.append(ant.black_cells)
        chaos = max(counts[:5_000])
        # Once the highway starts (~step 10,000 on an infinite grid) the
        # black-cell count grows steadily past the chaotic-phase maximum.
        assert ant.black_cells > chaos
        assert ant.steps_taken == 11_000

    def test_bad_rules_string_raises(self):
        with pytest.raises(ValueError):
            LangtonsAnt(shape=(5, 5), rules="RX")

    def test_run_records_history(self):
        ant = LangtonsAnt(shape=(8, 8), wrap=True)
        history = ant.run(10)
        assert history.shape == (10, 8, 8)


    def test_named_blinker_is_horizontal_and_turns_vertical(self):
        """Orientation of the built-in "blinker", pinned down explicitly.

        Regression: a notebook figure and an exercise answer described
        add_pattern("blinker", ...) as vertical; it stamps a row.
        """
        life = GameOfLife(shape=(7, 7))
        life.add_pattern("blinker", (2, 2))
        np.testing.assert_array_equal(np.argwhere(life.grid), [[2, 2], [2, 3], [2, 4]])  # a row
        life.step()
        np.testing.assert_array_equal(np.argwhere(life.grid), [[1, 3], [2, 3], [3, 3]])  # a column
