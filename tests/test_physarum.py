"""Physarum: Jones's (2010) rules as the web app runs them, the lab's older trail rules, the ruler
notebook 09 measures the network with, and what joins the food sites.

The fast tests check the rules and the ruler. The survey behind notebook 09 grows twenty
colonies for 6,000 steps under each setting and waits for an environment variable:

    COMPLEXITY_LAB_SLOW=1 pytest tests/test_physarum.py
"""

import hashlib
import math
import os
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pytest

import networkx as nx

from complexity_lab.patterns import Physarum, physarum_sweep, trail_history
from complexity_lab.patterns.physarum import (
    APP_FOOD_SITES, OLD_RULES, connected_segments, food_control, food_layout, jones_tightening, minimum_spanning_length,
    minimum_spanning_tree, octile, old_food_sites, skeleton, skeleton_length,
)
from complexity_lab.patterns.physarum_flow import physarum_flow

slow = pytest.mark.skipif(not os.environ.get("COMPLEXITY_LAB_SLOW"),
                          reason="slow: grows dozens of colonies for thousands of steps (set COMPLEXITY_LAB_SLOW=1)")

BOOK = dict(shape=(200, 200))                                 # the box notebook 09 measures
SITES = [[8, 5], [17, 12], [7, 17]]                           # three sites in a 24 x 32 box
TWO_PI = 2.0 * np.pi


def flood_fill(mask):
    """Sizes of the 8-connected segments of a boolean grid, found the slow way."""
    height, width = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    sizes = []
    for r in range(height):
        for c in range(width):
            if not mask[r, c] or seen[r, c]:
                continue
            queue, seen[r, c], size = deque([(r, c)]), True, 0
            while queue:
                a, b = queue.popleft()
                size += 1
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        rr, cc = a + dr, b + dc
                        if 0 <= rr < height and 0 <= cc < width and mask[rr, cc] and not seen[rr, cc]:
                            seen[rr, cc] = True
                            queue.append((rr, cc))
            sizes.append(size)
    return sorted(sizes, reverse=True)


def checksum(colony):
    """field, then columns, rows and headings, as the float32 numbers the app stores."""
    parts = (colony.field.ravel(), colony.pos[:, 1], colony.pos[:, 0], colony.heading)
    return hashlib.sha256(b"".join(np.ascontiguousarray(part).tobytes() for part in parts)).hexdigest()


def single(v):
    """A double rounded to single precision, as the app stores it."""
    return float(np.float32(v))


def jones_loop(slime):
    """One tick of Jones's scheduler, written out as the app's own loop runs it.

    Plain Python, agent by agent. It is the reference the vectorized path is tested
    against: the same random numbers in the same order, the same single-precision stores.
    """
    height, width = slime.shape
    size = width * height
    field = slime.field.reshape(-1)
    torus = slime.boundary == "torus"
    n = slime.n_agents
    if n < 2:                                                # nothing to shuffle, and no key is drawn
        order = np.arange(n)
    else:
        keys = np.floor(slime.rng.random(n) * 4294967296.0) * 131072.0 + np.arange(n)
        order = np.argsort(keys, kind="stable")
    x = [single(slime.pos[i, 1]) for i in order]
    y = [single(slime.pos[i, 0]) for i in order]
    heading = [single(slime.heading[i]) for i in order]
    cell = [int(slime.cell[i]) for i in order]
    occupied = [False] * size
    for c in cell:
        occupied[c] = True

    def smell(a, b, angle):
        column = math.floor(a + math.cos(angle) * slime.sensor_dist + 0.5)
        row = math.floor(b + math.sin(angle) * slime.sensor_dist + 0.5)
        if torus:
            column, row = column % width, row % height
        else:
            column, row = min(max(column, 0), width - 1), min(max(row, 0), height - 1)
        return field[row * width + column]

    # motor stage
    stuck = []
    for i in range(n):
        nx = x[i] + math.cos(heading[i]) * slime.step_size
        ny = y[i] + math.sin(heading[i]) * slime.step_size
        if torus:
            nx = math.fmod(nx, width)
            if nx < 0:
                nx += width
            ny = math.fmod(ny, height)
            if ny < 0:
                ny += height
        column, row = math.floor(nx + 0.5), math.floor(ny + 0.5)
        if torus:
            column, row = column % width, row % height
        ok = False
        if 0 <= column < width and 0 <= row < height:
            target = row * width + column
            if target == cell[i]:
                ok = True
            elif not occupied[target]:
                occupied[cell[i]], occupied[target], cell[i] = False, True, target
                ok = True
        if ok:
            x[i], y[i] = single(nx), single(ny)
            field[cell[i]] = np.float32(field[cell[i]] + np.float32(slime.deposit))
        else:
            stuck.append(i)
    for i, draw in zip(stuck, slime.rng.random(len(stuck)) if stuck else []):
        heading[i] = single(draw * TWO_PI)
    # sensory stage
    weakest = []
    for i in range(n):
        front = smell(x[i], y[i], heading[i])
        left = smell(x[i], y[i], heading[i] + slime.sensor_angle)
        right = smell(x[i], y[i], heading[i] - slime.sensor_angle)
        if front > left and front > right:
            continue
        if front < left and front < right:
            weakest.append(i)
        elif left < right:
            heading[i] = single(heading[i] - slime.rotation_angle)
        elif right < left:
            heading[i] = single(heading[i] + slime.rotation_angle)
    for i, draw in zip(weakest, slime.rng.random(len(weakest)) if weakest else []):
        heading[i] = single(heading[i] + (slime.rotation_angle if draw < 0.5 else -slime.rotation_angle))
    slime.pos = np.array(list(zip(y, x)), dtype=np.float32)
    slime.heading = np.array(heading, dtype=np.float32)
    slime.cell = np.array(cell, dtype=np.int64)
    slime._food_and_field()
    # population
    if slime.population == "fixed" or n == 0:
        return
    field = slime.field.reshape(-1)                            # the trail as it stands after this step's fading
    draw = slime.rng.random(n)
    if slime.population == "apoptosis":
        dies = [u < slime.die_rate for u in draw]
        born = [False] * n
    else:
        here = field[cell]
        born, dies, births, room = [], [], 0, max(slime.max_agents - n, 0)
        for i, u in enumerate(draw):
            if here[i] >= slime.rich * slime.deposit:
                born.append(u < slime.divide_rate and births < room)
                births += born[-1]
                dies.append(False)
            else:
                born.append(False)
                dies.append(here[i] < slime.sparse * slime.deposit and u < slime.die_rate)
    children = []                                             # the first free cell round each parent: N, E, S, W
    for i in range(n):
        if not born[i]:
            continue
        row, column = divmod(cell[i], width)
        place = -1
        for r, c in ((row - 1, column), (row, column + 1), (row + 1, column), (row, column - 1)):
            if not torus and not (0 <= r < height and 0 <= c < width):
                continue                                       # no child is born beyond a wall
            r, c = r % height, c % width
            if not occupied[r * width + c]:
                place = r * width + c
                break
        if place >= 0:
            occupied[place] = True
            children.append(place)
    child_heading = [single(u * TWO_PI) for u in slime.rng.random(len(children))] if children else []
    keep = [i for i in range(n) if not dies[i]]
    slime.pos = np.concatenate([slime.pos[keep], np.array([divmod(c, width) for c in children], dtype=np.float32).reshape(-1, 2)])
    slime.heading = np.concatenate([slime.heading[keep], np.array(child_heading, dtype=np.float32)])
    slime.cell = np.concatenate([slime.cell[keep], np.array(children, dtype=np.int64)])
    slime.n_agents = len(keep) + len(children)


CACHE = {}


def histories(seeds, **settings):
    """trail_history for many seeds, grown side by side in separate processes (each survey once per run)."""
    seeds = tuple(seeds)
    key = (seeds, tuple(sorted((k, str(v)) for k, v in settings.items())))
    if key not in CACHE:
        with ProcessPoolExecutor(max_workers=min(len(seeds), os.cpu_count() or 1)) as pool:
            CACHE[key] = list(pool.map(partial(trail_history, **settings), seeds))
    return CACHE[key]


def at(runs, t, key):
    """One measure of every run at step ``t``."""
    return np.array([next(row for row in run[0] if row["t"] == t)[key] for run in runs])


class TestConnectedSegments:
    def test_agrees_with_a_flood_fill(self):
        rng = np.random.default_rng(0)
        for _ in range(30):
            shape = (int(rng.integers(1, 40)), int(rng.integers(1, 50)))
            mask = rng.random(shape) < rng.uniform(0.2, 0.7)
            labels, sizes = connected_segments(mask)
            assert sizes.tolist() == flood_fill(mask)
            assert sorted(np.bincount(labels.ravel())[1:].tolist(), reverse=True) == sizes.tolist()

    def test_a_diagonal_step_does_not_break_a_trail(self):
        strokes = np.zeros((12, 12), dtype=bool)
        np.fill_diagonal(strokes, True)
        strokes[5, 10] = True                                  # a lone cell
        labels, sizes = connected_segments(strokes)
        assert sizes.tolist() == [12, 1]
        assert set(np.unique(labels)) == {0, 1, 2}

    def test_a_ring_is_one_segment_with_a_hole_in_it(self):
        ring = np.zeros((20, 20), dtype=bool)
        ring[3:17, 3:17] = True
        ring[5:15, 5:15] = False
        _, sizes = connected_segments(ring)
        assert sizes.tolist() == [96]
        assert connected_segments(np.zeros((4, 4), dtype=bool))[1].size == 0


class TestTheRuler:
    """Skeleton length against the minimum spanning tree: what ``Physarum.network`` measures with."""

    def test_a_line_is_as_long_as_it_is_and_a_diagonal_is_longer(self):
        line = np.zeros((7, 9), dtype=bool)
        line[3, 1:8] = True
        diagonal = np.zeros((8, 8), dtype=bool)
        np.fill_diagonal(diagonal, True)
        assert skeleton_length(line) == 6.0
        assert skeleton_length(diagonal) == pytest.approx(7 * math.sqrt(2))

    def test_a_corner_is_two_straight_steps(self):
        """Regression (audit 2026-12-21). A diagonal was added inside every corner as well as
        the two straight steps, so an L of five cells measured 4 + sqrt(2)."""
        ell = np.zeros((7, 7), dtype=bool)
        ell[1, 1:4] = True
        ell[1:4, 3] = True
        assert skeleton(ell).sum() == 5                             # thinning leaves it alone
        assert skeleton_length(ell) == 4.0

    def test_a_thick_band_counts_once(self):
        band = np.zeros((12, 20), dtype=bool)
        band[4:8, 1:19] = True
        assert 12.0 <= skeleton_length(band) <= 18.0               # 18 cells long; thinning nibbles the ends
        assert skeleton_length(np.zeros((5, 5), dtype=bool)) == 0.0

    def test_thinning_keeps_a_ring_in_one_piece(self):
        ring = np.zeros((30, 30), dtype=bool)
        ring[4:26, 4:26] = True
        ring[10:20, 10:20] = False
        line = skeleton(ring)
        assert connected_segments(line)[1].tolist() == [line.sum()]  # still one piece ...

    def test_the_minimum_spanning_tree(self):
        assert minimum_spanning_length([(0, 0), (0, 4), (3, 0)]) == 7.0    # not 3 + 5
        assert minimum_spanning_length([(0, 0), (3, 4)]) == 5.0
        assert minimum_spanning_length([(1, 1)]) == 0.0
        corners = [(0, 0), (0, 10), (10, 0), (10, 10)]
        assert minimum_spanning_length(corners) == pytest.approx(30.0)
        assert minimum_spanning_tree([(0, 0), (0, 4), (3, 0)]) == [(0, 2), (0, 1)]    # not the diagonal
        assert minimum_spanning_tree(corners) == [(0, 1), (0, 2), (1, 3)]
        assert minimum_spanning_tree([(1, 1)]) == []
        assert minimum_spanning_length([(0, 0), (3, 4)], octile) == pytest.approx(4 + 3 * (math.sqrt(2.0) - 1.0))   # four straight, three at 45 degrees: the lattice's own tree
        assert minimum_spanning_length([(0, 0), (0, 4)], octile) == minimum_spanning_length([(0, 0), (0, 4)]) == 4.0

    def test_other_points_can_stand_in_for_the_food(self):
        slime = Physarum(n_agents=120, shape=(24, 32), seed=2)
        slime.run(40)
        assert slime.network(spots=slime.food_sites) == slime.network()            # the food's own places
        cell = np.argwhere(slime.field >= slime.deposit)[0]                         # any trail cell, and a cell far from it
        assert slime.network(spots=[cell, cell + [5, 5]], reach=0.0)["pairs"] == 1
        assert slime.network(spots=[], reach=0.0)["pairs"] == 0

    def test_which_pairs_of_food_sites_are_joined(self):
        """Three sites and a trail from the first to the second: one pair of three joined."""
        box = Physarum(n_agents=0, shape=(20, 30), food_sites=[[5, 5], [5, 25], [15, 15]])
        box.field[5, 5:26] = 20.0
        network = box.network()
        assert (network["joined"], network["pairs"], network["linked"]) == (1, 3, pytest.approx(1 / 3))
        assert network["trail_length"] == pytest.approx(20.0)
        assert network["mst_length"] == pytest.approx(2 * math.sqrt(200))   # two diagonals beat one long side
        assert network["ratio"] == pytest.approx(20 / (2 * math.sqrt(200)))
        assert (network["cells"], network["segments"]) == (21, 1)
        box.field[5, 14:17, ] = 0.0                            # cut the trail: nothing is joined any more
        assert box.network()["joined"] == 0

    def test_food_discs_are_joined_only_through_trail(self):
        """Under the Jones rules a food site is a disc of cells that keeps releasing trail: a pool
        that stands above one deposit but is no trail, so two discs are not joined until trail reaches."""
        box = Physarum(n_agents=0, shape=(20, 40), food_sites=[[10, 6], [10, 33]])   # far enough apart for their halos not to touch
        box.run(200)                                           # nobody moves; the discs fill
        assert box.field[10, 6] > box.deposit and box.field[10, 33] > box.deposit
        assert box.trail_segments(min_size=1).size == 0 and box.network()["joined"] == 0
        box.field[10, 9:30] = 0.6 * box.deposit
        assert box.network()["joined"] == 0                    # a bridge below one deposit is no trail
        box.field[10, 9:30] = 2.0 * box.deposit
        assert (box.network()["joined"], box.network()["pairs"]) == (1, 1)


class TestTheJonesRules:
    """The default rules: the scheduler of Jones (2010), Figure 3, as the web app runs it."""

    def test_defaults_are_the_web_app_s_tab(self):
        slime = Physarum()
        assert (slime.rules, slime.n_agents, slime.shape, slime.boundary, slime.population, slime.food) == (
            "jones", 4080, (240, 340), "wall", "fixed", "source")
        assert (slime.sensor_angle, slime.rotation_angle, slime.sensor_dist) == (math.pi / 4, math.pi / 4, 9.0)
        assert (slime.deposit, slime.decay, slime.diffuse, slime.food_release, slime.food_radius) == (5.0, 0.05, 0.45, 10.0, 1.0)
        assert slime.food_sites.astype(int).tolist() == [list(site) for site in APP_FOOD_SITES]
        assert all(0 <= r < 240 and 0 <= c < 340 for r, c in APP_FOOD_SITES)        # all five inside the box
        assert slime.field.dtype == np.float32 and slime.pos.dtype == np.float32     # single precision, as the app stores them

    def test_unknown_options_are_rejected(self):
        for option in ("rules", "update", "boundary", "food", "population"):
            with pytest.raises(ValueError, match=option):
                Physarum(10, (20, 20), **{option: "nonsense"})
        with pytest.raises(ValueError, match="one at a time"):
            Physarum(10, (20, 20), update="parallel")            # the Jones rules have no parallel variant

    def test_scatter_puts_one_agent_in_each_cell(self):
        slime = Physarum(n_agents=300, shape=(50, 70), seed=4)
        assert len(set(slime.cell.tolist())) == 300 and np.array_equal(slime.pos[:, 0] * 70 + slime.pos[:, 1], slime.cell)
        before = slime.cell.copy()
        slime.scatter()
        assert not np.array_equal(before, slime.cell) and len(set(slime.cell.tolist())) == 300
        assert ((slime.heading >= 0) & (slime.heading < TWO_PI)).all()

    def test_agents_never_share_a_cell_and_never_leave_a_walled_box(self):
        slime = Physarum(n_agents=4000, shape=(60, 80), seed=2)
        for _ in range(400):
            slime.step()
        assert len(set(slime.cell.tolist())) == 4000
        assert ((slime.pos[:, 0].round() >= 0) & (slime.pos[:, 0].round() < 60)).all()
        assert ((slime.pos[:, 1].round() >= 0) & (slime.pos[:, 1].round() < 80)).all()
        torus = Physarum(n_agents=4000, shape=(60, 80), boundary="torus", seed=2)
        for _ in range(400):
            torus.step()
        assert len(set(torus.cell.tolist())) == 4000

    def test_a_stuck_agent_leaves_no_trail_and_turns_to_a_random_heading(self):
        box = Physarum(n_agents=0, shape=(16, 16), food_sites=[], population="fixed")
        box.n_agents, box.cell = 2, np.array([34, 35], dtype=np.int64)
        box.pos = np.array([[2.0, 2.0], [2.0, 3.0]], dtype=np.float32)       # the second blocks the first
        box.heading = np.array([0.0, 0.0], dtype=np.float32)
        box.rng = np.random.default_rng(0)
        turn = np.random.default_rng(0).random()
        box._motor()                                           # in index order, as after the shuffle
        assert box.cell.tolist() == [34, 36]                   # the first stays, the second steps on ...
        assert box.field[2, 2] == 0.0 and box.field[2, 4] == 5.0          # ... so only the second laid trail
        assert box.heading[0] == pytest.approx(turn * TWO_PI, abs=1e-6) and box.heading[1] == 0.0

    def test_an_agent_turns_toward_the_stronger_smell(self):
        box = Physarum(n_agents=0, shape=(16, 16), food_sites=[], population="fixed")
        box.n_agents, box.cell = 3, np.array([85, 86, 98], dtype=np.int64)
        box.pos = np.array([[5.0, 5.0], [5.0, 6.0], [6.0, 2.0]], dtype=np.float32)
        box.heading = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        box.rng = np.random.default_rng(0)
        box.field[0, 11] = 10.0                                # the first agent's right-hand sensor, clipped to the wall
        box.field[0, 12] = box.field[11, 12] = 10.0          # the second's right and left sensors: level, both above its front
        box._sensory()
        assert box.heading[0] == pytest.approx(-math.pi / 4, abs=1e-6)     # right stronger than left and front: turn right
        toss = np.random.default_rng(0).random() < 0.5
        assert box.heading[1] == pytest.approx(math.pi / 4 if toss else -math.pi / 4, abs=1e-6)   # front weakest, sides level: a coin toss
        assert box.heading[2] == 0.0                                        # nothing to smell: keep going
        assert box.rng.random() == np.random.default_rng(0).random(2)[1]    # one draw, for the coin toss

    @pytest.mark.parametrize("boundary, population, kw", (
            ("torus", "fixed", {}), ("wall", "fixed", {}), ("wall", "apoptosis", {"die_rate": 0.01}),
            ("torus", "apoptosis", {"die_rate": 0.02}), ("wall", "adapt", {"divide_rate": 0.3, "die_rate": 0.01, "rich": 0.2}),
            ("torus", "adapt", {"divide_rate": 0.3, "die_rate": 0.02, "rich": 0.2, "max_agents": 240})))
    def test_the_vectorized_path_is_what_the_app_s_loop_does(self, boundary, population, kw):
        """Every agent's move depends on whether an earlier agent has stepped into its target cell.
        The vectorized path settles that in passes; it must land exactly where the one-at-a-time
        loop lands, bit for bit, births and deaths included."""
        n = 90 if population == "adapt" else 150
        fast = Physarum(n, (14, 18), boundary=boundary, population=population, seed=7, food_sites=[[4, 5], [10, 12]], **kw)
        by_hand = Physarum(n, (14, 18), boundary=boundary, population=population, seed=7, food_sites=[[4, 5], [10, 12]], **kw)
        for _ in range(300):
            fast.step()
            jones_loop(by_hand)
            assert np.array_equal(fast.pos, by_hand.pos) and np.array_equal(fast.heading, by_hand.heading)
            assert np.array_equal(fast.cell, by_hand.cell) and fast.n_agents == by_hand.n_agents
            assert np.array_equal(fast.field.view(np.uint32), by_hand.field.view(np.uint32))
            assert fast.rng.random() == by_hand.rng.random()                # the same random numbers, all of them
        assert fast.n_agents > 0

    def test_a_wall_holds_the_pheromone_in_and_a_torus_wraps_it_round(self):
        for boundary, far_corner in (("wall", 0.0), ("torus", 4.275000095367432)):
            box = Physarum(n_agents=0, shape=(10, 10), food_sites=[], boundary=boundary)
            box.field[0, 0] = 90.0
            box.step()
            assert box.field[-1, -1] == pytest.approx(far_corner)      # 0.45 * (90 / 9) * (1 - 0.05) round the corner
            assert box.field[1, 1] == pytest.approx(4.275000095367432)        # the diagonal neighbour gets the same share

    def test_the_state_is_what_the_app_computes(self):
        """40 agents on 24 x 32 for 250 steps. The web app's own code, run in Node on the same
        random numbers, ends in this state; tools/check_web_app.py repeats that on larger colonies."""
        slime = Physarum(n_agents=40, shape=(24, 32), food_sites=SITES, seed=1)
        slime.run(250)
        assert checksum(slime) == JONES_CHECKSUM
        assert len(set(slime.cell.tolist())) == 40

    def test_food_keeps_releasing_while_the_trail_fades(self):
        """A food site is a constant source: its cells settle where release and decay balance, whatever
        happened on the trail around them."""
        quiet = Physarum(n_agents=0, shape=(20, 20), food_sites=[[10, 10]])
        quiet.run(300)
        settled = quiet.field[10, 10]
        assert settled == pytest.approx(FOOD_CELL_STANDS_AT, rel=1e-3) and settled > 3 * quiet.deposit
        loud = Physarum(n_agents=0, shape=(20, 20), food_sites=[[10, 10]])
        loud.field[:] = 0.0
        loud.field[10, :] = 500.0
        loud.run(300)
        assert loud.field[10, 10] == pytest.approx(settled)            # the old trail has faded; the site has not


FOOD_CELL_STANDS_AT = 58.37868118286133   # what one cell of a food disc holds once release and decay balance
JONES_CHECKSUM = "9d1ba08d4bb75830f08b028716618a034fbad1894e9cf5a5351e2b8fe8d4e849"


class TestTheTrailRules:
    """The lab's first rules (``rules="trail"``), kept so the old runs can be repeated."""

    def test_old_rules_are_the_app_until_2026_12(self):
        slime = Physarum(6000, (200, 200), food_sites=old_food_sites((200, 200)), **OLD_RULES)
        assert (slime.rules, slime.update, slime.boundary, slime.food, slime.population) == ("trail", "sequential", "wall", "deposit", "fixed")
        assert (slime.deposit, slime.decay, slime.sensor_dist, slime.sensor_angle, slime.jitter) == (3.0, 0.09, 9.0, 0.45, 0.1)
        assert old_food_sites((200, 200)).astype(int).tolist() == [[70, 35], [141, 76], [58, 111]]

    def test_the_old_state_is_still_what_it_was(self):
        slime = Physarum(n_agents=40, shape=(24, 32), food_sites=SITES, seed=1, **OLD_RULES)
        slime.run(250)
        assert checksum(slime) == "9c6b640ebb5647aad53645f75efe9a524c548476d9febece13369a960f3e308b"
        assert slime.pos[0].tolist() == pytest.approx([1.9191225, 16.255198], abs=1e-6)
        assert slime.heading[0] == pytest.approx(1.555852, abs=1e-7)

    def test_sequential_update_is_what_the_by_hand_loop_does(self):
        """The vectorized path re-decides only the agents that smell a fresh deposit; it must land
        exactly where moving the agents one at a time lands, bit for bit."""
        for n, shape, sites, update, boundary, steps in (
                (120, (30, 40), None, "sequential", "wall", 120), (400, (50, 50), [[25, 25], [10, 40], [40, 10]], "sequential", "wall", 150),
                (800, (12, 300), None, "sequential", "torus", 120)):           # a narrow box: everyone crosses the walls
            rules = dict(OLD_RULES, update=update, boundary=boundary)
            fast = Physarum(n_agents=n, shape=shape, seed=3, food_sites=sites, **rules)
            by_hand = Physarum(n_agents=n, shape=shape, seed=3, food_sites=sites, **rules)
            for _ in range(steps):
                fast.step()
                by_hand._agents_loop()
                by_hand._food_and_field()
            assert fast.time == by_hand.time == steps
            assert np.array_equal(fast.pos, by_hand.pos) and np.array_equal(fast.heading, by_hand.heading)
            assert np.array_equal(fast.field.view(np.uint32), by_hand.field.view(np.uint32))

    def test_only_traffic_leaves_a_trail(self):
        """One deposit is gone from a cell within a step or two: reaching the threshold takes traffic."""
        walker = Physarum(n_agents=1, shape=(60, 60), food_sites=[], seed=0, **OLD_RULES)
        walker.pos[:] = [30.0, 10.0]
        walker.heading[:] = 0.0
        walker.jitter = 0.0
        walker.run(40)
        assert walker.time == 40 and walker.trail_segments().size == 0

    def test_a_food_pool_is_not_a_trail_but_a_trail_through_a_site_is_whole(self):
        sites = Physarum(n_agents=0, shape=(60, 60), food_sites=[[30, 30], [5, 5]], **OLD_RULES)
        sites.run(600)
        assert sites.field[30, 30] > sites.deposit             # each site keeps a pool around itself ...
        assert sites.trail_segments().size == 0                # ... which is not a trail
        sites.field[:] = 0.0
        sites.food_sites = np.array([[30.0, 30.0]])
        sites.field[30, 10:50] = 20.0
        assert sites.trail_segments().tolist() == [40.0]       # a trail passing through a site is one trail

    def test_where_the_agents_are(self):
        slime = Physarum(n_agents=2000, shape=(100, 100), food_sites=[[50, 50]], seed=1, **OLD_RULES)
        scattered = 7 / 100                                     # a band seven cells wide, by chance
        assert slime.on_densest_band() == pytest.approx(scattered, abs=0.02)
        assert slime.near_food() == pytest.approx(np.pi * 6 ** 2 / 100 ** 2, abs=0.01)
        slime.pos[:] = [48.0, 52.0]                             # one cluster, four cells from the site
        assert slime.on_densest_band() == 1.0 and slime.near_food() == 1.0
        assert Physarum(n_agents=0, shape=(20, 20), food_sites=[]).on_densest_band() == 0.0


class TestHistory:
    def test_history_records_the_network_every_few_steps(self):
        history, images = trail_history(3, steps=500, every=250, snapshots=(500,), n_agents=500, shape=(60, 60))
        assert [row["t"] for row in history] == [250, 500]
        assert set(history[0]) == {"t", "trail_cells", "trails", "on_densest_band", "near_food", "joined", "pairs", "linked",
                                   "trail_length", "mst_length", "ratio", "cells", "segments", "agents"}
        assert (history[0]["pairs"], history[0]["agents"]) == (10, 500)
        assert list(images) == [500] and images[500].shape == (60, 60)
        assert images[500].min() >= 0.0 and images[500].max() > 0.0 and np.isfinite(images[500]).all()

    def test_jones_s_tightening_removes_agents_then_strengthens_the_food(self):
        out = jones_tightening(0, formed=100, agents_left=45, after=50, n_agents=50, shape=(40, 40))
        assert set(out) == {"agents", "before", "after"} and out["agents"] <= 45            # agents were removed ...
        assert out["before"]["agents"] == out["after"]["agents"] == out["agents"]           # ... and no more after that
        assert out["after"]["cells"] > out["before"]["cells"]                               # the stronger food spreads

    def test_the_control_grows_the_same_colony_with_and_without_food(self):
        rows = food_control(3, steps=200, every=100, shape=(40, 40), n_agents=80)
        assert [row["t"] for row in rows] == [100, 200] and set(rows[0]) == {"t", "with food", "without food"}
        keys = {"linked", "linked_x4", "coverage", "largest", "ratio", "cells", "points_linked"}
        assert all(set(row[name]) == keys for row in rows for name in ("with food", "without food"))
        plain, _ = trail_history(3, steps=200, every=100, shape=(40, 40), n_agents=80)
        assert [row["with food"]["linked"] for row in rows] == [row["linked"] for row in plain]   # its fed colony is the usual one
        assert all(0.0 <= row["without food"][key] <= 1.0 for row in rows for key in ("linked", "linked_x4", "points_linked"))
        assert all(row["without food"]["cells"] > 0 for row in rows)


@slow
class TestWhatJoinsTheFood:
    """The survey behind notebook 09's first section and the README's numbers: twenty seeds
    (ten for Jones's random removal), 6,000 steps each, in the 200 x 200 box. The question
    the lab used to answer wrongly is whether a slime-mould network links its food and stays."""

    SEEDS = range(20)
    TIMES = (1000, 3000, 6000)
    DEFAULTS = dict(steps=6000, every=1000, n_agents=2000, **BOOK)
    OLD = dict(DEFAULTS, n_agents=6000, food_sites=old_food_sites((200, 200)), **OLD_RULES)
    ADAPT = dict(DEFAULTS, population="adapt", max_agents=8000)
    REMOVAL = dict(DEFAULTS, n_agents=20000, population="apoptosis", boundary="torus")
    APP = dict(steps=6000, every=1000)                         # the web app's tab: 4,080 agents on 240 x 340

    def medians(self, runs, key, times=TIMES):
        return [round(float(np.median(at(runs, t, key))), 2) for t in times]

    def test_the_defaults_link_every_pair_in_every_seed_at_every_time(self):
        runs = histories(self.SEEDS, **self.DEFAULTS)
        for t in self.TIMES:
            assert (at(runs, t, "linked") == 1.0).all() and (at(runs, t, "joined") == 10).all()
            assert (at(runs, t, "agents") == 2000).all()                    # nothing divides, nothing dies

    def test_the_linked_network_keeps_thinning(self):
        runs = histories(self.SEEDS, **self.DEFAULTS)
        assert self.medians(runs, "ratio") == [5.26, 3.48, 2.79]             # against the minimum spanning tree
        assert [int(np.median(at(runs, t, "trail_cells"))) for t in self.TIMES] == [8562, 6272, 5290]
        for earlier, later in ((1000, 3000), (3000, 6000)):
            assert (at(runs, later, "trail_cells") < at(runs, earlier, "trail_cells")).all()   # forty falls in forty chances
            assert (at(runs, later, "ratio") < at(runs, earlier, "ratio")).all()
        for t, ones in ((1000, 14), (3000, 12), (6000, 12)):                 # one trail of ten cells or more
            assert (at(runs, t, "trails") == 1).sum() == ones
        assert at(runs, 1000, "trails").max() == 3 and at(runs, 6000, "trails").max() == 5
        assert at(runs, 6000, "ratio").min() > 2.0                          # and never comes near a tree

    def test_twelve_thousand_steps_do_not_change_the_verdict(self):
        runs = histories(self.SEEDS, steps=12000, every=2000, n_agents=2000, **BOOK)
        for t in range(2000, 12001, 2000):
            assert (at(runs, t, "linked") == 1.0).all()
        assert self.medians(runs, "ratio", (6000, 8000, 10000, 12000)) == [2.79, 2.50, 2.44, 2.39]
        assert [int(np.median(at(runs, t, "trail_cells"))) for t in (6000, 12000)] == [5290, 4662]
        for earlier, later, falls in ((6000, 8000, 20), (8000, 10000, 19), (10000, 12000, 16)):
            assert (at(runs, later, "ratio") < at(runs, earlier, "ratio")).sum() == falls    # slower and slower
        assert at(runs, 12000, "ratio").min() > 1.9                         # 1.94: still not a tree

    def test_the_lab_s_first_rules_join_nothing(self):
        runs = histories(self.SEEDS, **self.OLD)
        for t in self.TIMES:
            assert (at(runs, t, "linked") == 0.0).all() and (at(runs, t, "joined") == 0).all()
        assert self.medians(runs, "ratio") == [2.15, 1.93, 1.76]
        assert [int(np.median(at(runs, t, "trail_cells"))) for t in self.TIMES] == [3328, 2734, 2719]
        assert [int(np.median(at(runs, t, "trails"))) for t in self.TIMES] == [3, 2, 2]
        assert (at(runs, 3000, "trail_cells") < at(runs, 1000, "trail_cells")).sum() == 17

    def test_dividing_on_rich_trail_and_dying_on_sparse_carpet_the_box(self):
        runs = histories(self.SEEDS, **self.ADAPT)
        for t in self.TIMES:
            assert (at(runs, t, "linked") == 1.0).all() and (at(runs, t, "agents") == 8000).all()     # joined, at the cap
        assert self.medians(runs, "ratio") == [6.46, 5.69, 5.62]
        assert int(np.median(at(runs, 6000, "trail_cells"))) == 11050                     # 28% of the box
        assert (at(runs, 6000, "trail_cells") > 40000 / 4).all()                          # a quarter of the box, in every seed

    def test_jones_s_random_removal_keeps_the_food_joined_while_the_colony_shrinks(self):
        runs = histories(range(10), **self.REMOVAL)
        for t in self.TIMES:
            assert (at(runs, t, "linked") == 1.0).all()
        for earlier, later in ((1000, 3000), (3000, 6000)):
            assert (at(runs, later, "trail_cells") < at(runs, earlier, "trail_cells")).all()
        assert [int(np.median(at(runs, t, "agents"))) for t in self.TIMES] == [15550, 9437, 4468]
        assert self.medians(runs, "ratio") == [7.20, 6.03, 4.12]

    def test_the_web_app_s_own_tab(self):
        runs = histories(self.SEEDS, **self.APP)
        for t in self.TIMES:
            assert (at(runs, t, "linked") == 1.0).all() and (at(runs, t, "agents") == 4080).all()
        assert self.medians(runs, "ratio") == [7.74, 5.02, 3.91]
        assert [int(np.median(at(runs, t, "trail_cells"))) for t in self.TIMES] == [17708, 12863, 10448]
        assert at(runs, 6000, "trails").max() == 3

    def test_jones_s_tightening_does_not_tighten(self):
        with ProcessPoolExecutor(max_workers=5) as pool:
            out = list(pool.map(partial(jones_tightening, shape=(200, 200), n_agents=2000), range(5)))
        assert [r["agents"] for r in out] == [598, 583, 591, 600, 588]
        assert [round(r["before"]["ratio"], 2) for r in out] == [2.35, 2.44, 2.55, 2.51, 2.03]
        assert [round(r["after"]["ratio"], 2) for r in out] == [2.41, 2.37, 2.15, 2.16, 1.91]
        assert all(r["after"]["joined"] == r["after"]["pairs"] == 10 for r in out)            # still joined ...
        assert all(r["after"]["ratio"] > 1.9 for r in out)                                   # ... and nowhere near a tree

    def test_the_control_a_mesh_without_food_that_food_pulls_through_the_sites(self):
        with ProcessPoolExecutor(max_workers=10) as pool:
            control = list(pool.map(partial(food_control, steps=6000, every=1000, n_agents=2000, **BOOK), range(20)))

        def gather(name, key, middle):
            return [round(float(middle([next(r for r in run if r["t"] == t)[name][key] for run in control])), 3) for t in self.TIMES]

        assert gather("with food", "linked", np.mean) == [1.0, 1.0, 1.0]
        assert gather("without food", "linked", np.mean) == [0.1, 0.045, 0.04]       # the mesh alone misses the five places
        assert gather("with food", "points_linked", np.mean) == [1.0, 1.0, 0.96]     # but joins any five trail cells, food or not
        assert gather("without food", "points_linked", np.mean) == [1.0, 1.0, 1.0]
        assert gather("with food", "linked_x4", np.mean) == gather("without food", "linked_x4", np.mean) == [0.0, 0.0, 0.0]
        assert gather("with food", "coverage", np.median) == [0.214, 0.157, 0.132]    # the same mesh either way
        assert gather("without food", "coverage", np.median) == [0.206, 0.142, 0.12]
        assert gather("with food", "ratio", np.median) == [5.263, 3.478, 2.792]
        assert gather("without food", "ratio", np.median) == [5.034, 3.143, 2.566]
        assert all(row[name]["largest"] >= 0.9 for run in control for row in run for name in ("with food", "without food"))   # one piece

    def test_the_web_app_s_own_tab_draws_the_same_mesh_without_food(self):
        with ProcessPoolExecutor(max_workers=20) as pool:                      # the tab itself: 240 x 340, 4,080 agents
            control = list(pool.map(partial(food_control, steps=6000, every=1000), range(20)))

        def gather(name, key, middle):
            return [round(float(middle([next(r for r in run if r["t"] == t)[name][key] for run in control])), 3) for t in self.TIMES]

        assert gather("with food", "linked", np.mean) == [1.0, 1.0, 1.0]
        assert gather("without food", "linked", np.mean) == [0.105, 0.065, 0.055]
        assert gather("with food", "points_linked", np.mean) == gather("without food", "points_linked", np.mean) == [1.0, 1.0, 1.0]
        assert gather("with food", "linked_x4", np.mean) == gather("without food", "linked_x4", np.mean) == [0.0, 0.0, 0.0]
        assert gather("with food", "coverage", np.median) == [0.217, 0.158, 0.128]     # the same mesh, either way
        assert gather("without food", "coverage", np.median) == [0.215, 0.157, 0.125]
        assert gather("with food", "ratio", np.median) == [7.745, 5.023, 3.909]
        assert gather("without food", "ratio", np.median) == [7.666, 5.043, 3.842]



class SmellFirst(Physarum):
    """The same colony with Jones's two stages the other way round, as his 2011 paper describes them."""

    def step(self):
        self._shuffle()
        self._sensory()
        self._motor()
        self._food_and_field()
        self._population()
        return self.field


def _mesh(job):
    colony, seed = job
    slime = colony(seed=seed)
    slime.run(3000)
    net = slime.network()
    return net["linked"], net["ratio"]


@slow
def test_the_mesh_is_the_same_whichever_stage_goes_first():
    seeds = range(8)
    with ProcessPoolExecutor(max_workers=8) as pool:
        moved, smelled = (np.array(list(pool.map(_mesh, [(colony, s) for s in seeds]))) for colony in (Physarum, SmellFirst))
    assert moved[:, 0].mean() == 1.0 and smelled[:, 0].mean() >= 0.9          # over twenty seeds: 1.00 and 0.98
    gap = moved[:, 1].mean() - smelled[:, 1].mean()
    assert not np.array_equal(moved, smelled) and abs(gap) < 0.4              # 5.05 and 5.04 over twenty seeds, sd 0.35 a seed


class TestTheFlowModel:
    """Tero, Kobayashi and Nakagaki's (2007) tubes on small graphs, where the answer is known."""

    def test_two_sites_on_a_row_are_joined_by_a_straight_line(self):
        flow = physarum_flow((21, 61), [(10, 10), (10, 50)], steps=60)
        assert flow.measure() == {"length": 40.0, "mst_length": 40.0, "ratio": 1.0, "lattice_tree": 40.0, "lattice_ratio": 1.0,
                                  "edges_kept": 40, "edges": 4880, "kept_fraction": 40 / 4880}
        assert flow.time == 60.0 and flow.segments().shape == (40, 2, 2)

    def test_in_the_paper_s_maze_the_long_way_closes(self):
        maze = nx.Graph()
        maze.add_edges_from([(0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6), (6, 7), (7, 3)])   # two ways from 0 to 3
        flow = physarum_flow(maze, [0, 3], steps=60)
        alive = flow.kept()
        assert sorted(zip(flow.head[alive].tolist(), flow.tail[alive].tolist())) == [(0, 1), (1, 2), (2, 3)]
        assert (flow.measure()["edges_kept"], flow.measure()["length"]) == (3, 3.0)

    def test_above_mu_one_the_wider_start_can_beat_the_shorter_path(self):
        """Two ways round a ring, lengths 1 and 1.1. The paper's section 5.2: at mu = 1 the short way always wins; at mu = 1.2
        the long way wins when the short one starts below (1 / 1.1)^(mu / (mu - 1)) = 0.564 of its conductivity."""
        ring = nx.Graph()
        for node, length in ((1, 0.5), (3, 0.55)):
            ring.add_edge(0, node, length=length)
            ring.add_edge(node, 2, length=length)

        def survivor(mu, short):
            start = physarum_flow(ring, [0, 2], steps=0)
            initial = np.where(start.length < 0.52, short, 1.0)
            flow = physarum_flow(ring, [0, 2], mu=mu, steps=4000, dt=0.1, initial=initial)
            return sorted(set(flow.length[flow.kept()].tolist()))

        assert survivor(1.2, 0.58) == [0.5] and survivor(1.2, 0.55) == [0.55]
        assert survivor(1.0, 0.58) == survivor(1.0, 0.2) == [0.5]

    def test_without_two_sites_every_tube_closes(self):
        for sites in ([], [(5, 5)]):
            flow = physarum_flow((20, 20), sites, steps=20)
            assert flow.measure()["edges_kept"] == 0 and flow.conductivity.max() < 1e-6

    def test_the_seed_only_sets_where_the_tubes_start(self):
        sites = food_layout((20, 20))
        first = physarum_flow((20, 20), sites, steps=0, seed=1).conductivity
        assert np.array_equal(first, physarum_flow((20, 20), sites, steps=0, seed=1).conductivity)
        assert not np.array_equal(first, physarum_flow((20, 20), sites, steps=0, seed=2).conductivity)   # the paper: uniform in [0.5, 1]
        assert first.min() >= 0.5 and first.max() <= 1.0
        with pytest.raises(ValueError):
            physarum_flow((20, 20), [(5, 5), (25, 5)])
        with pytest.raises(ValueError):
            physarum_flow((20, 20), sites, initial=[1.0, 2.0])

    def test_it_only_ever_shrinks(self):
        flow = physarum_flow((64, 64), food_layout((64, 64)), steps=60, every=20)
        assert [row["t"] for row in flow.history] == [0.0, 20.0, 40.0, 60.0]
        lengths = [row["length"] for row in flow.history]
        assert lengths[0] > lengths[1] > lengths[2] > lengths[3] and lengths[-1] == flow.measure()["length"]
        first = flow.history[0]
        assert 1.0 < first["lattice_tree"] / first["mst_length"] < 1.2 and first["ratio"] > 100       # all 16,002 tubes at t = 0


class TestTheSweepRecord:
    """What tools/physarum_sweep.py recorded, which is what notebook 09's sweep table prints."""

    def test_the_record_says_what_the_notebook_prints(self):
        sweep = physarum_sweep.load()
        results = sweep["results"]
        assert (len(results), sweep["seeds"], list(sweep["times"]), tuple(sweep["book"]["shape"])) == (243, 5, [1000, 3000, 6000], (200, 200))
        assert all(row["seeds"] == 5 and len(row["linked"]) == len(row["whole"]) == len(row["ratio"]) == 3 for row in results.values())
        names = {name for name, _, _ in physarum_sweep.settings()}
        assert names == set(results)

        def good(setting):
            return min(results[setting]["linked"]) >= 0.8

        def share(factor, level):                           # a rounded percentage, as the notebook prints it
            return round(100 * float(np.mean([good(s) for s in results if results[s]["levels"][factor] == level])))

        assert sum(good(s) for s in results) == 82
        assert sum(min(results[s]["linked"]) == 1.0 for s in results) == 57              # every pair in every seed
        assert [share("decay", level) for level in sweep["levels"]["decay"]] == [83, 19, 0]
        assert [share("sensor_angle", level) for level in sweep["levels"]["sensor_angle"]] == [43, 40, 19]
        for factor in physarum_sweep.FACTORS:
            if factor != "decay":
                assert all(19 <= share(factor, level) <= 43 for level in sweep["levels"][factor])
        assert all(results[s]["linked"] == [0.0, 0.0, 0.0] for s in results if results[s]["levels"]["decay"] == "0.2")
        best = sorted((s for s in results if min(results[s]["linked"]) == 1.0), key=lambda s: results[s]["ratio"][2])[:5]
        assert best[0] == "sensor_angle=67.5°_rotation_angle=67.5°_sensor_dist=15_deposit=2.5_decay=0.05"
        assert [round(results[s]["ratio"][2], 2) for s in best] == [1.84, 2.10, 2.11, 2.21, 2.27]     # rerun 2026-12-21, new ruler
        assert [results[s]["levels"]["sensor_dist"] for s in best] == ["15", "15", "9", "15", "15"]
        typical = results[physarum_sweep.name(physarum_sweep.TYPICAL)]
        assert typical["linked"] == [1.0, 1.0, 1.0] and round(typical["ratio"][2], 2) == 2.80


@slow
class TestTheFlowModelOnTheLattice:
    """Notebook 09's lattice: 100 x 100, the web app's five places, 100 steps."""


    def test_five_seeds_settle_near_the_minimum_tree(self):
        with ProcessPoolExecutor(max_workers=5) as pool:
            flows = list(pool.map(partial(physarum_flow, (100, 100), food_layout((100, 100)), 1.2, 100), range(5)))
        measures = [flow.measure() for flow in flows]
        assert [m["edges_kept"] for m in measures] == [136, 143, 143, 142, 145]        # 0.35% of 39,402
        assert [m["edges"] for m in measures] == [39402] * 5 and [flow.time for flow in flows] == [100.0] * 5
        assert [round(m["length"], 1) for m in measures] == [153.8, 161.2, 161.2, 160.2, 164.1]
        assert [round(m["ratio"], 2) for m in measures] == [1.22, 1.28, 1.28, 1.27, 1.30]
        assert [round(m["lattice_ratio"], 2) for m in measures] == [1.16, 1.21, 1.21, 1.21, 1.24]

    def test_at_mu_one_it_does_not_thin_and_without_food_it_closes(self):
        one = physarum_flow((100, 100), food_layout((100, 100)), 1.0, 100).measure()
        assert one["edges_kept"] == 3054 and round(one["ratio"], 2) == 29.04
        assert physarum_flow((100, 100), [], 1.2, 100).measure()["edges_kept"] == 0
