"""Physarum — slime-mold trail networks (Jones 2010).

A population of point agents on a trail of chemoattractant. Each agent smells
the trail ahead-left, ahead and ahead-right, turns toward the strongest smell,
steps forward and deposits; the trail diffuses and fades. The real organism
links its food sources with a network of tubes that settles on short routes
(Nakagaki, Yamada & Tóth 2000; Tero et al. 2010). With Jones's (2010) rules
and constant food sources this one keeps its food joined too. That is less
than it sounds: the agents weave a connected mesh whether or not there is
food, and the food only pulls the mesh through the sources (``food_control``
measures that). Nor does the trail shorten to anything like an efficient
tree; that is the work of the tubes in ``physarum_flow``. Notebook 09
measures all of it.

Two sets of rules live here.

``rules="jones"`` (the default, and the web app's) is the scheduler of Jones
(2010), Figure 3:

- one agent per cell. An agent that finds its next cell taken stays where it
  is, lays no trail and picks a direction at random;
- every agent tries to move first, in a fresh random order each step, *then*
  every agent smells and turns ``rotation_angle`` toward the stronger side;
  facing the weakest of the three smells, it turns left or right at random.
  There is no other jitter. Jones (2011, Natural Computing 10, 1345-1369)
  describes the same two stages with smelling first; the 2010 text could not
  be reopened to check its order, and ``tests/test_physarum.py`` finds the
  same mesh either way;
- the trail moves 45 % toward its 3 × 3 mean and then fades by ``decay``.
  Jones gives the kernel (a 3 × 3 mean) and the decay, not the share; with
  45 % a trail that one agent crosses every step holds just over one deposit,
  which is what the ruler below counts as trail.

``rules="trail"`` is what this module and the app ran before: agents may share
a cell, each one smells, turns by ``sensor_angle``, moves and deposits before
the next one smells, with a little random jitter. It grows a network that thins
to a few straight trails and never links the food. ``OLD_RULES`` with
``old_food_sites`` reproduce those runs bit for bit.

Options common to both:

- ``food="source"``: each food site is a small disc of cells that releases
  ``food_release`` pheromone into the trail every step, for good, so it stays
  strong while the trail round it fades. Jones projects his stimulus pixels
  into the trail the same way, as stimulus × weight. ``food="deposit"`` is the
  old single cell releasing ``deposit * food_rate``.
- ``population="fixed"``; ``"apoptosis"`` removes each agent every step with
  probability ``die_rate`` and never replaces it (Jones 2010, section 4.2,
  starts from a half-full box this way); ``"adapt"`` lets an agent standing on
  trail worth ``rich`` deposits divide with probability ``divide_rate`` and one
  on trail worth less than ``sparse`` deposits die with probability
  ``die_rate``. The last is not Jones's: his paper never changes a population
  by the state of the trail, and notebook 09 finds it does not join the food.
- ``boundary="wall"`` keeps the trail and, under the Jones rules, the agents
  in the box (an agent may stand up to half a cell past an edge so long as the
  cell it rounds to is inside); ``"torus"`` wraps both round to the far side.
- ``update="sequential"|"parallel"`` is read by the trail rules only.

The agents and the field are held in single precision, as the web app holds
them, and every sum is made in the app's order, so ``tools/check_web_app.py``
can replay the app's random numbers through this class and compare trail maps
cell for cell.

A cell counts as trail when it holds at least one deposit; ``trail_segments``
counts trails, ``Physarum.network`` measures which food sites they join and how
long they are against the minimum spanning tree of the sites.
"""

from __future__ import annotations

import math

import numpy as np

TWO_PI = 2.0 * np.pi
DEGREE = math.pi / 180.0
ORDER_BITS = 17                                  # a 32-bit random-order key and an agent's number fit one double

# The web app's food sites, as (row, column) in its 240 × 340 box.
APP_FOOD_SITES = ((85, 60), (170, 130), (70, 190), (204, 70), (216, 180))

# What the lab ran before the Jones rules: with old_food_sites it gives the
# old runs bit for bit.
OLD_RULES = dict(
    rules="trail", sensor_angle=0.45, deposit=3.0, decay=0.09, diffuse=0.45, jitter=0.1,
    food="deposit", food_rate=3.0, population="fixed",
)


def food_layout(shape, sites=APP_FOOD_SITES):
    """The app's food sites at the same places in a box of any size: a (k, 2) array of (row, column)."""
    height, width = shape
    return np.array([(height * r / 240, width * c / 340) for r, c in sites], dtype=float)


def old_food_sites(shape):
    """The three food sites the lab used before the two others were brought back into the box."""
    return food_layout(shape, APP_FOOD_SITES[:3])


class Physarum:
    """A slime-mold colony on a pheromone field.

    Parameters
    ----------
    n_agents, shape:
        Population size and field size (rows, columns). ``n_agents=None``
        gives one agent in twenty cells under the Jones rules (the small
        population of Jones's food-source experiments) and 25,000 under the
        trail rules.
    food_sites:
        (k, 2) food sites as (row, column). Default: the web app's five.
    rules, update, boundary, food, population:
        See the module docstring.
    sensor_angle:
        The angle from the front sensor to each side one (radians). Jones's
        typical values are 22.5 and 45 degrees. The trail rules also turn by it.
    rotation_angle:
        How far a Jones agent turns (radians; his typical value is 45 degrees);
        the trail rules ignore it.
    sensor_dist, step_size:
        How far ahead each sensor sits; how far each agent moves per step.
        Jones's typical sensor distance is 9 cells.
    deposit, decay, diffuse:
        Pheromone laid per step; fraction of the trail lost per step; share of
        the 3 × 3 mean that replaces the trail each step. Jones's typical
        deposit is 5 and his typical decay 0.1; the default 0.05 is from the
        range of his Figure 12 and joins the food in more seeds.
    jitter:
        Half-width of the uniform random turn the trail rules add each step.
    food_rate, food_release, food_radius:
        With ``food="deposit"``: pheromone the site's cell releases per step,
        in units of ``deposit``. With ``food="source"``: pheromone each cell
        of the disc releases per step (10 is two deposits at Jones's 5, within
        what his weights of 0.01 to 0.1 on a full-scale 8-bit stimulus give);
        and the radius of the disc in cells.
    divide_rate, die_rate, rich, sparse, max_agents:
        The population rules. ``die_rate=None`` is Jones's 0.00025 for
        ``"apoptosis"`` and 0.001 for ``"adapt"``. An agent divides on trail
        worth at least ``rich`` deposits and dies on trail worth less than
        ``sparse`` deposits (a well-fed agent never dies); the population
        never passes ``max_agents`` (four times ``n_agents`` unless given).
    """

    def __init__(
        self,
        n_agents: int | None = None,
        shape: tuple[int, int] = (240, 340),
        *,
        food_sites=None,
        rules: str = "jones",
        update: str = "sequential",
        boundary: str = "wall",
        sensor_angle: float = 45 * DEGREE,
        rotation_angle: float = 45 * DEGREE,
        sensor_dist: float = 9.0,
        step_size: float = 1.0,
        deposit: float = 5.0,
        decay: float = 0.05,          # Jones's typical 0.1 left a seed or two partly unjoined; 0.05 is in his Figure 12 too
        diffuse: float = 0.45,
        jitter: float = 0.1,
        food: str = "source",
        food_rate: float = 3.0,
        food_release: float = 10.0,
        food_radius: float = 1.0,
        population: str = "fixed",
        divide_rate: float = 0.05,
        die_rate: float | None = None,
        rich: float = 2.0,
        sparse: float = 0.3,
        max_agents: int | None = None,
        seed: int | None = None,
    ) -> None:
        for name, value, allowed in (
            ("rules", rules, ("jones", "trail")),
            ("update", update, ("sequential", "parallel")),
            ("boundary", boundary, ("wall", "torus")),
            ("food", food, ("source", "deposit")),
            ("population", population, ("fixed", "adapt", "apoptosis")),
        ):
            if value not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {value!r}")
        if rules == "jones" and update != "sequential":
            raise ValueError("the Jones rules move the agents one at a time; update is read by rules='trail' only")
        self.shape = (int(shape[0]), int(shape[1]))
        self.rules = rules
        self.update = update
        self.boundary = boundary
        self.sensor_angle = float(sensor_angle)
        self.rotation_angle = float(rotation_angle)
        self.sensor_dist = float(sensor_dist)
        self.step_size = float(step_size)
        self.deposit = float(deposit)
        self.decay = float(decay)
        self.diffuse = float(diffuse)
        self.jitter = float(jitter)
        self.food = food
        self.food_rate = float(food_rate)
        self.food_release = float(food_release)
        self.food_radius = float(food_radius)
        self.population = population
        self.divide_rate = float(divide_rate)
        self.die_rate = float(die_rate if die_rate is not None else (0.00025 if population == "apoptosis" else 0.001))
        self.rich = float(rich)
        self.sparse = float(sparse)
        self.rng = np.random.default_rng(seed)
        self.time = 0

        if n_agents is None:
            n_agents = round(self.shape[0] * self.shape[1] / 20) if rules == "jones" else 25000
        self.n_agents = int(n_agents)
        most = 2 ** ORDER_BITS - 1 if rules == "jones" else math.inf       # what the random order has room for
        self.max_agents = int(max_agents if max_agents is not None else max(min(4 * self.n_agents, most), self.n_agents))
        if max(self.n_agents, self.max_agents) > most:
            raise ValueError(f"the Jones rules take at most {most} agents")
        if self.max_agents < self.n_agents:
            raise ValueError(f"max_agents = {self.max_agents} is below the {self.n_agents} agents to start with")
        if rules == "jones" and self.n_agents > self.shape[0] * self.shape[1]:
            raise ValueError(f"{self.n_agents} agents do not fit one to a cell in a {self.shape[0]} x {self.shape[1]} box")

        if food_sites is None:
            food_sites = food_layout(self.shape)
        self.food_sites = np.asarray(food_sites, dtype=float).reshape(-1, 2)

        self.field = np.zeros(self.shape, dtype=np.float32)
        sites = self.food_sites.astype(np.int64) % self.shape
        reach = int(math.ceil(self.food_radius))
        dr, dc = np.meshgrid(np.arange(-reach, reach + 1), np.arange(-reach, reach + 1), indexing="ij")
        disc = dr ** 2 + dc ** 2 <= self.food_radius ** 2 + 1e-9
        rows = sites[:, 0, None] + dr[disc][None, :]
        columns = sites[:, 1, None] + dc[disc][None, :]
        fed = np.ones(rows.shape, dtype=bool)
        if boundary == "wall":                       # a disc stops at the wall; on a torus it goes round
            fed = (rows >= 0) & (rows < self.shape[0]) & (columns >= 0) & (columns < self.shape[1])
        self.food_cells = np.unique((rows % self.shape[0] * self.shape[1] + columns % self.shape[1])[fed])    # every cell a site feeds
        self.cell = np.zeros(self.n_agents, dtype=np.int64)                      # where each agent sits
        self.pos = np.zeros((self.n_agents, 2), dtype=np.float32)
        self.heading = np.zeros(self.n_agents, dtype=np.float32)
        self.scatter()

    # ------------------------------------------------------------------ core

    def scatter(self) -> None:
        """Place the agents at random, heading anywhere (the app's button).

        Under the Jones rules no two may share a cell: the first ``n_agents``
        cells of a shuffled list of all the cells are taken.
        """
        n = self.n_agents
        width = self.shape[1]
        if self.rules == "trail":
            u = self.rng.random(3 * n)
            columns = (u[0::3] * self.shape[1]).astype(np.float32)
            rows = (u[1::3] * self.shape[0]).astype(np.float32)
            self.pos = np.column_stack([rows, columns]).astype(np.float32)
            self.heading = ((u[2::3] * np.pi) * 2.0).astype(np.float32)
            return
        draw = self.rng.random(n).tolist()
        cells = list(range(self.field.size))
        for i in range(n):                           # the first n swaps of a Fisher-Yates shuffle
            j = i + int(draw[i] * (len(cells) - i))
            cells[i], cells[j] = cells[j], cells[i]
        self.cell = np.array(cells[:n], dtype=np.int64)
        self.pos = np.column_stack([self.cell // width, self.cell % width]).astype(np.float32)
        self.heading = (self.rng.random(n) * TWO_PI).astype(np.float32)

    def step(self) -> np.ndarray:
        """One tick of the colony; returns the field."""
        if self.rules == "jones":
            self._shuffle()
            self._motor()
            self._sensory()
        else:
            self._agents()
        self._food_and_field()
        self._population()
        return self.field

    def run(self, steps: int) -> np.ndarray:
        for _ in range(steps):
            self.step()
        return self.field

    def image(self) -> np.ndarray:
        """Log-scaled field, ready for imshow."""
        return np.log1p(self.field.astype(np.float64))

    # ------------------------------------------------------ the Jones rules

    def _shuffle(self) -> None:
        """Line the agents up in a fresh random order: Jones takes them randomly, to avoid an index-order bias.

        Each agent draws a 32-bit key; sorting ``(key, number)`` gives the same
        order in the app and here, whatever the sort does with equal keys. A
        key shifted by 17 bits and a number below 2^17 make one exact double.
        """
        n = self.n_agents
        if n < 2:
            return
        packed = np.floor(self.rng.random(n) * 4294967296.0) * 131072.0 + np.arange(n)
        order = np.argsort(packed, kind="stable")
        self.pos = self.pos[order]
        self.heading = self.heading[order]
        self.cell = self.cell[order]

    def _motor(self) -> None:
        """Motor stage: every agent tries to step forward, in this step's order.

        An agent moves unless an earlier agent has stepped onto its target cell,
        a later agent is still sitting there or, with a wall, the step would
        leave the box. Whether a later agent goes on to move does
        not matter: it is dealt with after this one. So each agent's fate
        depends only on earlier agents, and the passes below settle on the
        one-at-a-time answer: pass one assumes nobody has moved, each later
        pass re-decides everybody from where the agents have ended up so far.
        """
        n = self.n_agents
        if n == 0:
            return
        height, width = self.shape
        heading = self.heading.astype(np.float64)
        x = self.pos[:, 1].astype(np.float64)
        y = self.pos[:, 0].astype(np.float64)
        nx = x + np.cos(heading) * self.step_size
        ny = y + np.sin(heading) * self.step_size
        if self.boundary == "torus":
            nx = np.fmod(nx, float(width))
            nx = np.where(nx < 0, nx + width, nx)
            ny = np.fmod(ny, float(height))
            ny = np.where(ny < 0, ny + height, ny)
        column = np.floor(nx + 0.5).astype(np.int64)
        row = np.floor(ny + 0.5).astype(np.int64)
        target = (row % height) * width + column % width
        home = self.cell
        index = np.arange(n)
        occupied = _after(np.sort(home * n + index), target, index, n) > 0
        if self.boundary == "wall":
            occupied |= (column < 0) | (column >= width) | (row < 0) | (row >= height)
        moved = np.zeros(n, dtype=bool)
        for _ in range(1000):
            ended = np.where(moved, target, home)
            entered = _before(np.sort(ended * n + index), target, index, n) > 0
            new = ~(occupied | entered)
            if np.array_equal(new, moved):
                break
            moved = new
        else:
            raise RuntimeError("a queue of agents each following the next did not settle within 1000 passes")
        self.pos = np.column_stack([np.where(moved, ny, y), np.where(moved, nx, x)]).astype(np.float32)
        np.add.at(self.field.reshape(-1), target[moved], np.float32(self.deposit))
        self.cell = np.where(moved, target, home)
        stuck = ~moved
        count = int(stuck.sum())
        if count:
            self.heading[stuck] = (self.rng.random(count) * TWO_PI).astype(np.float32)

    def _sensory(self) -> None:
        """Sensory stage: Jones's rule, for every agent.

        Facing the strongest of the three smells, keep the heading. Facing
        the weakest, turn left or right at random. Otherwise turn toward the
        stronger side.
        """
        n = self.n_agents
        if n == 0:
            return
        height, width = self.shape
        heading = self.heading.astype(np.float64)
        x = self.pos[:, 1].astype(np.float64)
        y = self.pos[:, 0].astype(np.float64)
        field = self.field.reshape(-1)

        def smell(offset):
            angle = heading + offset
            column = np.floor(x + np.cos(angle) * self.sensor_dist + 0.5).astype(np.int64)
            row = np.floor(y + np.sin(angle) * self.sensor_dist + 0.5).astype(np.int64)
            if self.boundary == "wall":
                column = np.clip(column, 0, width - 1)
                row = np.clip(row, 0, height - 1)
            return field[(row % height) * width + column % width]

        front, left, right = smell(0.0), smell(self.sensor_angle), smell(-self.sensor_angle)
        turn = self.rotation_angle
        weakest = (front < left) & (front < right)
        keep = (front > left) & (front > right)
        new = heading.copy()
        turn_right = ~weakest & ~keep & (left < right)
        turn_left = ~weakest & ~keep & (right < left)
        new[turn_right] -= turn
        new[turn_left] += turn
        count = int(weakest.sum())
        if count:
            new[weakest] += np.where(self.rng.random(count) < 0.5, turn, -turn)
        self.heading = new.astype(np.float32)

    # ----------------------------------------------------- the trail rules

    def _sensors(self, x, y, heading):
        """The three cells each agent smells, and what the field holds there."""
        height, width = self.shape
        cells, readings = [], []
        for offset in (0.0, self.sensor_angle, -self.sensor_angle):
            angle = heading + offset
            px = np.trunc(x + self.sensor_dist * np.cos(angle)).astype(np.int64)
            py = np.trunc(y + self.sensor_dist * np.sin(angle)).astype(np.int64)
            cell = ((py + height) % height) * width + (px + width) % width
            cells.append(cell)
            readings.append(self.field.reshape(-1)[cell])
        return cells, readings

    def _turn(self, forward, left, right):
        """Straight on unless a side reads more than the front, then toward the stronger side; right if they tie."""
        sa = self.sensor_angle
        return np.where((forward >= left) & (forward >= right), 0.0, np.where(left > right, sa, -sa))

    def _move(self, turn, jitter, x, y, heading):
        """New (heading, column, row) after turning, jittering and stepping, in double precision."""
        h = heading + turn
        h = h + jitter
        px = (x + self.step_size * np.cos(h) + self.shape[1]) % self.shape[1]
        py = (y + self.step_size * np.sin(h) + self.shape[0]) % self.shape[0]
        return h, px, py

    def _drop_cells(self, px, py):
        return py.astype(np.int64) * self.shape[1] + px.astype(np.int64)

    def _agents_loop(self, jitter=None):
        """One agent at a time, in index order: the sequential rule written out in full.

        Slow (a Python loop). It is the reference the vectorized path is tested
        against, and it is also the measure of last resort if that path fails to
        settle on a step.
        """
        height, width = self.shape
        field = self.field.reshape(-1)
        if jitter is None:
            jitter = (self.rng.random(self.n_agents) - 0.5) * (2.0 * self.jitter)
        for i in range(self.n_agents):
            x, y, h = float(self.pos[i, 1]), float(self.pos[i, 0]), float(self.heading[i])
            readings = []
            for offset in (0.0, self.sensor_angle, -self.sensor_angle):
                angle = h + offset
                px = int(np.trunc(x + self.sensor_dist * np.cos(angle)))
                py = int(np.trunc(y + self.sensor_dist * np.sin(angle)))
                readings.append(field[((py + height) % height) * width + (px + width) % width])
            if readings[0] >= readings[1] and readings[0] >= readings[2]:
                turn = 0.0
            else:
                turn = self.sensor_angle if readings[1] > readings[2] else -self.sensor_angle
            h = h + turn
            h = h + jitter[i]
            x = (x + self.step_size * np.cos(h) + width) % width
            y = (y + self.step_size * np.sin(h) + height) % height
            self.pos[i, 0], self.pos[i, 1] = np.float32(y), np.float32(x)
            self.heading[i] = np.float32(h)
            cell = int(y) * width + int(x)
            field[cell] = np.float32(field[cell] + np.float32(self.deposit))

    def _agents(self):
        """Move every agent and lay down its deposit; ``sequential`` keeps the app's order.

        A sequential agent smells the deposits made earlier in the same step. Those
        matter only to an agent whose sensor sits in a cell where a lower-numbered
        agent has just landed. So: decide everybody on the field as it stood, find
        the agents that smell such a fresh deposit, re-decide them with it counted
        in, and repeat until no decision changes. Each pass is a fixed-point step
        over dependencies that run from lower to higher agent numbers only, so it
        settles on exactly what the one-at-a-time loop would have done.
        """
        n = self.n_agents
        if n == 0:
            return
        x = self.pos[:, 1].astype(np.float64)
        y = self.pos[:, 0].astype(np.float64)
        heading = self.heading.astype(np.float64)
        cells, base = self._sensors(x, y, heading)
        jitter = (self.rng.random(n) - 0.5) * (2.0 * self.jitter)
        turn = self._turn(*base)
        moved = list(self._move(turn, jitter, x, y, heading))
        if self.update == "sequential":
            try:
                self._decide_in_order(cells, base, jitter, x, y, heading, turn, moved)
            except RuntimeError:           # not reached in practice: see _decide_in_order
                self._agents_loop(jitter)
                return
        h, px, py = moved
        self.heading = h.astype(np.float32)
        self.pos = np.column_stack([py, px]).astype(np.float32)
        np.add.at(self.field.reshape(-1), self._drop_cells(px, py), np.float32(self.deposit))

    def _decide_in_order(self, cells, base, jitter, x, y, heading, turn, moved):
        """Re-decide every agent that smells a deposit laid earlier this step, until nothing changes.

        ``turn`` and ``moved`` (heading, column, row) are updated in place.
        """
        n = self.n_agents
        index = np.arange(n)
        as_it_stood = turn.copy()
        drop = self._drop_cells(moved[1], moved[2])
        for _ in range(1000):
            # the lowest-numbered agent that lands in each cell this step
            first = np.full(self.field.size, n, dtype=np.int64)
            first[drop[::-1]] = index[::-1]
            smells_fresh = np.zeros(n, dtype=bool)
            for cell in cells:
                smells_fresh |= first[cell] < index
            who = np.flatnonzero(smells_fresh)
            # every decision is rebuilt on the field as it stood; only agents that
            # smell a fresh deposit are decided again with it counted in. (An agent
            # re-decided in an earlier pass must not keep that decision if the agent
            # it smelt has since landed elsewhere.)
            decided = as_it_stood.copy()
            if who.size:
                keys = np.sort(drop * n + index)
                readings = []
                for cell, value in zip(cells, base):
                    # how many lower-numbered agents land in this sensor's cell
                    counted = np.searchsorted(keys, cell[who] * n + who, side="left") - np.searchsorted(keys, cell[who] * n, side="left")
                    fresh = value[who].copy()
                    for _ in range(int(counted.max())):      # one float32 add per deposit, as the app makes them
                        fresh[counted > 0] += np.float32(self.deposit)
                        counted -= 1
                    readings.append(fresh)
                decided[who] = self._turn(*readings)
            movers = np.flatnonzero(decided != turn)
            if movers.size == 0:
                return
            turn[movers] = decided[movers]
            h, px, py = self._move(turn[movers], jitter[movers], x[movers], y[movers], heading[movers])
            moved[0][movers], moved[1][movers], moved[2][movers] = h, px, py
            drop[movers] = self._drop_cells(px, py)
        raise RuntimeError("a chain of agents each following the next did not settle within 1000 passes")

    # ------------------------------------------------------------ the trail

    def _food_and_field(self):
        """Food sites emit; the trail becomes its 3 × 3 mean, blended, and fades."""
        if self.food == "deposit":
            food = self.food_sites.astype(np.int64) % self.shape
            np.add.at(self.field, (food[:, 0], food[:, 1]), np.float32(self.deposit * self.food_rate))

        f = self.field.astype(np.float64)
        height, width = self.shape
        if self.boundary == "wall":
            padded = np.pad(f, 1, mode="edge")
            window = [padded[dr:dr + height, dc:dc + width] for dr in (0, 1, 2) for dc in (0, 1, 2)]
        else:
            window = [np.roll(np.roll(f, dr, 0), dc, 1) for dr in (-1, 0, 1) for dc in (-1, 0, 1)]
        average = window[0].copy()                  # with a wall: summed in reading order, as the app sums
        for neighbour in window[1:]:
            average += neighbour
        average /= 9.0
        f *= 1.0 - self.diffuse
        average *= self.diffuse
        f += average
        f *= 1.0 - self.decay
        self.field = f.astype(np.float32)
        if self.food == "source":
            np.add.at(self.field.reshape(-1), self.food_cells, np.float32(self.food_release))
        self.time += 1

    def _population(self):
        """``apoptosis``: remove agents at random. ``adapt``: divide on rich trail, die on sparse trail.

        Either way every agent draws one number per step, in index order, and
        each child then draws its heading.
        """
        if self.population == "fixed":
            return
        n = self.n_agents
        if n == 0:
            return
        if self.population == "apoptosis":
            dies = self.rng.random(n) < self.die_rate
            born = np.zeros(n, dtype=bool)
        else:
            here = self.field.reshape(-1)[self.cell] if self.rules == "jones" else self._strength_underfoot()
            draw = self.rng.random(n)
            rich = here >= self.rich * self.deposit           # on rich trail an agent may divide, and never dies ...
            born = rich & (draw < self.divide_rate)
            room = max(self.max_agents - n, 0)              # the first ``room`` divisions in index order
            if int(born.sum()) > room:
                born &= (np.cumsum(born) - 1) < room
            dies = ~rich & (here < self.sparse * self.deposit) & (draw < self.die_rate)   # ... whatever ``sparse`` says
        parents = np.flatnonzero(born)
        if parents.size and self.rules == "jones":
            cells = self._first_free_cells(parents)        # a child needs a free cell next to its parent
            ok = cells >= 0
            parents, cells = parents[ok], cells[ok]
            children = np.column_stack([cells // self.shape[1], cells % self.shape[1]]).astype(np.float32)
        else:                                   # the trail rules: the child starts where the parent stands
            cells = np.zeros(parents.size, dtype=np.int64)
            children = self.pos[parents].copy()
        headings = (self.rng.random(parents.size) * TWO_PI).astype(np.float32)
        keep = ~dies
        self.pos = np.concatenate([self.pos[keep], children])
        self.heading = np.concatenate([self.heading[keep], headings])
        if self.rules == "jones":
            self.cell = np.concatenate([self.cell[keep], cells])
        self.n_agents = int(keep.sum() + parents.size)

    def _strength_underfoot(self):
        """Trail value in each agent's cell (the trail rules keep no cell index)."""
        # % because the wrap is made in double precision and stored in single: 239.999999 becomes 240.0, the first cell again.
        cells = self._drop_cells(np.trunc(self.pos[:, 1]) % self.shape[1], np.trunc(self.pos[:, 0]) % self.shape[0])
        return self.field.reshape(-1)[cells]

    def _first_free_cells(self, parents):
        """For each parent, in index order, the first free cell round it: north, east, south, west.

        A cell is taken if an agent stands in it or an earlier child has just
        been placed there, so a child's cell depends only on earlier children
        and the passes below settle on the one-at-a-time answer. With a wall,
        a cell beyond it is never free.
        """
        height, width = self.shape
        row, column = self.cell[parents] // width, self.cell[parents] % width
        options = np.column_stack([((row - 1) % height) * width + column, row * width + (column + 1) % width,
                                   ((row + 1) % height) * width + column, row * width + (column - 1) % width])
        taken = np.zeros(self.field.size, dtype=bool)
        taken[self.cell] = True
        outside = np.zeros(options.shape, dtype=bool)
        if self.boundary == "wall":
            outside = np.column_stack([row == 0, column == width - 1, row == height - 1, column == 0])
        m = parents.size
        rank = np.arange(m)
        placed = np.full(m, -1, dtype=np.int64)
        for _ in range(1000):
            keys = np.sort(np.where(placed >= 0, placed, self.field.size) * m + rank)
            earlier = _before(keys, options, rank[:, None], m)        # earlier children already in that cell
            free = ~taken[options] & ~outside & (earlier == 0)
            any_free = free.any(axis=1)
            new = np.where(any_free, options[rank, np.argmax(free, axis=1)], -1)
            if np.array_equal(new, placed):
                return new
            placed = new
        raise RuntimeError("a cluster of births did not settle within 1000 passes")

    # ------------------------------------------------------------- measuring

    def _trail_threshold(self, threshold: float | None) -> float:
        """``threshold``, or one deposit's worth when none is given."""
        if threshold is not None:
            return threshold
        if self.deposit <= 0:
            raise ValueError("agents that deposit nothing leave no ruler for the trail: give a threshold")
        return self.deposit

    def trail_segments(self, threshold: float | None = None, min_size: int = 1) -> np.ndarray:
        """Sizes of the separate trails in the field, largest first.

        A cell counts as trail when it holds at least ``threshold`` pheromone. The
        default is one deposit's worth, which a single agent does not leave behind:
        only a cell with traffic reaches it. Trails are 8-connected, so a diagonal
        step does not break one. The pool a food site keeps around itself (a source
        disc and the three cells of halo it casts at the default decay) is not a
        trail, and a run shorter than ``min_size`` cells is left out.
        """
        threshold = self._trail_threshold(threshold)
        labels, sizes = connected_segments(self.field >= threshold)
        if sizes.size == 0:
            return sizes
        pool = np.zeros(self.shape, dtype=bool)
        reach = 2 if self.food == "deposit" else int(math.ceil(self.food_radius)) + 3   # a source's halo reaches three cells further
        for r, c in self.food_sites.astype(np.int64) % self.shape:
            pool[max(r - reach, 0):r + reach + 1, max(c - reach, 0):c + reach + 1] = True
        in_a_pool = set(np.unique(labels[pool]))             # runs with a cell in a pool ...
        beyond_pools = set(np.unique(labels[~pool]))         # ... and runs with a cell outside one
        is_pool = np.array([k in in_a_pool and k not in beyond_pools for k in range(1, sizes.size + 1)])
        sizes = sizes[~is_pool]
        return sizes[sizes >= min_size]

    def network(self, threshold: float | None = None, spots=None, reach: float | None = None) -> dict:
        """How the trail joins the food sites, and how long it is.

        Two food sites count as joined when the same connected trail comes within
        1.5 cells of both their discs. Everything here is measured on the flat
        box: on a torus, trail that crosses the seam is cut there and distances
        do not go round. ``trail_length`` is
        the length of the skeleton of all the trail (a thick trail counts
        once), in cells; ``mst_length`` is the length of the minimum
        spanning tree of the food sites, and ``ratio`` divides the first by
        the second. ``cells`` and ``segments`` count every piece of trail,
        food pools included.

        ``spots`` puts other points in place of the food sites, each
        searched for trail within ``reach`` (a squared radius; by default a
        disc round the site, so 0 for a point standing on a trail cell).
        A colony grown without food can so be asked whether the places the
        food would have been are joined.
        """
        threshold = self._trail_threshold(threshold)
        spots = self.food_sites if spots is None else np.asarray(spots, dtype=float).reshape(-1, 2)
        mask = self.field >= threshold
        labels, sizes = connected_segments(mask)
        height, width = self.shape
        rows = np.arange(height)[:, None]
        columns = np.arange(width)[None, :]
        reach = (max(self.food_radius, 0.0) + 1.5) ** 2 if reach is None else reach
        component = []
        for r, c in spots.astype(np.int64).reshape(-1, 2) % self.shape:
            component.append(set(np.unique(labels[(rows - r) ** 2 + (columns - c) ** 2 <= reach]).tolist()) - {0})
        k = len(component)
        pairs = k * (k - 1) // 2
        joined = sum(1 for i in range(k) for j in range(i + 1, k) if component[i] & component[j])
        trail_length = float(skeleton_length(mask))
        mst_length = float(minimum_spanning_length(spots))
        return {"joined": joined, "pairs": pairs, "linked": joined / pairs if pairs else 0.0,
                "trail_length": trail_length, "mst_length": mst_length,
                "ratio": trail_length / mst_length if mst_length else 0.0,
                "cells": int(mask.sum()), "segments": int(sizes.size), "agents": int(self.n_agents)}

    def on_densest_band(self, half_width: int = 3) -> float:
        """Share of the agents within ``half_width`` cells of the densest row or column band.

        Scattered agents give about ``(2 * half_width + 1) / side``; a colony running
        along one straight trail gives 1.
        """
        if self.n_agents == 0:
            return 0.0
        best = 0.0
        for axis in (0, 1):
            side = self.shape[axis]
            if 2 * half_width + 1 >= side:                 # one band covers everybody
                return 1.0
            cells = np.floor(self.pos[:, axis]).astype(np.int64)
            wall = self.boundary == "wall"
            counts = np.bincount(np.clip(cells, 0, side - 1) if wall else cells % side, minlength=side)
            beyond = [np.zeros(half_width, dtype=np.int64)] * 2 if wall else [counts[side - half_width:], counts[:half_width]]
            ring = np.concatenate([beyond[0], counts, beyond[1]])
            best = max(best, np.convolve(ring, np.ones(2 * half_width + 1), mode="valid").max() / self.n_agents)
        return float(best)

    def near_food(self, radius: float = 6.0) -> float:
        """Share of the agents within ``radius`` cells of any food site."""
        gaps = [np.hypot(np.abs(self.pos[:, 0] - r), np.abs(self.pos[:, 1] - c)) for r, c in self.food_sites]
        if not gaps or self.n_agents == 0:
            return 0.0
        return float(np.mean(np.min(gaps, axis=0) < radius))


def trail_history(seed: int, steps: int = 3000, every: int = 250, snapshots=(), threshold=None, **colony):
    """Grow one colony and record what its trail network looks like as it goes.

    Every ``every`` steps up to ``steps``: ``trail_cells`` and ``trails``, the cells
    in and the number of separate trails of ten cells or more (food pools left out,
    unlike the ``cells`` of ``Physarum.network``, which counts every one), the share of agents on the densest
    band, the share near a food site, and everything ``Physarum.network``
    measures (which pairs of food sites are joined, how long the trail is
    against the minimum spanning tree). Returns ``(history, snapshots)``: a
    list of one dict per checkpoint and a dict mapping each requested time to
    the log-scaled image. Everything is plain data, so a process pool can run
    many seeds at once::

        pool.map(partial(trail_history, steps=3000, n_agents=6000, shape=(200, 200)), range(20))

    ``threshold`` is the pheromone a cell must hold to count as trail (default:
    one deposit). ``colony`` holds the remaining ``Physarum`` arguments.
    """
    slime = Physarum(seed=seed, **colony)
    if every < 1:
        raise ValueError("every must be at least 1")
    history, images = [], {}
    if 0 in snapshots:
        images[0] = slime.image()
    stops = sorted({*range(every, steps, every), steps, *(int(t) for t in snapshots if 0 < t <= steps)} - {0})
    for stop in stops:
        slime.run(stop - slime.time)
        if stop in snapshots:
            images[stop] = slime.image()
        if stop % every and stop != steps:               # a stop for a picture only
            continue
        trails = slime.trail_segments(threshold, min_size=10)
        history.append({"t": slime.time, "trail_cells": int(trails.sum()), "trails": int(trails.size),
                        "on_densest_band": slime.on_densest_band(), "near_food": slime.near_food(),
                        **slime.network(threshold)})
    return history, images


def food_control(seed: int, steps: int = 6000, every: int = 1000, spots=None, points: int = 5, **colony) -> list[dict]:
    """Grow the same colony twice, with its food and with none, and measure both alike.

    This is the control behind the question whether the food shapes Jones's
    network. His agents weave a mesh whether or not the box holds food, so
    "the food sites are joined" may only say that the mesh passes through
    them. At every ``every`` steps both colonies are asked: are ``spots``
    (default: the web app's five sites, whether or not they hold food)
    joined by one connected trail, counting one deposit's worth of trail
    and again counting four; how much of the box is trail; whether it is
    one piece; how long the trail is against the minimum spanning tree of
    ``spots``; and are ``points`` random trail cells joined too, the same
    question asked of places picked without regard to the food. Returns one dict per
    checkpoint, ``{"t", "with food", "without food"}``, all plain data.
    """
    shape = tuple(colony.get("shape", (240, 340)))
    spots = food_layout(shape) if spots is None else np.asarray(spots, dtype=float).reshape(-1, 2)

    def measure(slime, t):
        mask = slime.field >= slime.deposit
        labels, sizes = connected_segments(mask)
        trail = np.flatnonzero(mask)
        row = {"linked": slime.network(slime.deposit, spots)["linked"],
               "linked_x4": slime.network(4 * slime.deposit, spots)["linked"],
               "coverage": float(mask.mean()),
               "largest": float(sizes[0] / mask.sum()) if sizes.size else 0.0,
               "ratio": slime.network(spots=spots)["ratio"], "cells": int(mask.sum())}
        if len(trail) >= points:
            picked = np.random.default_rng([seed, t]).choice(trail, size=points, replace=False)
            random_spots = np.column_stack((picked // slime.shape[1], picked % slime.shape[1]))
            row["points_linked"] = slime.network(spots=random_spots, reach=0.0)["linked"]
        else:
            row["points_linked"] = float("nan")
        return row

    fed = Physarum(seed=seed, food_sites=spots, **colony)
    starved = Physarum(seed=seed, food_sites=[], **colony)
    rows = []
    for checkpoint in sorted({*range(every, steps, every), steps}):
        fed.run(checkpoint - fed.time)
        starved.run(checkpoint - starved.time)
        rows.append({"t": checkpoint, "with food": measure(fed, checkpoint), "without food": measure(starved, checkpoint)})
    return rows


def jones_tightening(seed: int, release: float = 100.0, agents_left: int = 600, formed: int = 6000, after: int = 3000, **colony) -> dict:
    """The last two steps of Jones's (2010) Figure 20, on one seed: remove agents at random,
    then make the food stronger.

    The colony grows as usual for ``formed`` steps, then loses agents at Jones's rate (one
    agent in 4,000 per step) until at most ``agents_left`` remain, counted every
    100 steps, then runs ``after`` more steps
    with the food releasing ``release`` a step instead of the default 10 (with
    ``food="source"``; the older ``food="deposit"`` ignores it). In Jones's
    hands the second step "tightens" the network into a minimum spanning tree. Returns
    ``{"agents", "before", "after"}``: the population at the end, and the network
    (``Physarum.network``) just before the food changes and at the end.
    """
    slime = Physarum(seed=seed, **colony)
    slime.run(formed)
    slime.population, slime.die_rate = "apoptosis", 0.00025
    for _ in range(500):                                           # at most 50,000 steps of removal
        if slime.n_agents <= agents_left:
            break
        slime.run(100)
    slime.population = "fixed"
    before = slime.network()
    slime.food_release = release
    slime.run(after)
    return {"agents": slime.n_agents, "before": before, "after": slime.network()}


# ------------------------------------------------------------------ helpers

def _before(keys, cell, index, n):
    """Among entries sorted by ``cell * n + index``: how many share ``cell`` and have a smaller index."""
    base = cell * n
    return np.searchsorted(keys, base + index, side="left") - np.searchsorted(keys, base, side="left")


def _after(keys, cell, index, n):
    """Among entries sorted by ``cell * n + index``: how many share ``cell`` and have a larger index."""
    base = cell * n
    return np.searchsorted(keys, base + n, side="left") - np.searchsorted(keys, base + index + 1, side="left")


def connected_segments(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Label the 8-connected segments of a boolean grid.

    Returns ``(labels, sizes)``: an integer image of the same shape (0 where the
    mask is off, otherwise the segment's number) and the number of cells in each
    segment, largest first. The grid is cut into horizontal runs and runs in
    neighbouring rows are joined when they touch, corner to corner included.
    """
    mask = np.asarray(mask, dtype=bool)
    height, width = mask.shape
    edges = np.diff(np.pad(mask.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    start_r, start_c = np.nonzero(edges == 1)               # a run's first cell, in reading order
    _, end_c = np.nonzero(edges == -1)                      # the column after its last cell, in the same order
    n_runs = start_r.size
    labels = np.zeros(mask.shape, dtype=np.int64)
    if n_runs == 0:
        return labels, np.array([], dtype=np.int64)

    parent = list(range(n_runs))

    def root(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[rb] = ra

    first_of_row = np.searchsorted(start_r, np.arange(height + 1))     # the last entry is n_runs
    for r in range(1, height):
        a0, a1, b1 = first_of_row[r - 1], first_of_row[r], first_of_row[r + 1]
        if a0 == a1 or a1 == b1:
            continue
        # runs above whose last column is at least this run's first column minus one ...
        lo = a0 + np.searchsorted(end_c[a0:a1] - 1, start_c[a1:b1] - 1, side="left")
        # ... and whose first column is at most this run's last column plus one
        hi = a0 + np.searchsorted(start_c[a0:a1], end_c[a1:b1], side="right")
        for b, first, last in zip(range(a1, b1), lo, hi):
            for a in range(first, last):
                union(a, b)
            for k in range(first, last - 1):                 # this run bridges the runs above it
                union(k, k + 1)

    roots = np.array([root(a) for a in range(n_runs)])
    distinct, which = np.unique(roots, return_inverse=True)
    cells = np.zeros(distinct.size)
    np.add.at(cells, which, end_c - start_c)
    order = np.argsort(-cells, kind="stable")
    number = np.empty(distinct.size)
    number[order] = np.arange(1, distinct.size + 1)
    sizes = cells[order]

    length = end_c - start_c
    offsets = np.concatenate(([0], np.cumsum(length)[:-1]))
    expanded = np.repeat(np.arange(n_runs), length)
    rows = start_r[expanded]
    cols = np.repeat(start_c, length) + np.arange(expanded.size) - np.repeat(offsets, length)
    labels[rows, cols] = number[which][expanded]
    return labels, sizes


def skeleton(mask: np.ndarray) -> np.ndarray:
    """Thin a boolean grid to a line one cell wide (Zhang and Suen 1984).

    Trails stay connected, but the method erases a lone 2 × 2 block and shrinks
    an L of three cells to one, so the smallest specks have length 0.
    """
    m = np.asarray(mask, dtype=bool).copy()
    while True:
        changed = False
        for first in (True, False):
            p = np.pad(m, 1)
            ring = [p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:], p[2:, 2:],     # N, NE, E, SE ...
                    p[2:, 1:-1], p[2:, :-2], p[1:-1, :-2], p[:-2, :-2]]    # ... S, SW, W, NW
            ring = [q.astype(np.int8) for q in ring]
            crowded = sum(ring)                                      # neighbours on the trail
            turns = sum(~ring[k].astype(bool) & ring[(k + 1) % 8].astype(bool) for k in range(8))
            north, _, east, _, south, _, west, _ = ring
            if first:
                spine = (north & east & south) | (east & south & west)
            else:
                spine = (north & east & west) | (north & south & west)
            peel = m & (crowded >= 2) & (crowded <= 6) & (turns == 1) & (spine == 0)
            if peel.any():
                m[peel] = False
                changed = True
        if not changed:
            return m


def skeleton_length(mask: np.ndarray) -> float:
    """Length of the skeleton of a boolean grid, in cells: a diagonal step counts as √2."""
    s = skeleton(mask)
    straight = int((s[:, 1:] & s[:, :-1]).sum()) + int((s[1:, :] & s[:-1, :]).sum())
    # a diagonal counts only when neither other cell of its 2x2 block is set: otherwise the
    # two cells are already joined by two straight steps round the corner
    se = (s[1:, 1:] & s[:-1, :-1]) & ~(s[:-1, 1:] | s[1:, :-1])
    sw = (s[1:, :-1] & s[:-1, 1:]) & ~(s[:-1, :-1] | s[1:, 1:])
    return straight + math.sqrt(2.0) * (int(se.sum()) + int(sw.sum()))


def euclidean(dr, dc) -> float:
    """As the crow flies."""
    return np.hypot(dr, dc)


def octile(dr, dc) -> float:
    """As an eight-neighbour lattice goes: straight ahead or at 45 degrees."""
    return np.maximum(np.abs(dr), np.abs(dc)) + (math.sqrt(2.0) - 1.0) * np.minimum(np.abs(dr), np.abs(dc))


def minimum_spanning_tree(points, distance=euclidean) -> list[tuple[int, int]]:
    """The edges of the minimum spanning tree of (row, column) points, as index pairs.

    ``distance`` says how two points are measured: as the crow flies, or
    ``octile``, along a lattice with diagonals. This is the shortest tree
    whose links run site to site; a Steiner tree, with extra junctions, can
    be shorter.
    """
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    k = len(pts)
    gaps = distance(pts[:, 0, None] - pts[None, :, 0], pts[:, 1, None] - pts[None, :, 1])
    tree, in_tree, rest = [], [0], set(range(1, k))
    while rest:                                     # Prim: nearest point not yet in the tree
        _, a, newcomer = min((gaps[a, b], a, b) for a in in_tree for b in rest)
        tree.append((a, newcomer))
        in_tree.append(newcomer)
        rest.discard(newcomer)
    return tree


def minimum_spanning_length(points, distance=euclidean) -> float:
    """Length of the minimum spanning tree of a set of (row, column) points."""
    tree = minimum_spanning_tree(points, distance)
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    return float(sum(distance(pts[a, 0] - pts[b, 0], pts[a, 1] - pts[b, 1]) for a, b in tree))
