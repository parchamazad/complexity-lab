"""Build the lab notebooks with nbformat.

Usage:  .venv/bin/python tools/make_notebooks.py [01|02|03|04|all]

Keeps notebook source in version control as plain Python strings, so the
.ipynb JSON never has to be hand-edited.
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

NOTEBOOKS_DIR = Path(__file__).resolve().parents[1] / "notebooks"
NOTEBOOKS_DIR.mkdir(exist_ok=True)


def _cells(items: list[tuple[str, str]]):
    """('md', text) / ('code', text) -> notebook cells."""
    out = []
    for kind, text in items:
        if kind == "md":
            out.append(nbf.v4.new_markdown_cell(text))
        else:
            out.append(nbf.v4.new_code_cell(text))
    return out


def build_01() -> None:
    cells = _cells(
        [
            (
                "md",
                """# 01 · Cellular Automata: Order from Simple Rules

Complexity science asks how complicated, unpredictable behaviour can arise from simple parts following local rules. **Cellular automata (CA)** are a simple place to study that question: a grid of cells, each in one of a few states, updated in lock-step by a rule that only looks at a cell's immediate neighbourhood. With no central planner and no global blueprint, such grids still produce patterns, memory, motion and computation.

In this notebook we explore three classic CA, using the simulation classes from `complexity_lab.cellular_automata`:

1. **Elementary CA**: Wolfram's 1-D rules 30, 90 and 110, which behave very differently.
2. **Conway's Game of Life**: 2-D B3/S23: gliders, guns, Turing completeness.
3. **Langton's ant**: a single agent on a grid: a chaotic start that turns into a repeating highway.""",
            ),
            (
                "code",
                """%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt

from complexity_lab import viz
from complexity_lab.cellular_automata import ElementaryCA, GameOfLife, LangtonsAnt
from complexity_lab.cellular_automata.game_of_life import PATTERNS

print("available patterns:", ", ".join(sorted(PATTERNS)))""",
            ),
            (
                "md",
                """## 1. Elementary cellular automata

A 1-D CA is a row of black/white cells. The next state of each cell depends only on the triple *(left, itself, right)*, which has 2³ = 8 possible values. Fix an output bit for each and you have pinned down one of **2⁸ = 256 rules**. Wolfram numbers them 0–255: the rule number *is* the 8-bit lookup table.

**Rule 30** says: `new = left XOR (centre OR right)`. From a single black seed it grows an apparently random triangle. *Mathematica* used it as a random-number generator for decades.""",
            ),
            (
                "code",
                """ca = ElementaryCA(rule=30, width=161)
ca.single_seed()
history = ca.evolve(steps=80)

fig, ax = plt.subplots(figsize=(8, 6))
ax.imshow(history, cmap="Greys", interpolation="nearest", aspect="equal")
ax.set_title("Rule 30 from a single seed — 80 generations")
ax.set_xlabel("cell")
ax.set_ylabel("generation");""",
            ),
            (
                "code",
                """rules = {
    30: "chaos (class III)",
    90: "Sierpinski (class II+)",
    110: "complex (class IV)",
    184: "traffic (class II)",
}
fig, axes = plt.subplots(1, 4, figsize=(14, 4))
for ax, (rule, label) in zip(axes, rules.items()):
    ca = ElementaryCA(rule=rule, width=121)
    ca.single_seed()
    ax.imshow(ca.evolve(steps=60), cmap="Greys", interpolation="nearest")
    ax.set_title(f"Rule {rule}\\n{label}")
    ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout();""",
            ),
            (
                "md",
                """### All 256 rules

The rule number *is* the lookup table: written in binary, bit `i` is the output for neighbourhood `i` (111=7 … 000=0). Drag the slider and watch the pattern change. Try **30** (chaos), **90** (Sierpinski), **110** (complex), **184** (traffic), **105**, or **57**.""",
            ),
            (
                "code",
                """from ipywidgets import interact
import ipywidgets as widgets

def show_rule(rule=30, steps=60):
    ca = ElementaryCA(rule=rule, width=151)
    ca.single_seed()
    plt.figure(figsize=(7.5, 5))
    plt.imshow(ca.evolve(steps=steps), cmap="Greys", interpolation="nearest")
    plt.title(f"Rule {rule}  =  {rule:08b} in binary")
    plt.xticks([]); plt.yticks([])
    plt.show()

interact(show_rule, rule=widgets.IntSlider(value=30, min=0, max=255),
         steps=widgets.IntSlider(value=60, min=10, max=150));""",
            ),
            (
                "md",
                """Wolfram's (1984) qualitative classes, visible above:

- **Class I**: every start settles to one uniform state (e.g. rule 0: all white).
- **Class II**: static or periodic structures (rule 184's "cars" jam and flow).
- **Class III**: chaotic noise (rule 30).
- **Class IV**: *complex*: structured islands gliding through each other; rule 110 is proven Turing-complete (Cook 2004).

So an 8-bit rule can be a universal computer.""",
            ),
            (
                "md",
                """## 2. Conway's Game of Life

Life runs on a 2-D grid where every cell counts its 8 neighbours:

- a **dead** cell with exactly **3** live neighbours is *born*;
- a **live** cell with **2 or 3** live neighbours *survives*; everything else dies.

This is **B3/S23**, Conway's choice from 1970. From a random soup, Life relaxes into a mix of still lifes, oscillators and gliders. Watch the population curve: after a violent transient it settles into a slow decline as the debris dies out.""",
            ),
            (
                "md",
                """### The rule, one cell at a time

Before running it, look at single cells. A single **vertical** blinker shows all three outcomes of B3/S23 in one picture. Each red box is one cell's 3×3 neighbourhood; the titles count the live neighbours for you. Then confirm against what actually happens one step later.""",
            ),
            (
                "code",
                """from matplotlib.patches import Rectangle

life = GameOfLife(shape=(11, 11))
life.add_pattern([(0, 0), (1, 0), (2, 0)], (5, 4))   # vertical: cells (5,4), (6,4), (7,4)

def live_neighbours(r, c):
    return int(life.grid[r-1:r+2, c-1:c+2].sum()) - int(life.grid[r, c])

def verdict(r, c):
    n = live_neighbours(r, c)
    if life.grid[r, c]:                       # alive: survives on 2 or 3
        return n, "SURVIVES" if n in (2, 3) else "DIES"
    return n, "is BORN" if n == 3 else "stays dead"

cases = [(6, 4), (6, 5), (5, 4), (6, 6)]
fig, axes = plt.subplots(1, 5, figsize=(17.5, 3.4))
for ax, (r, c) in zip(axes, cases):
    ax.imshow(life.grid[r-2:r+3, c-2:c+3], cmap="Greys", vmin=0, vmax=1)
    ax.add_patch(Rectangle((0.5, 0.5), 3, 3, fill=False, edgecolor="crimson", lw=2))
    n, outcome = verdict(r, c)
    state = "live" if life.grid[r, c] else "dead"
    ax.set_title(f"centre cell ({r},{c}): {state}, {n} live neighbours\\n→ {outcome}", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
life.step()
viz.grid_imshow(axes[4], life.grid, title="one step later: the blinker has turned horizontal")
fig.tight_layout();""",
            ),
            (
                "code",
                """life = GameOfLife(shape=(80, 80), wrap=True)
life.randomize(density=0.3, seed=42)

pops = [life.population]
for _ in range(200):
    life.step()
    pops.append(life.population)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
ax1.plot(pops, lw=2, color="C0")
ax1.set_xlabel("generation")
ax1.set_ylabel("population")
ax1.set_title("Population relaxes after the transient")
viz.grid_imshow(ax2, life.grid, title=f"generation {life.generation} — debris field");""",
            ),
            (
                "md",
                """### Paint your own Life

Run the cell below in Jupyter, then *click on the grid* to toggle cells and press the buttons. Draw a glider (3 cells in an L + 2), a blinker, or any pattern you like, and see what B3/S23 does with it. (It needs the `%matplotlib widget` backend, so it works in Jupyter Lab only.)""",
            ),
            (
                "code",
                """%matplotlib widget
import matplotlib.pyplot as plt
import ipywidgets as wdg
from matplotlib.animation import FuncAnimation

from complexity_lab.cellular_automata import GameOfLife

canvas_life = GameOfLife(shape=(40, 40), wrap=True)
canvas_life.add_pattern("glider", (5, 5))
canvas_life.add_pattern("blinker", (30, 30))

fig_canvas, ax_canvas = plt.subplots(figsize=(5, 5))
img_canvas = ax_canvas.imshow(canvas_life.grid, cmap="Greys", vmin=0, vmax=1, interpolation="nearest")
ax_canvas.set_title("click to paint · then press Step/Play")
ax_canvas.set_xticks([]); ax_canvas.set_yticks([])

def on_click(event):
    if event.inaxes is ax_canvas and event.xdata is not None:
        c, r = int(round(event.xdata)), int(round(event.ydata))
        canvas_life.grid[r, c] ^= 1
        img_canvas.set_data(canvas_life.grid)
        fig_canvas.canvas.draw_idle()

fig_canvas.canvas.mpl_connect("button_press_event", on_click)

btn_step = wdg.Button(description="Step ▸")
btn_clear = wdg.Button(description="Clear")
btn_play = wdg.ToggleButton(description="Play ▶", value=False)

def on_step(_):
    canvas_life.step()
    img_canvas.set_data(canvas_life.grid)
    fig_canvas.canvas.draw_idle()

def on_clear(_):
    btn_play.value = False                # on_play stops the animation and resets its label
    canvas_life.clear()
    img_canvas.set_data(canvas_life.grid)
    fig_canvas.canvas.draw_idle()

def _frame(_):
    on_step(None)

_timer = None

def on_play(_):
    # One animation, paused and resumed. matplotlib starts an animation at the figure's
    # next draw, and nothing redraws after a button press, so the first Play has to ask
    # for that draw itself. (Until 2026-12-02 Play did nothing visible; the animation
    # then woke up at the next redraw, say Clear's, with nothing left to stop it.)
    global _timer
    if _timer is None:
        _timer = FuncAnimation(fig_canvas, _frame, interval=120, cache_frame_data=False, blit=False)
    if btn_play.value:
        _timer.resume()
        fig_canvas.canvas.draw()
    else:
        _timer.pause()
    btn_play.description = "⏸ Pause" if btn_play.value else "Play ▶"

btn_step.on_click(on_step)
btn_clear.on_click(on_clear)
btn_play.observe(on_play, names="value")

wdg.HBox([btn_step, btn_play, btn_clear])""",
            ),
            (
                "code",
                """gun = GameOfLife(shape=(48, 64), wrap=True)
gun.add_pattern("gosper_glider_gun", (4, 4))

fig, ax = plt.subplots(figsize=(6, 4.5))
img = viz.grid_imshow(ax, gun.grid, title="Gosper glider gun")

def update(i):
    gun.step()
    img.set_data(gun.grid)
    ax.set_title(f"Gosper glider gun — generation {gun.generation}")
    return (img,)

gif = viz.save_gif(update, "game_of_life_gun.gif", n_frames=120, fps=8, fig=fig)
print("saved:", gif.name)""",
            ),
            (
                "md",
                """The gun has 36 cells and emits a glider every 30 generations, forever. Gliders are the "particles" of Life; hobbyists have wired them into logic gates, and complete programmable computers have been built inside the rule.""",
            ),
            (
                "md",
                """## 3. Langton's ant

One ant follows two rules, with no randomness:

> On a **white** cell: turn **right**, flip the cell, step forward.
> On a **black** cell: turn **left**, flip the cell, step forward.

For ~10,000 steps the ant draws a chaotic blob. Then it starts building a diagonal **highway**, a 104-step cycle that on an endless grid repeats forever. (This grid is 101 × 101 and wraps around, so near step 14,300 the highway runs into its own trail and the chaos comes back.)""",
            ),
            (
                "code",
                """ant = LangtonsAnt(shape=(101, 101), wrap=True)

counts = []
for _ in range(12_000):
    ant.step()
    counts.append(ant.black_cells)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
ax1.plot(counts, lw=1.5, color="C0")
ax1.axvline(9_977, color="crimson", ls="--", label="highway begins (~9,977)")
ax1.set_xlabel("step")
ax1.set_ylabel("black cells")
ax1.legend()
ax1.set_title("Chaos, then a straight highway")
viz.grid_imshow(ax2, ant.grid, title=f"grid after {ant.steps_taken:,} steps");""",
            ),
            (
                "code",
                """ant2 = LangtonsAnt(shape=(101, 101), wrap=True)

fig, ax = plt.subplots(figsize=(5.5, 5.5))
img = viz.grid_imshow(ax, ant2.grid, title="Langton's ant")

def update(i):
    for _ in range(100):  # 100 ticks per frame -> 12,000 steps over 120 frames
        ant2.step()
    img.set_data(ant2.grid)
    ax.set_title(f"Langton's ant — {ant2.steps_taken:,} steps")
    return (img,)

gif = viz.save_gif(update, "langtons_ant.gif", n_frames=120, fps=8, fig=fig)
print("saved:", gif.name)""",
            ),
            (
                "md",
                """## Takeaways

- **Local rules → global order.** No rule mentions triangles, gliders, guns or highways, and all of them appear.
- **A short rule can behave in complicated ways.** Rule 30 is effectively random and rule 110 can compute, and both are 8 bits long.
- **Self-organisation.** Langton's ant crosses from chaos into order with no external trigger.

**Next:** `02_chaos_fractals.ipynb`: what happens when simple *maps*, rather than rules, get iterated: the logistic map, bifurcation diagrams, the Lorenz attractor and fractal boundaries.""",
            ),
        ]
    )
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}})
    path = NOTEBOOKS_DIR / "01_cellular_automata.ipynb"
    nbf.write(nb, path)
    print("wrote", path)


def build_02() -> None:
    cells = _cells(
        [
            (
                "md",
                """# 02 · Chaos & Fractals: Simple Maps, Wild Behaviour

Rule 30 looked random although its rule contains no randomness. **Chaos** is the study of *deterministic* systems, with no noise and no hidden variables, whose long-term behaviour is aperiodic and unpredictably sensitive to initial conditions. This notebook covers three of its best-known examples:

1. **The logistic map**: a one-line population model whose route to chaos is a cascade of period-doublings.
2. **The Lorenz attractor**: three ODEs from 1963 whose attractor is shaped like a butterfly.
3. **The Mandelbrot set**: the constants `c` for which `z → z² + c`, started at 0, stays bounded. Its boundary is infinitely detailed at every magnification.""",
            ),
            (
                "code",
                """%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt

from complexity_lab import viz
from complexity_lab.chaos.logistic_map import (
    bifurcation_samples, iterate, lyapunov_exponent, orbit_periods,
)
from complexity_lab.chaos.lorenz import divergence, integrate
from complexity_lab.chaos.fractals import julia, mandelbrot, zoom_sequence""",
            ),
            (
                "md",
                """## 1. The logistic map

A toy model from ecology: a population `x ∈ [0, 1]` reproduces at rate `r`, and crowding leaves only the free share `(1 - x)` of the habitat for the young:

$$x_{t+1} = r\\, x_t (1 - x_t)$$

Watch what happens as `r` grows:""",
            ),
            (
                "code",
                """fig, axes = plt.subplots(1, 4, figsize=(14, 3.2), sharey=True)
for ax, r in zip(axes, (2.8, 3.3, 3.5, 3.9)):
    orbit = iterate(0.4127, r, 80, transient=200)
    period = orbit_periods(orbit, tol=1e-4)
    ax.plot(orbit, lw=1, color="C0")
    ax.set_title(f"r = {r}\\n{'period ' + str(period) if period else 'chaos (aperiodic)'}")
    ax.set_xlabel("t")
axes[0].set_ylabel("population x")
fig.tight_layout();""",
            ),
            (
                "md",
                """### Cobweb diagrams: watching iteration as geometry

To *see* iteration, plot the map `f(x) = r·x·(1−x)` against the diagonal `y = x` and bounce between them: **up** to the curve (apply the map), **across** to the diagonal (that's the new x), repeat. The bouncing path *is* the orbit. There are three outcomes: a spiral into the fixed point, a box around a 2-cycle, a tangle that never repeats.""",
            ),
            (
                "code",
                """def cobweb(ax, r, x0=0.2, n=50):
    xs = np.linspace(0, 1, 300)
    ax.plot(xs, r * xs * (1 - xs), color="C0", lw=2, label="f(x) = r·x·(1−x)")
    ax.plot(xs, xs, color="grey", lw=1)
    x = x0
    for _ in range(n):
        y = r * x * (1 - x)
        ax.plot([x, x], [x, y], color="C1", lw=0.9)   # apply the map
        ax.plot([x, y], [y, y], color="C1", lw=0.9)   # new x on the diagonal
        x = y
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title(f"r = {r}")
    ax.set_xlabel("x"); ax.set_ylabel("f(x)")

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
cobweb(axes[0], 2.7); cobweb(axes[1], 3.2); cobweb(axes[2], 3.9)
axes[0].legend(loc="upper left", fontsize=8)
fig.suptitle("Cobwebs: spiral-in · two-cycle box · chaotic tangle", y=1.03)
fig.tight_layout();""",
            ),
            (
                "code",
                """from ipywidgets import interact
import ipywidgets as widgets

def cobweb_interact(r=3.55):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    cobweb(ax1, r, n=80)
    ax2.plot(iterate(0.2, r, 80), color="C0")
    ax2.set_title(f"x(t) at r = {r:.2f}")
    ax2.set_xlabel("t")
    fig.tight_layout(); plt.show()

interact(cobweb_interact, r=widgets.FloatSlider(value=3.55, min=2.0, max=4.0, step=0.01));""",
            ),
            (
                "md",
                """Drag `r` slowly upward from 2.0: the spiral loosens, opens into a box (period 2), each box splits in two (period 4, 8, …) and past ≈3.57 the cobweb fills a band. You are watching the bifurcation diagram below get built, one doubling at a time.""",
            ),
            (
                "code",
                """r_grid = np.linspace(2.5, 4.0, 1_200)
rs, xs = bifurcation_samples(r_grid, n_transient=300, n_sample=40)

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(rs, xs, ",", color="C0", alpha=0.35, markersize=1)
for r_mark, label in ((3.0, "period 2"), (3.449, "period 4"), (3.544, "period 8")):
    ax.axvline(r_mark, color="grey", lw=0.6, ls="--")
ax.axvline(3.5699, color="crimson", lw=1, ls="--")
ax.text(3.575, 0.05, "chaos begins (r≈3.5699)", color="crimson", fontsize=9)
ax.set_xlabel("growth rate r")
ax.set_ylabel("attractor values of x")
ax.set_title("The bifurcation diagram — period doubling on the road to chaos");""",
            ),
            (
                "md",
                """Each fork is a **period-doubling bifurcation**: the population's attractor splits in two, then four, then eight… The spacing between forks shrinks each time, by a factor that is 4.75 at first and tends to the **Feigenbaum constant δ ≈ 4.669**. The number is universal: every smooth one-humped map has the same one (Feigenbaum 1978), and convecting mercury came close to it, at 4.4 (Libchaber, Laroche & Fauve 1982).""",
            ),
            (
                "code",
                """r_grid = np.linspace(2.5, 4.0, 400)
lambdas = [lyapunov_exponent(r, n=4_000) for r in r_grid]

fig, ax = plt.subplots(figsize=(9, 3))
ax.plot(r_grid, lambdas, lw=0.8, color="C1")
ax.axhline(0, color="k", lw=0.8)
ax.fill_between(r_grid, lambdas, 0, where=np.array(lambdas) > 0, color="C1", alpha=0.25)
ax.set_xlabel("growth rate r")
ax.set_ylabel("Lyapunov exponent λ")
ax.set_title("λ > 0 ⇔ chaos — matching the ink-dark regions above");""",
            ),
            (
                "md",
                """The **Lyapunov exponent** measures how fast nearby orbits separate: `δₜ ≈ δ₀·e^{λt}`. Where λ < 0 (orange below zero), orbits converge on a cycle. Where λ > 0 (shaded), prediction beyond a horizon of `~ln(1/δ₀)/λ` steps is impossible. The chaotic band contains periodic *windows*: turn `r` a little further and order comes back.""",
            ),
            (
                "md",
                """## 2. The Lorenz attractor

Lorenz (1963) truncated a model of fluid convection to three ODEs:

$$\\dot{x} = \\sigma(y-x), \\qquad \\dot{y} = x(\\rho - z) - y, \\qquad \\dot{z} = xy - \\beta z$$

At the classic parameters (σ=10, ρ=28, β=8/3) the trajectory circles two "wings", never repeating, never leaving. Start two simulations a hundred-thousandth apart and watch what happens:""",
            ),
            (
                "code",
                """t, a = integrate((1.0, 1.0, 1.0), t_max=35.0, dt=0.005)
_, b = integrate((1.0, 1.0, 1.0) + np.array([1e-5, 0, 0]), t_max=35.0, dt=0.005)
gap = np.sqrt(((a - b) ** 2).sum(axis=1))
radius = np.sqrt(((a - a.mean(axis=0)) ** 2).sum(axis=1)).mean()     # the attractor's size
parting = t[np.flatnonzero(gap > 0.1 * radius)[0]]                  # first time the gap is a tenth of it

fig, ax = plt.subplots(figsize=(11, 3.2))
ax.plot(t, a[:, 0], lw=1, label="x(t), initial (1, 1, 1)")
ax.plot(t, b[:, 0], lw=1, alpha=0.75, label="x(t), initial + 10⁻⁵")
ax.axvline(parting, color="grey", ls=":", lw=1)
ax.set_xlabel("time")
ax.set_ylabel("x(t)")
ax.legend(loc="upper left")
ax.set_title(f"Identical rules, starting points 10⁻⁵ apart: twins until t ≈ {parting:.0f}, strangers after")
print(f"attractor radius {radius:.1f}; the gap first reaches a tenth of it at t = {parting:.1f}; "
      f"largest gap on the way: {gap.max():.1f}")""",
            ),
            (
                "code",
                """fig = plt.figure(figsize=(7, 6))
ax = fig.add_subplot(projection="3d")
p = ax.scatter(a[:, 0], a[:, 1], a[:, 2], c=t, s=1.5, cmap="viridis")
fig.colorbar(p, shrink=0.6, label="time")
ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
ax.set_title("The Lorenz attractor — the original butterfly")
ax.view_init(elev=15, azim=-60);""",
            ),
            (
                "code",
                """fig = plt.figure(figsize=(6, 6))
ax = fig.add_subplot(projection="3d")
ax.plot(a[:, 0], a[:, 1], a[:, 2], lw=0.4, color="C0")
ax.set_axis_off()
ax.set_title("Lorenz attractor — rotating", y=0.98)

def update(i):
    ax.view_init(elev=15, azim=i * 10)
    return (ax,)

gif = viz.save_gif(update, "lorenz_attractor.gif", n_frames=36, fps=10, fig=fig)
print("saved:", gif.name)""",
            ),
            (
                "md",
                """## 3. The Mandelbrot set

Iterate `z → z² + c` from `z = 0` for every complex constant `c`. If `|z|` never exceeds 2, `c` is in the **Mandelbrot set** (black). Everything else escapes, and the colour shows how fast. The boundary is a curve so crinkled that its Hausdorff dimension is 2, the dimension of a surface (Shishikura 1998), and zooming in never simplifies it.""",
            ),
            (
                "code",
                """fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
ax1.imshow(mandelbrot(width=801, height=601, max_iter=300), cmap="magma", extent=[-2.5, 1.5, -1.5, 1.5])
ax1.set_title("Mandelbrot set (escape time)")
ax2.imshow(julia(c=-0.8 + 0.156j, width=801, height=601, max_iter=300), cmap="magma", extent=[-1.6, 1.6, -1.6, 1.6])
ax2.set_title("Julia set for c = -0.8 + 0.156i")
for ax in (ax1, ax2):
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
fig.tight_layout();""",
            ),
            (
                "code",
                """frames = zoom_sequence(frames=26, width=641, height=481, max_iter=350)

fig, ax = plt.subplots(figsize=(6.5, 5))
img = ax.imshow(frames[0], cmap="magma")
ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)

def update(i):
    img.set_data(frames[i])
    ax.set_title(f"Mandelbrot zoom — frame {i + 1}/{len(frames)}")
    return (img,)

gif = viz.save_gif(update, "mandelbrot_zoom.gif", n_frames=len(frames), fps=3, fig=fig)
print("saved:", gif.name)""",
            ),
            (
                "md",
                """The zoom goes into "seahorse valley" (near c = -0.745 + 0.113i), where each level reveals spirals made of smaller spirals. At the boundary, points a hair apart escape at arbitrarily different times. That is sensitivity to the *parameter* `c`, a cousin of the logistic map's sensitivity to its starting point (λ > 0), not the same thing.""",
            ),
            (
                "md",
                """## Takeaways

- **Chaos is deterministic.** Nothing above is random. The unpredictability comes from measurement error, which grows as e^{λt}.
- **Order → disorder comes in universal stages.** Period doubling at Feigenbaum's rate, λ crossing zero, chaos with periodic windows.
- **Chaotic orbits can stay bounded.** The Lorenz orbits never repeat, and they never leave the attractor.

**Next:** `03_agent_based_models.ipynb`: from one map with one parameter to *many* agents with local rules: flocking birds, hunting predators, and segregated cities.""",
            ),
        ]
    )
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}})
    path = NOTEBOOKS_DIR / "02_chaos_fractals.ipynb"
    nbf.write(nb, path)
    print("wrote", path)


def build_03() -> None:
    cells = _cells(
        [
            (
                "md",
                """# 03 · Agent-Based Models: From Agents to Collectives

So far, rules updated cells and equations moved points. Agent-based models add decision-makers that each follow simple local rules, and ask what the **collective** does. Three classic models:

1. **Boids**: flocking from separation + alignment + cohesion, with no leader (Reynolds 1987; the basis of movie bat swarms).
2. **Predator & prey**: Lotka-Volterra's neat closed orbits vs. Wa-Tor's grid world, where the same cycles *emerge* from local encounters.
3. **Schelling's segregation**: mild individual preference producing strong collective division (Schelling 1971).""",
            ),
            (
                "code",
                """%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from complexity_lab import viz
from complexity_lab.agents.boids import Boids
from complexity_lab.agents.predator_prey import lotka_volterra, Wator
from complexity_lab.agents.schelling import Schelling""",
            ),
            (
                "md",
                """## 1. Boids: flocking without a leader

Each bird follows three rules, sensing only neighbours within a small radius:

| rule | does | prevents |
|---|---|---|
| **separation** | steer away from very close birds | collisions |
| **alignment** | match neighbours' average heading | fragmentation |
| **cohesion** | drift toward neighbours' centre of mass | dispersal |

No bird leads. Watch the flock form:""",
            ),
            (
                "md",
                """### What one bird sees

The focal bird (black) sees only inside its **perception circle** (dashed) and avoids anyone inside the **separation circle** (dotted). The three arrows are its entire decision: steer with the neighbours' heading (blue), drift toward their centre (green), back away from whoever is too close (red). The flock is this one decision, repeated by 150 birds.""",
            ),
            (
                "code",
                """demo = Boids(n_boids=25, size=40, perception=12, separation_radius=4, seed=1)
demo.run(60)

me, pos, vel = 0, demo.positions, demo.velocities
delta = pos - pos[me]
delta -= 40 * np.round(delta / 40)          # wrap-aware directions
dist = np.linalg.norm(delta, axis=1)
nbr = (dist < demo.perception) & (dist > 0)
close = (dist < demo.separation_radius) & (dist > 0)

alignment = vel[nbr].mean(axis=0) if nbr.any() else np.zeros(2)
cohesion = delta[nbr].mean(axis=0) if nbr.any() else np.zeros(2)
separation = -(delta[close] / dist[close][:, None] ** 3).sum(axis=0) if close.any() else np.zeros(2)

fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(pos[:, 0], pos[:, 1], s=18, color="lightgrey", label="out of sight")
ax.scatter(pos[nbr, 0], pos[nbr, 1], s=22, color="C0", label="neighbours (seen)")
ax.scatter(*pos[me], s=90, color="k", zorder=3)
ax.add_patch(plt.Circle(pos[me], demo.perception, fill=False, ls="--", color="grey"))
ax.add_patch(plt.Circle(pos[me], demo.separation_radius, fill=False, ls=":", color="C3"))
for vec, color, label in ((vel[me], "k", "current heading"),
                          (alignment, "C0", "alignment"),
                          (cohesion, "C2", "cohesion"),
                          (separation, "C3", "separation")):
    v = np.linalg.norm(vec)
    if v > 1e-9:
        ax.annotate("", xy=pos[me] + 6 * vec / v, xytext=pos[me],
                    arrowprops=dict(arrowstyle="->", color=color, lw=2))
ax.plot([], [], color="k", label="heading")
ax.plot([], [], color="C0", label="align")
ax.plot([], [], color="C2", label="cohere")
ax.plot([], [], color="C3", label="separate")
ax.legend(loc="upper left", fontsize=8)
ax.set_xlim(0, 40); ax.set_ylim(0, 40)
ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
ax.set_title("One boid's decision, decomposed");""",
            ),
            (
                "code",
                """flock = Boids(n_boids=150, size=100, seed=7)

snapshots = {}
orders, nn_dist = [], []
snapshots[0] = flock.positions.copy()
for t in range(1, 601):
    flock.step()
    orders.append(flock.order_parameter())
    nn_dist.append(flock.mean_nearest_neighbour_distance())
    if t in (100, 600):
        snapshots[t] = flock.positions.copy()

fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
for ax, t in zip(axes, (0, 100, 600)):
    p = snapshots[t]
    ax.scatter(p[:, 0], p[:, 1], s=12, color="C0")
    ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    ax.set_title(f"t = {t}")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
fig.suptitle("Boids: random gas → coherent flock", y=1.02)
fig.tight_layout();""",
            ),
            (
                "code",
                """fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.4))
ax1.plot(orders, color="C0")
ax1.set_xlabel("step"); ax1.set_ylabel("order parameter |⟨v̂⟩|")
ax1.set_title("0 = gas, 1 = aligned flock")
ax2.plot(nn_dist, color="C1")
ax2.set_xlabel("step"); ax2.set_ylabel("mean nearest-neighbour distance")
ax2.set_title("Spacing tightens then stabilises");""",
            ),
            (
                "code",
                """flock2 = Boids(n_boids=150, size=100, seed=7)
fig, ax = plt.subplots(figsize=(5.5, 5.5))
pts = ax.scatter(flock2.positions[:, 0], flock2.positions[:, 1], s=14, c="C0")
ax.set_xlim(0, 100); ax.set_ylim(0, 100)
ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
ax.set_title("Boids")

def update(i):
    flock2.step()
    pts.set_offsets(flock2.positions)
    return (pts,)

gif = viz.save_gif(update, "boids.gif", n_frames=150, fps=15, fig=fig)
print("saved:", gif.name)""",
            ),
            (
                "md",
                """## 2. Predator & prey: two roads to the same cycle

**Mean field (1920s).** Lotka (1920) and Volterra (1926) wrote down the same pair of equations: prey grow, get eaten; predators convert prey into babies, starve without it.

$$\\dot{x} = \\alpha x - \\beta xy, \\qquad \\dot{y} = \\delta xy - \\gamma y$$

The result is a *closed orbit* around the fixed point: the populations chase each other forever and never settle. This neutral stability is the model's best-known flaw.""",
            ),
            (
                "code",
                """t, traj = lotka_volterra((10.0, 5.0), t_max=50.0, dt=0.001)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
ax1.plot(t, traj[:, 0], label="prey x", color="C0")
ax1.plot(t, traj[:, 1], label="predators y", color="C3")
ax1.set_xlabel("time"); ax1.legend(); ax1.set_title("Lotka-Volterra time series")
ax2.plot(traj[:, 0], traj[:, 1], lw=0.8, color="C0")
ax2.plot(0.4 / 0.1, 1.1 / 0.4, "k*", ms=14, label="fixed point (4, 2.75)")
ax2.set_xlabel("prey x"); ax2.set_ylabel("predators y")
ax2.legend(); ax2.set_title("Phase portrait — closed orbits");""",
            ),
            (
                "md",
                """**Agent-based (1984).** *Wa-Tor* (Dewdney 1984) puts fish and sharks on a toroidal ocean. Fish breed after a few ticks; sharks must eat fish or starve, and breed more slowly. No rule mentions a population cycle, yet the same predator-prey oscillation appears. It is *irregular*, driven by local encounters, extinctions in subregions, and migration.""",
            ),
            (
                "code",
                """sea = Wator(shape=(48, 48), n_fish=300, n_sharks=30,
              fish_breed=5, shark_breed=14, starvation=5, seed=42)

fish_counts, shark_counts = [], []
for _ in range(600):
    sea.step()
    f, s = sea.counts()
    fish_counts.append(f); shark_counts.append(s)

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(fish_counts, label="fish", color="C0")
ax.plot(shark_counts, label="sharks", color="C3")
ax.set_xlabel("tick"); ax.set_ylabel("population")
ax.legend(); ax.set_title("Wa-Tor: boom-bust cycles emerging from local rules");""",
            ),
            (
                "code",
                """wator_cmap = ListedColormap(["#f5f7fa", "#2a9d8f", "#e63946"])  # sea, fish, shark

sea2 = Wator(shape=(48, 48), n_fish=300, n_sharks=30,
             fish_breed=5, shark_breed=14, starvation=5, seed=42)
fig, ax = plt.subplots(figsize=(5.5, 5.5))
img = ax.imshow(sea2.grid, cmap=wator_cmap, vmin=0, vmax=2, interpolation="nearest")
ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
ax.set_title("Wa-Tor (teal = fish, red = shark)")

def update(i):
    sea2.step()
    img.set_data(sea2.grid)
    return (img,)

gif = viz.save_gif(update, "wator.gif", n_frames=200, fps=10, fig=fig)
print("saved:", gif.name)""",
            ),
            (
                "md",
                """## 3. Schelling: mild preference, strong segregation

Each agent is happy if at least `threshold` of its *occupied* neighbours share its colour; unhappy agents relocate to a random empty cell. With `threshold = 0.3` agents are *quite tolerant*: a 70%-different neighbourhood is fine. Yet the city ends up strongly segregated. Why? Unhappy agents (usually at mixed boundaries) move, and on average their moves make the boundaries *sharper*, a positive feedback nobody intends. Schelling (1971) concluded that stark segregation needs only a mild preference plus movement, not bigots.

The **segregation index** below is the average share of an agent's occupied neighbours that have its own colour: about 0.5 for a random mix of two equal groups, 1 for complete separation.""",
            ),
            (
                "code",
                """schelling_cmap = ListedColormap(["#f0f0f0", "#4575b4", "#d73027"])

city = Schelling(shape=(50, 50), empty_fraction=0.15, threshold=0.3, seed=11)
initial = city.grid.copy()
moves = city.run(60)
final = city.grid.copy()

fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
axes[0].imshow(initial, cmap=schelling_cmap, vmin=0, vmax=2, interpolation="nearest")
axes[0].set_title(f"t = 0 (random) — segregation {Schelling(shape=(50,50), empty_fraction=0.15, threshold=0.3, seed=11).segregation_index():.2f}")
axes[1].imshow(final, cmap=schelling_cmap, vmin=0, vmax=2, interpolation="nearest")
axes[1].set_title(f"t = {city.round} (settled) — segregation {city.segregation_index():.2f}")
axes[2].plot(moves, color="C1", marker=".", ms=3)
axes[2].set_xlabel("round"); axes[2].set_ylabel("agents moved")
axes[2].set_title("Relocations die out as the city freezes")
for ax in axes[:2]:
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
fig.tight_layout();""",
            ),
            (
                "code",
                """seg_mild = Schelling(shape=(50, 50), empty_fraction=0.15, threshold=0.3, seed=5)
seg_strong = Schelling(shape=(50, 50), empty_fraction=0.15, threshold=0.7, seed=5)

curves = {}
for name, model in (("threshold 0.3", seg_mild), ("threshold 0.7", seg_strong)):
    curve = [model.segregation_index()]
    for _ in range(40):
        model.step()
        curve.append(model.segregation_index())
    curves[name] = curve

fig, ax = plt.subplots(figsize=(8, 4))
for (name, curve), color in zip(curves.items(), ("C0", "C3")):
    ax.plot(curve, label=name, color=color, lw=2)
ax.axhline(0.5, color="grey", ls="--", lw=1, label="random mixing = 0.5")
ax.set_xlabel("round"); ax.set_ylabel("segregation index")
ax.legend(); ax.set_title("Higher individual demand → sharper collective division");""",
            ),
            (
                "md",
                """### How intolerant does a city need to be?

Drag the threshold. Below ~0.25 almost nobody moves. At 0.3–0.5, still *quite tolerant*, the city segregates strongly. That is Schelling's result. From 0.6 to 0.75 the dial's 50 rounds are too few: left alone, this city does settle, after 53 to 252 rounds, almost perfectly divided. From 0.8 up everyone wants seven like neighbours in eight, and the city was still churning after 3,000 rounds, as mixed as it began.""",
            ),
            (
                "code",
                """from ipywidgets import interact
import ipywidgets as widgets

def schelling_demo(threshold=0.35):
    city = Schelling(shape=(44, 44), empty_fraction=0.15, threshold=threshold, seed=11)
    moves = city.run(50)
    fig, ax = plt.subplots(figsize=(5.6, 5.6))
    ax.imshow(city.grid, cmap=schelling_cmap, vmin=0, vmax=2, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    settled = not moves[-1]
    ax.set_title(f"threshold {threshold:.2f} → segregation {city.segregation_index():.2f}\\n"
                 f"{sum(moves)} moves in {city.round} rounds "
                 f"({'settled' if settled else 'still churning'})")
    plt.show()

interact(schelling_demo, threshold=widgets.FloatSlider(value=0.35, min=0.0, max=0.9, step=0.05));""",
            ),
            (
                "code",
                """city2 = Schelling(shape=(50, 50), empty_fraction=0.15, threshold=0.3, seed=11)
fig, ax = plt.subplots(figsize=(5.5, 5.5))
img = ax.imshow(city2.grid, cmap=schelling_cmap, vmin=0, vmax=2, interpolation="nearest")
ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
ax.set_title("Schelling segregation")

def update(i):
    city2.step()
    img.set_data(city2.grid)
    return (img,)

gif = viz.save_gif(update, "schelling.gif", n_frames=40, fps=4, fig=fig)
print("saved:", gif.name)""",
            ),
            (
                "md",
                """## Takeaways

- **Emergence.** Flocking, boom-bust cycles and segregation appear in the statistics of the whole, and no agent's rules mention them.
- **The whole can differ from its parts.** Tolerant agents → segregated city; simple eat-or-starve rules → ecology-scale oscillations.
- **Model choice matters.** Lotka-Volterra assumes perfect mixing and gives clockwork cycles; Wa-Tor assumes locality and gives irregular ones.

**Next:** `04_networks_epidemics.ipynb`: how the pattern of who meets whom changes an epidemic.""",
            ),
        ]
    )
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}})
    path = NOTEBOOKS_DIR / "03_agent_based_models.ipynb"
    nbf.write(nb, path)
    print("wrote", path)


def build_04() -> None:
    cells = _cells(
        [
            (
                "md",
                """# 04 · Networks & Epidemics: How Topology Shapes Spread

The last notebook's agents moved in open space. People, cells and computers interact through a **contact network**, and its *shape* changes what spreads and how far. Two discoveries come first:

1. **Small worlds** (Watts & Strogatz 1998): real networks mix tight local cliques with short global paths ("six degrees of separation").
2. **Scale-free structure** (Barabási & Albert 1999): growth + preferential attachment produces power-law degree distributions, with a few very well-connected *hubs*.

Then we run an **SIR epidemic** on those networks and compare the outcomes.""",
            ),
            (
                "code",
                """%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx

from complexity_lab import viz
from complexity_lab.networks.graphs import (
    barabasi_albert, degree_sequence, erdos_renyi,
    mean_degree, small_world_profile, watts_strogatz,
)
from complexity_lab.networks.epidemics import SIRNetwork, final_size_curve""",
            ),
            (
                "md",
                """## 1. Small worlds: close friends and short paths

Start from a ring where everyone knows their `k` nearest neighbours: high clustering (your friends know each other) but long distances: news must hop all the way around the ring. Now rewire a fraction `p` of the edges *at random*:

- clustering barely moves (most triangles survive), but
- each random shortcut cuts the average path length.

Between `p ≈ 0.01` and `p ≈ 0.1` the network is both **locally clustered and short in path length**. This is the small-world regime.""",
            ),
            (
                "code",
                """ps = np.logspace(-4, 0, 12)
profile = small_world_profile(ps, n=300, k=6, seed=8)

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.semilogx(profile["p"], profile["clustering"], "o-", label="clustering C(p)/C(0)", color="C0")
ax.semilogx(profile["p"], profile["path"], "s-", label="path length L(p)/L(0)", color="C3")
ax.axvspan(0.01, 0.1, color="gold", alpha=0.2, label="small-world window")
ax.set_xlabel("rewiring probability p")
ax.set_ylabel("normalised value")
ax.legend()
ax.set_title("Watts-Strogatz: paths collapse long before clustering does");""",
            ),
            (
                "code",
                """fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, p in zip(axes, (0.0, 0.08, 1.0)):
    g = watts_strogatz(40, k=4, p=p, seed=3)
    nx.draw_circular(g, ax=ax, node_size=28, node_color="C0",
                     edge_color="grey", width=0.5, with_labels=False)
    ax.set_title(f"p = {p}")
fig.suptitle("Ring lattice → small world → random graph", y=1.03);""",
            ),
            (
                "md",
                """### Watch the shortcuts appear

Same ring, growing rewiring probability `p`. A handful of long edges, far too few to dent the *clustering*, connect distant parts of the ring.""",
            ),
            (
                "code",
                """ps = np.concatenate([[0.0, 0.02, 0.05, 0.08], np.linspace(0.1, 1.0, 8)])
fig, ax = plt.subplots(figsize=(5.5, 5.5))

def update(i):
    g = watts_strogatz(50, k=4, p=float(ps[i]), seed=3)
    ax.clear()
    nx.draw_circular(g, ax=ax, node_size=26, node_color="C0", edge_color="grey", width=0.6)
    ax.set_title(f"p = {ps[i]:.2f}")
    return ()

gif = viz.save_gif(update, "small_world_rewiring.gif", n_frames=len(ps), fps=1.5, fig=fig)
print("saved:", gif.name)""",
            ),
            (
                "md",
                """## 2. Scale-free networks: the rich get richer

Grow a network one node at a time, each newcomer attaching preferentially to *already popular* nodes (probability ∝ degree). The result (Barabási & Albert 1999) has:

- a **power-law degree distribution** `P(k) ~ k⁻³`: most nodes have few links, a few hubs have very many (in the 3,000-node network below the typical node has 3 and the largest hub 97),
- no meaningful "typical node", which is the *scale-free* property,
- fragility: delete the hubs and the network breaks up (compare a ring like the one above: it has no hubs, so an attack on the best-connected nodes is no worse than random failure, but it breaks either way. A 3,000-node ring, each node linked to its 4 nearest neighbours, keeps only a third of its nodes in one piece after losing 5 % of them).

Erdős-Rényi, by contrast, gives every node the same chance, so degrees pile up around the mean and there are effectively no hubs.""",
            ),
            (
                "code",
                """ba = barabasi_albert(3000, m=2, seed=4)
er = erdos_renyi(3000, mean_degree=2 * 2, seed=4)

fig, ax = plt.subplots(figsize=(7.5, 5))
for g, label, color in ((ba, "Barabási-Albert (scale-free)", "C3"),
                        (er, "Erdős-Rényi (Poisson)", "C0")):
    degrees = degree_sequence(g).astype(int)
    vals, counts = np.unique(degrees, return_counts=True)
    ax.loglog(vals, counts / counts.sum(), "o", ms=4, label=label, color=color)
ks = np.logspace(np.log10(3), np.log10(300))
ax.loglog(ks, 1.5 * ks ** -3, "--", color="k", label="slope k⁻³")
ax.set_xlabel("degree k"); ax.set_ylabel("P(k)")
ax.legend(); ax.set_title("Degree distributions: hubs vs no hubs");""",
            ),
            (
                "code",
                """g = barabasi_albert(300, m=2, seed=5)
pos = nx.spring_layout(g, seed=6)
degrees = np.array([d for _, d in g.degree()])
top = np.argsort(degrees)[-3:]

fig, ax = plt.subplots(figsize=(7, 6))
nx.draw_networkx(g, pos, ax=ax, node_size=12 + 6 * degrees,
                 node_color=["crimson" if i in top else "C0" for i in g.nodes()],
                 with_labels=False, edge_color="grey", width=0.4)
ax.set_title(f"Barabási-Albert, n=300 — three hubs (red) hold it together\\nmean degree {mean_degree(g):.1f}, max degree {degrees.max()}")
ax.axis("off");""",
            ),
            (
                "md",
                """## 3. Epidemics on networks: SIR meets topology

Rules per step: each susceptible node with `k` infected contacts falls ill with probability `1-(1-β)^k`; each infected node recovers with probability γ. In a well-mixed population the epidemic takes off when

$$R_0 = \\frac{\\beta \\langle k \\rangle}{\\gamma} > 1.$$

On a network it also matters who falls ill: a *hub* that catches the disease exposes dozens of others at once. In an idealised scale-free network of unlimited size, with degree exponent 3 or less, the threshold disappears altogether (Pastor-Satorras & Vespignani 2001 for the SIS model; May & Lloyd 2001 and Newman 2002 for SIR); in a finite one it is only pushed down. How far down is the next figure's question.""",
            ),
            (
                "code",
                """n = 400
er_net = erdos_renyi(n, mean_degree=6, seed=10)
ba_net = barabasi_albert(n, m=3, seed=10)   # m=3 -> mean degree ≈ 6 too
print(f"ER mean degree {mean_degree(er_net):.2f}   BA mean degree {mean_degree(ba_net):.2f}")

fig, ax = plt.subplots(figsize=(9, 4.2))
for g, label, color in ((er_net, "Erdős–Rényi", "C0"), (ba_net, "Barabási–Albert", "C3")):
    model = SIRNetwork(g, beta=0.15, gamma=0.1, seed=42)
    model.seed_infection(5)
    hist = model.run(120)
    ax.plot(hist[:, 1], label=f"{label}: peak I={hist[:, 1].max()}, final size {model.final_size:.0%}",
            color=color, lw=2)
ax.set_xlabel("time step"); ax.set_ylabel("infected I(t)")
ax.legend(); ax.set_title("Same β, γ, ⟨k⟩ at a high β: the two networks have nearly the same epidemic");""",
            ),
            (
                "code",
                """# Transmissibility from well below the mean-field threshold up to saturation.
threshold = 0.1 / 6
betas = np.round(np.concatenate([np.linspace(0.008, 0.020, 7), np.linspace(0.03, 0.12, 10)]), 4)
sizes_er = final_size_curve(er_net, betas, gamma=0.1, n_seeds=3, n_trials=40, seed=1)
sizes_ba = final_size_curve(ba_net, betas, gamma=0.1, n_seeds=3, n_trials=40, seed=2)

print(f"mean-field threshold: β = {threshold:.4f}   (3 seeds, 40 trials per point)")
print("   β    | infected, ER | infected, BA")
for b, e, s in zip(betas, sizes_er, sizes_ba):
    print(f"  {b:.4f} |     {e:5.1%}    |     {s:5.1%}    {'<- below the threshold' if b < threshold else ''}")

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(betas, sizes_er, "o-", label="Erdős–Rényi", color="C0")
ax.plot(betas, sizes_ba, "s-", label="Barabási–Albert", color="C3")
ax.axvline(threshold, color="grey", ls="--", lw=1, label="mean-field threshold β = γ/⟨k⟩")
ax.set_xlabel("infection probability per contact per step, β"); ax.set_ylabel("epidemic final size")
ax.set_ylim(0, 1.02)
ax.legend(); ax.set_title("Hubs ignite earlier: BA outbreaks below the ER threshold");""",
            ),
            (
                "md",
                """The threshold is not where the mean-field formula puts it. Below the dashed line the Barabási–Albert network is already carrying real outbreaks. At β = 0.016, just under the line, 14 % of its nodes catch the disease against 4 % on the Erdős–Rényi network. At β = 0.012 the figures are 6 % and 2 %. Far below the line the two are close, under 2 % each at β = 0.008, and from β = 0.05 upward the two stay within a few points of each other, ending with 96 % infected.

So on a network of 400 nodes the hubs do not abolish the threshold. They move it down and make the take-off more gradual. Real epidemics show the same thing in another form: a minority of cases causes most of the transmission (Lloyd-Smith et al. 2005), so an average such as R₀ hides a wide spread in how many people each case infects.""",
            ),
            (
                "md",
                """### The epidemic dial

β is contagiousness. With γ = 0.1 and ⟨k⟩ = 6, the mean-field threshold sits near β ≈ 0.017, but on a network *which nodes* get seeded matters too. Drag β through the threshold and watch outbreaks take off or die out; change the seed for a different start.""",
            ),
            (
                "code",
                """from ipywidgets import interact
import ipywidgets as widgets

g_demo = erdos_renyi(200, mean_degree=6, seed=10)

def sir_demo(beta=0.10, seed=7):
    model = SIRNetwork(g_demo, beta=beta, gamma=0.1, seed=seed)
    model.seed_infection(5)
    hist = model.run(150)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.stackplot(np.arange(len(hist)), hist[:, 0], hist[:, 1], hist[:, 2],
                 labels=("susceptible", "infected", "recovered"),
                 colors=("#9aa5b1", "#e63946", "#2a9d8f"), alpha=0.9)
    ax.set_xlabel("time"); ax.set_ylabel("people")
    ax.legend(loc="center right")
    ax.set_title(f"β = {beta:.2f} → outbreak infected {model.final_size:.0%} of the network")
    plt.show()

interact(sir_demo, beta=widgets.FloatSlider(value=0.10, min=0.005, max=0.5, step=0.005),
         seed=widgets.IntSlider(value=7, min=0, max=50));""",
            ),
            (
                "code",
                """g = barabasi_albert(250, m=3, seed=11)
pos = nx.spring_layout(g, seed=12)
model = SIRNetwork(g, beta=0.25, gamma=0.06, seed=13)
model.seed_infection(3)  # random seeds — sometimes lucky, sometimes hubs

colors = {0: "#9aa5b1", 1: "#e63946", 2: "#2a9d8f"}  # S grey, I red, R teal

fig, ax = plt.subplots(figsize=(6.5, 6))
nx.draw_networkx(g, pos, ax=ax, node_size=30,
                 node_color=[colors[s] for s in model.state],
                 with_labels=False, edge_color="#d0d5da", width=0.4)
ax.set_title("SIR on a scale-free network"); ax.axis("off")

def update(i):
    model.step()
    ax.clear()
    nx.draw_networkx(g, pos, ax=ax, node_size=30,
                     node_color=[colors[s] for s in model.state],
                     with_labels=False, edge_color="#d0d5da", width=0.4)
    ax.set_title(f"SIR on a scale-free network — t={model.time}, infected={model.counts()[1]}")
    ax.axis("off")
    return ()

gif = viz.save_gif(update, "sir_network.gif", n_frames=80, fps=6, fig=fig)
print("saved:", gif.name)""",
            ),
            (
                "md",
                """## Control lab: vaccination strategies

Who should be vaccinated? Three ways to choose a fraction f of the nodes before the outbreak:

- **random**: a fair lottery;
- **targeted**: vaccinate the highest-degree hubs first (needs the whole contact map);
- **acquaintance**: pick random people and vaccinate a random *contact* of each: exploits the friendship paradox (on average your friends have more friends than you: Feld 1991) to find hubs *without* knowing the network (Cohen, Havlin & ben-Avraham 2003).""",
            ),
            (
                "code",
                """from complexity_lab.networks.epidemics import vaccination_experiment

net = barabasi_albert(400, m=3, seed=8)              # scale-free: mean degree ~6, hubs present
flat = erdos_renyi(400, mean_degree=6, seed=8)       # the same mean degree, no hubs
fractions = np.round(np.linspace(0.0, 0.5, 11), 2)
strategies = ("random", "acquaintance", "targeted")
curves = {
    (name, s): [vaccination_experiment(g, s, float(f), beta=0.15, gamma=0.1,
                                       n_trials=8, seed=100) for f in fractions]
    for (name, g) in (("hub network", net), ("Erdős–Rényi", flat))
    for s in strategies
}

print("share of the population that catches the disease (8 trials per point)")
for name in ("hub network", "Erdős–Rényi"):
    print(f"\\n{name}:")
    print("   vaccinated |  random  acquaintance  targeted")
    for i, f in enumerate(fractions):
        print(f"        {f:4.0%} | " + "  ".join(f"{curves[(name, s)][i]:9.0%}" for s in strategies))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
for ax, name in zip(axes, ("hub network", "Erdős–Rényi")):
    for s, color in zip(strategies, ("C0", "C1", "C3")):
        ax.plot(fractions, curves[(name, s)], "o-", label=s, color=color)
    ax.set_xlabel("vaccinated fraction")
    ax.set_title(name)
axes[0].set_ylabel("epidemic final size")
axes[0].legend()
fig.suptitle("20 % of the hubs leaves 4 % infected. Half the population at random leaves 38 %.", y=1.02);""",
            ),
            (
                "md",
                """On the hub network the three strategies are far apart. Vaccinating 20 % of the best-connected nodes leaves 4 % infected. The acquaintance strategy needs 35 % to get under 10 %, and it does that with no map of the network at all. Half the population chosen at random still leaves 38 % infected.

On the Erdős–Rényi network, with the same mean degree and no hubs, the three are nearly the same up to 30 % vaccinated: 65 %, 63 % and 51 % infected. Targeted vaccination still wins in the end, with 7 % infected at 50 %, because even this network has a spread of degrees. It no longer wins by a factor of ten.

Also worth trying: find the vaccinated fraction at which each strategy drops the epidemic below 5 %.""",
            ),
            (
                "md",
                """## Takeaways

- **Topology matters.** Shortcuts bring distant nodes close, and hubs make the average degree a poor summary. Well-mixed equations show neither.
- **Thresholds are network properties.** The same pathogen that stalls on a homogeneous network infects several times as many people on a hub-dominated one, so the risk depends on structure as well as virulence.
- **The thread so far.** In cellular automata, chaos, agents and networks, complicated behaviour came from simple rules.

**Where to go from here:**

- Every model class takes parameters: try `GameOfLife(birth=(3,6))` (HighLife), `Boids(weights=(...))`, thresholds, β/γ sweeps.
- The `complexity_lab` package is a library: import it into your own scripts or notebooks.
- Ideas: add SEIR compartments, vaccinated/removed hubs, weighted graphs; combine Schelling with networks; network versions of the CA.

**Next:** `05_black_holes.ipynb`: orbits and light around a black hole.""",
            ),
        ]
    )
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}})
    path = NOTEBOOKS_DIR / "04_networks_epidemics.ipynb"
    nbf.write(nb, path)
    print("wrote", path)


def build_00() -> None:
    cells = _cells(
        [
            (
                "md",
                """# Lightning demo: complexity science in 60 seconds

Five classic systems, one theme: **simple local rules → surprising global order**. Hit *Run All* (▶▶ in the toolbar) and scroll.

## The full tour

| Route | Notebooks | What you get |
|---|---|---|
| **Core five** | `01` automata → `02` chaos → `03` agents → `04` networks → `05` black holes | the standard topics, with interactive dials |
| **The atlas** | `06` phase diagrams | every model swept into heatmap regimes + universality measured |
| **Frontiers** | `07` criticality → `08` sync & games → `09` natural patterns → `10` chaos gallery → `12` econ & geopolitics → `13` tipping & cascades → `14` evolution → `15` scaling laws → `16` renormalization | one topic per notebook |
| **Play & prove it** | `11` playground · the web app in `web/` · `17` exercises | five interactive toys and sixteen exercises |

New to the lab? Run this demo, then take the **core five** in order. Each notebook stands alone, but later ones refer back to earlier ones.""",
            ),
            (
                "code",
                """%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt

from complexity_lab.cellular_automata import ElementaryCA, GameOfLife
from complexity_lab.chaos.logistic_map import bifurcation_samples
from complexity_lab.agents.boids import Boids
from complexity_lab.networks.graphs import barabasi_albert, erdos_renyi
from complexity_lab.networks.epidemics import SIRNetwork, final_size_curve
from complexity_lab import viz""",
            ),
            (
                "md",
                """### 1 · Cellular automata: 256 rules, 8 bits each
One black cell + Rule 30 (left) makes effective randomness; Rule 110 (right) is Turing-complete.""",
            ),
            (
                "code",
                """fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, rule in zip(axes, (30, 110)):
    ca = ElementaryCA(rule=rule, width=121)
    ca.single_seed()
    ax.imshow(ca.evolve(steps=70), cmap="Greys", interpolation="nearest")
    ax.set_title(f"Rule {rule}")
    ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout();""",
            ),
            (
                "md",
                """### 2 · Game of Life: a random soup settling down
Random 25% fill, B3/S23: a violent transient, then a slow "debris field" of still lifes, oscillators and gliders.""",
            ),
            (
                "code",
                """life = GameOfLife(shape=(70, 70), wrap=True)
life.randomize(density=0.25, seed=7)
start = life.grid.copy()
pops = [life.population]
for _ in range(150):
    life.step()
    pops.append(life.population)

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
viz.grid_imshow(axes[0], start, title="t = 0 (random soup)")
viz.grid_imshow(axes[1], life.grid, title=f"t = {life.generation} (debris field)")
axes[2].plot(pops, color="C0")
axes[2].set_xlabel("generation"); axes[2].set_ylabel("population")
axes[2].set_title("Violent transient, then decay")
fig.tight_layout();""",
            ),
            (
                "md",
                """### 3 · Chaos: the bifurcation diagram
Turn the growth dial `r` on `x → r·x·(1−x)`: steady → cycles of 2, 4, 8, … → chaos at r ≈ 3.57. One line of algebra; the period-doubling cascade is universal (Feigenbaum 1978).""",
            ),
            (
                "code",
                """rs, xs = bifurcation_samples(np.linspace(2.5, 4.0, 900), n_transient=300, n_sample=40)

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(rs, xs, ",", color="C0", alpha=0.35)
ax.axvline(3.5699, color="crimson", ls="--", lw=1)
ax.text(3.575, 0.03, "chaos", color="crimson")
ax.set_xlabel("growth rate r"); ax.set_ylabel("attractor values of x")
ax.set_title("The logistic map's period-doubling route to chaos");""",
            ),
            (
                "md",
                """### 4 · Agents: flocking with no leader
150 boids, three local rules (separate / align / cohere). Watch the order parameter, the length of the average heading (0 when headings are random, 1 when all agree): gas → flock in about 200 steps.""",
            ),
            (
                "code",
                """flock = Boids(n_boids=150, seed=3)
snap0 = flock.positions.copy()
orders = [flock.order_parameter()]
for _ in range(200):
    flock.step()
    orders.append(flock.order_parameter())

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
axes[0].scatter(snap0[:, 0], snap0[:, 1], s=10, color="C0")
axes[0].set_title("t = 0: gas")
axes[1].scatter(flock.positions[:, 0], flock.positions[:, 1], s=10, color="C0")
axes[1].set_title("t = 200: flocks")
axes[2].plot(orders, color="C1")
axes[2].set_xlabel("step"); axes[2].set_ylabel("order |⟨v̂⟩|")
axes[2].set_title("Alignment crystallises")
for ax in axes[:2]:
    ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
fig.tight_layout();""",
            ),
            (
                "md",
                """### 5 · Networks: hubs carry epidemics below the threshold

Same pathogen, same average degree. At a high β (left) the two networks have nearly the same epidemic, because almost everyone is infected either way. Sweep β down through the classic threshold (right, dashed line) and they separate: the hub network is still infecting a noticeable share while the homogeneous one has all but stopped.""",
            ),
            (
                "code",
                """n = 350
er_net = erdos_renyi(n, mean_degree=6, seed=10)
ba_net = barabasi_albert(n, m=3, seed=10)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
for g, label, color in ((er_net, "Erdős-Rényi", "C0"), (ba_net, "Barabási-Albert", "C3")):
    model = SIRNetwork(g, beta=0.15, gamma=0.1, seed=42)
    model.seed_infection(5)
    hist = model.run(120)
    ax1.plot(hist[:, 1], color=color, lw=2,
             label=f"{label} — final size {model.final_size:.0%}")
ax1.set_xlabel("time"); ax1.set_ylabel("infected"); ax1.legend()
ax1.set_title("Two epidemics, identical β, γ, ⟨k⟩")

threshold = 0.1 / 6
betas = np.round(np.concatenate([np.linspace(0.008, 0.02, 7), np.linspace(0.03, 0.12, 10)]), 4)
sizes_er = final_size_curve(er_net, betas, n_trials=30, seed=1)
sizes_ba = final_size_curve(ba_net, betas, n_trials=30, seed=2)
ax2.plot(betas, sizes_er, "o-", color="C0", label="Erdős–Rényi")
ax2.plot(betas, sizes_ba, "s-", color="C3", label="Barabási–Albert")
ax2.axvline(threshold, color="grey", ls="--", lw=1, label="classic threshold β = γ/⟨k⟩")
ax2.set_xlabel("infection probability per step, β"); ax2.set_ylabel("share infected"); ax2.set_ylim(0, 1.02)
ax2.legend(fontsize=8)
ax2.set_title("Below the classic threshold, hubs still carry the epidemic")

print(f"classic threshold: β = {threshold:.4f}")
print("   β    | infected, ER | infected, BA")
for b, e, s in zip(betas, sizes_er, sizes_ba):
    print(f"  {b:.4f} |     {e:5.1%}    |     {s:5.1%}    {'<- below the threshold' if b < threshold else ''}")
fig.tight_layout();""",
            ),
            (
                "md",
                """## What the demo shows

Complicated, organised or unpredictable behaviour can come from simple rules plus interaction.

Next, open the topic notebooks in order. Several of them save an animated GIF (glider gun, ant highway, rotating butterfly, fractal zoom, flocking, predator-prey waves, segregating city, epidemic on a network) to `outputs/`.""",
            ),
        ]
    )
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}})
    path = NOTEBOOKS_DIR / "00_demo.ipynb"
    nbf.write(nb, path)
    print("wrote", path)


def build_05() -> None:
    cells = _cells(
        [
            (
                "md",
                """# 05 · Black Holes: Gravity as a Nonlinear Dynamical System

Around a Schwarzschild black hole the orbit equation differs from Newton's by a *single extra term*:

$$u'' + u = \\frac{M}{L^2} + 3Mu^2, \\qquad u \\equiv 1/r$$

Here M is the hole's mass and L the orbiting particle's angular momentum per unit mass. The `3Mu²` term comes from general relativity. It produces perihelion precession (Mercury's 43″/century) and an innermost stable orbit, inside which circular orbits are unstable. For light the equation is `u'' + u = 3Mu²`, which gives a photon sphere and a boundary between capture and escape. Units: G = c = 1, M = 1 (horizon r = 2, photon sphere r = 3, ISCO r = 6).""",
            ),
            (
                "code",
                """%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt

from complexity_lab import viz
from complexity_lab.relativity import (
    B_CRIT, ISCO, PHOTON_SPHERE, RS,
    deflection_angle, plunge_orbit, ray_paths, render_disk, timelike_orbit,
)

print(f"horizon r_s = {RS}   photon sphere = {PHOTON_SPHERE}   ISCO = {ISCO}   b_crit = {B_CRIT:.3f}")""",
            ),
            (
                "md",
                """## 1 · Particle orbits: rosettes, precession, and the plunge

Newtonian ellipses close; GR ellipses precess. Each radial oscillation overshoots by about `6πM/p`, where the semi-latus rectum `p` measures the orbit's size (its closest and farthest points are `p/(1+e)` and `p/(1−e)`), so the orbit traces a rosette. Einstein computed this advance for Mercury in 1915.""",
            ),
            (
                "code",
                """res = timelike_orbit(p=15, e=0.5, n_orbits=5)

fig, ax = plt.subplots(figsize=(6.5, 6), subplot_kw={"projection": "polar"})
ax.plot(res.phi, res.r, lw=1.2, color="C0")
ax.set_title(f"Precessing rosette (p={15}, e={0.5})\\nadvance = {res.precession_per_orbit:.2f} rad/orbit vs $6\\\\pi M/p$ = {6*np.pi/15:.2f}")
ax.grid(alpha=0.3);""",
            ),
            (
                "code",
                """ps = np.array([14, 16, 20, 30, 50, 100, 200])
measured = [timelike_orbit(p=p, e=0.5, n_orbits=3).precession_per_orbit for p in ps]

fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.loglog(ps, measured, "o", label="measured advance", color="C0")
kk = np.logspace(np.log10(14), np.log10(200))
ax.loglog(kk, 6 * np.pi / kk, "--", label="Einstein: $6\\\\pi M/p$", color="C3")
ax.set_xlabel("semi-latus rectum p  [M]")
ax.set_ylabel("precession per orbit [rad]")
ax.legend(); ax.set_title("Precession: exact geodesics vs the weak-field law");""",
            ),
            (
                "md",
                """The weak-field law and the exact orbits agree far out; near the hole the true precession runs ahead, because the `3Mu²` term grows as the orbit tightens.

**The ISCO.** Circular orbits exist down to r = 3M, the photon sphere, but only those outside r = 6M, the innermost stable circular orbit, are *stable*. Between 3M and 6M a circle is possible and unstable. Start a star at r = 5.4M with 97 % of the circular angular momentum and watch it spiral in: a dynamical instability, not a stronger force.""",
            ),
            (
                "code",
                """plunge = plunge_orbit(r0=5.4)
stable = timelike_orbit(p=24, e=0.1, n_orbits=3)

fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), subplot_kw={"projection": "polar"})
axes[0].plot(stable.phi, stable.r, lw=1.2, color="C0")
axes[0].set_title(f"p=24, e=0.1 — bound rosette forever")
axes[1].plot(plunge.phi, plunge.r, lw=1.5, color="C3")
axes[1].plot(np.linspace(0, 2*np.pi, 200), np.full(200, ISCO), "--", color="grey", lw=1)
axes[1].set_title(f"started at r=5.4 (inside ISCO=6) — the plunge")
for ax in axes:
    ax.set_rmax(30); ax.grid(alpha=0.3);""",
            ),
            (
                "md",
                """## 2 · Light: bending, photon sphere, capture

For photons the same equation loses the source term: `u'' + u = 3Mu²`. Far away light bends by Einstein's 1915 result `δφ ≈ 4M/b` (twice the Newtonian value; the 1919 eclipse expeditions tested it). Near the hole the deflection runs away logarithmically, and below the critical impact parameter `b_c = 3√3 M ≈ 5.196` light does not escape at all. The shadow of a black hole is therefore *wider than the hole*: diameter ≈ 2·b_c ≈ 10.4M vs horizon 4M.""",
            ),
            (
                "code",
                """bs = np.array([4.6, 4.9, 5.1, 5.5, 6.0, 7.0, 8.5, 10.0, 12.0, 15.0])
x0 = np.stack([np.full(bs.size, -55.0), bs, np.zeros(bs.size)], axis=1)
v0 = np.tile([1.0, 0.0, 0.0], (bs.size, 1))
paths, captured = ray_paths(x0, v0, max_steps=8000, escape_r=80.0)

fig, ax = plt.subplots(figsize=(9.5, 6))
th = np.linspace(0, 2 * np.pi, 100)
ax.fill(2 * np.cos(th), 2 * np.sin(th), color="k")                       # horizon
ax.plot(3 * np.cos(th), 3 * np.sin(th), "--", color="grey", lw=1)        # photon sphere
for i, b in enumerate(bs):
    ax.plot(paths[i, :, 0], paths[i, :, 1], lw=1.2,
            color="C3" if captured[i] else "C0")
ax.plot([], [], color="C3", label=f"captured (b < {B_CRIT:.2f})")
ax.plot([], [], color="C0", label=f"escapes (b > {B_CRIT:.2f})")
ax.set_xlim(-55, 55); ax.set_ylim(-14, 30)
ax.set_aspect("equal"); ax.grid(alpha=0.25)
ax.legend(loc="lower left")
ax.set_title("A parallel beam meets a black hole");""",
            ),
            (
                "md",
                """### The photon dial

The slider sets the impact parameter `b`. At small `b` the photon is captured; at large `b` its path bends a little. Just above `b_c` = 3√3 ≈ 5.196, the ray whips around the photon sphere, loops, and escapes: the photon ring in the image below is made of these near-misses. Move the slider *very* slowly around 5.2.""",
            ),
            (
                "code",
                """from ipywidgets import interact
import ipywidgets as widgets

def ray_demo(b=6.0):
    x0 = np.array([[-30.0, b, 0.0]])
    paths, captured = ray_paths(x0, np.array([[1.0, 0.0, 0.0]]), max_steps=4000, escape_r=60.0)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(paths[0, :, 0], paths[0, :, 1], lw=2, color="C3" if captured[0] else "C0")
    th = np.linspace(0, 2 * np.pi, 100)
    ax.fill(2 * np.cos(th), 2 * np.sin(th), color="k")
    ax.plot(3 * np.cos(th), 3 * np.sin(th), "--", color="grey", lw=1)
    ax.axhline(B_CRIT, color="grey", ls=":", lw=1)
    ax.text(-28, B_CRIT + 0.3, f"$b_c$ = {B_CRIT:.3f}", fontsize=9, color="grey")
    ax.set_xlim(-30, 30); ax.set_ylim(-14, 22); ax.set_aspect("equal"); ax.grid(alpha=0.25)
    ax.set_title(f"b = {b:.2f} — {'CAPTURED' if captured[0] else 'escapes'}")
    plt.show()

interact(ray_demo, b=widgets.FloatSlider(value=6.0, min=2.0, max=12.0, step=0.02));""",
            ),
            (
                "code",
                """b_grid = np.linspace(B_CRIT * 1.02, 40, 40)
deflections = np.array([deflection_angle(b) for b in b_grid])

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.semilogy(b_grid, deflections, "o-", ms=4, color="C0", label="exact geodesics")
bb = np.linspace(6, 40, 100)
ax.semilogy(bb, 4 / bb + 15 * np.pi / 4 / bb**2, "--", color="C3", label="$4M/b + 15\\\\pi M^2/4b^2$")
ax.axvline(B_CRIT, color="grey", ls=":", label=f"$b_c = 3\\\\sqrt{{3}}M = {B_CRIT:.3f}$")
ax.set_xlabel("impact parameter b  [M]")
ax.set_ylabel("deflection angle [rad]")
ax.legend(); ax.set_title("Deflection diverges as b → b_crit (log scale)");""",
            ),
            (
                "md",
                """### Orbit dial: from precession to plunge

Tighten the orbit (smaller `p`) and watch the rosette wind up faster and faster. Below the separatrix p = (6 + 2e)M no bound orbit has that shape, and a star started at rest radially at r = p/(1+e) falls into the hole. For a circle (e = 0) the separatrix is the ISCO at 6M, which is why a thin accretion disk has an inner edge.""",
            ),
            (
                "code",
                """def orbit_demo(p=15.0, e=0.5):
    res = timelike_orbit(p=p, e=e, n_orbits=3)
    if not res.captured and res.precession_per_orbit is None:     # near the separatrix one radial swing takes several turns
        res = timelike_orbit(p=p, e=e, n_orbits=10)
    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw={"projection": "polar"})
    ax.plot(res.phi, res.r, lw=1.3, color="C3" if res.captured else "C0")
    if res.captured:
        title = f"p={p:.0f}, e={e:.1f} — PLUNGED through the horizon"
    elif res.precession_per_orbit is not None:
        title = f"p={p:.0f}, e={e:.1f} — advance {res.precession_per_orbit:.2f} rad/orbit"
    elif e == 0:
        title = f"r={p:.0f} — a circle: no periapsis to advance"
    else:
        title = f"p={p:.0f}, e={e:.1f} — bound, still whirling"
    ax.set_title(title)
    inner = res.r[res.r < 200]
    ax.set_rmax(float(min(60, inner.max() if inner.size else 30)))
    ax.grid(alpha=0.3)
    plt.show()

interact(orbit_demo, p=widgets.FloatSlider(value=15, min=6, max=40, step=0.5),
         e=widgets.FloatSlider(value=0.5, min=0.0, max=0.7, step=0.05));""",
            ),
            (
                "md",
                """### Mercury's 43 arcseconds per century

Mercury's perihelion advances by about 5600″ per century. Nearly all of that was accounted for by the precession of the equinoxes and by the pull of the other planets, but about **43″ per century** was left over (Clemence 1947), and nobody could explain it. General relativity does, with `6πM/p` of advance per orbit. Mercury's elements: semi-major axis a = 5.79×10¹⁰ m, eccentricity e = 0.2056, period 88 days, so 415 orbits per century. The Sun's `GM/c²` is 1.477 km, and that is our unit of length: Mercury's `p = a(1 − e²)` is 3.76×10⁷ in those units.

The predicted advance is 5×10⁻⁷ rad per orbit, too small for our integrator to resolve directly. So we do what the weak-field law invites: measure the precession on orbits far tighter than Mercury's, where it is larger, multiply by `p`, and watch the product converge to `6πM`.""",
            ),
            (
                "code",
                """from complexity_lab.relativity import (
    MERCURY_A_M, MERCURY_E, MERCURY_PERIOD_DAYS, SUN_GM_OVER_C2_M,
    mercury_precession, weak_field_precession_constant,
)

# C(p) = p × (precession per orbit). Einstein's law says C = 6πM exactly
# in the limit p → ∞; at finite p, C is a little larger (higher-order terms).
p_grid = np.array([200.0, 400.0, 800.0, 1600.0, 3200.0, 6400.0])
c_infinity, c_measured = weak_field_precession_constant(p_grid, e=MERCURY_E)

fig, ax = plt.subplots(figsize=(8, 4.2))
ax.semilogx(p_grid, c_measured, "o-", label="measured: p × Δφ")
ax.axhline(6 * np.pi, color="C3", ls="--", label="Einstein's law: 6πM")
ax.set_ylim(18.75, 19.75)
ax.set_xlabel("semi-latus rectum p  [M]")
ax.set_ylabel("p × Δφ  [rad]")
ax.legend(); ax.set_title("p × Δφ settles onto 6πM as the orbit widens")

p_mercury = MERCURY_A_M * (1 - MERCURY_E**2) / SUN_GM_OVER_C2_M
print(f"6π = {6 * np.pi:.4f}; extrapolated limit = {c_infinity:.4f} "
      f"({100 * (c_infinity / (6 * np.pi) - 1):+.3f}%)")
print(f"excess over 6πM at each p: {np.round(100 * (c_measured / (6 * np.pi) - 1), 2)} %")
print(f"Mercury: p = {p_mercury:.2e} M, advance {6 * np.pi / p_mercury:.2e} rad per orbit")
print(f"prediction: {mercury_precession():.2f} arcsec/century   (observed anomaly: 43.0)")""",
            ),
            (
                "md",
                """**43.0″ per century.** The measured `p·Δφ` sits above `6πM` and the excess *halves every time p doubles*: 2.31 %, 1.14 %, 0.57 %, 0.28 % … That is a correction of order `M/p`, exactly what an expansion in the weak field predicts, and the extrapolation to `p → ∞` lands on `6πM` to 0.01 %. At Mercury's `p` the same correction is two parts in ten million, so the leading-order law *is* the prediction. In 1915 Einstein got this result straight from his new field equations and, by his own account, it gave him heart palpitations.

## 3 · The view: ray-tracing the accretion disk

Every pixel of the image below is a photon traced *backwards* from a camera through curved spacetime, integrated until it crosses the thin disk (r from 6M to 15M, glowing hotter inward), falls into the hole, or escapes to the starfield. What you see:

- the **black shadow** (~10.4M across, larger than the horizon, because every ray with b < b_c is captured),
- the disk's **far side lensed over and under the hole**: you see the back of the disk because gravity bends its light around to you,
- the **photon ring** hugging the shadow (light that orbited before escaping),
- **Doppler beaming**: the side of the disk rotating toward us is brighter, and **gravitational redshift** dimming the innermost gas. At the inner edge, r = 6M, the gas circles at half the speed of light, and brightness goes as the cube of the frequency shift: 27 to 1 between gas coming straight at us and gas going straight away (`disk_shift` computes it).""",
            ),
            (
                "code",
                """img80 = render_disk(width=320, height=220, camera_r=26.0, inclination_deg=80.0)
img89 = render_disk(width=320, height=220, camera_r=26.0, inclination_deg=89.0)

fig, axes = plt.subplots(2, 1, figsize=(8.5, 11))
for ax, img, inc in zip(axes, (img80, img89), (80, 89)):
    ax.imshow(img, interpolation="bilinear")
    ax.set_title(f"inclination {inc}° — Doppler-bright side, lensed far side, photon ring")
    ax.axis("off")
fig.tight_layout()
plt.imsave(str(viz.OUTPUTS_DIR / "black_hole_80.png"), img80)
print("saved still to outputs/black_hole_80.png");""",
            ),
            (
                "code",
                """fig, ax = plt.subplots(figsize=(6.5, 4.5))
img = ax.imshow(render_disk(width=140, height=100, camera_r=26.0, inclination_deg=80.0, azimuth_deg=0))
ax.axis("off")

frames = []
def update(i):
    azimuth = i * 30
    frame = render_disk(width=140, height=100, camera_r=26.0,
                        inclination_deg=80.0, azimuth_deg=azimuth)
    img.set_data(frame)
    ax.set_title(f"Orbiting the hole — azimuth {azimuth}°")
    return (img,)

gif = viz.save_gif(update, "black_hole_orbit.gif", n_frames=12, fps=5, fig=fig)
print("saved:", gif.name)""",
            ),
            (
                "md",
                """## Takeaways

- **One extra term changes the orbits.** `3Mu²` turns closed ellipses into precessing rosettes, adds the ISCO instability, and gives light a capture boundary.
- **The shadow is bigger than the hole**: gravitational lensing enlarges the silhouette to ~5.2M radius; what the Event Horizon Telescope Collaboration (2019) imaged in M87* is this lensed shadow, not the horizon.

**Next:** `06_phase_diagrams.ipynb`: order parameters, and two universal numbers measured against their accepted values.""",
            ),
        ]
    )
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}})
    path = NOTEBOOKS_DIR / "05_black_holes.ipynb"
    nbf.write(nb, path)
    print("wrote", path)


def build_06() -> None:
    cells = _cells(
        [
            (
                "md",
                """# 06 · Phase Diagrams: Maps of Model Behaviour

One simulation shows one outcome. This notebook draws **maps**: order parameters measured across planes of control parameters, with regimes appearing as regions of colour and phase boundaries as their edges. A single run shows whether one city segregates; a map shows at which settings cities do.

Then **universality**. Very different systems fall into a few *universality classes*, and inside a class the exponents and constants are exactly the same: every smooth one-humped map doubles its period at Feigenbaum's rate δ, whatever its formula (Feigenbaum 1978), and percolation has the same exponents on any two-dimensional lattice (Stauffer & Aharony 1994). Different classes have different numbers. We measure Feigenbaum's δ and the percolation exponents from *our own simulations* and compare with the textbook numbers.

Each sweep averages several seeds; every panel takes a minute or two, so let them run.""",
            ),
            (
                "code",
                """%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt

from complexity_lab import viz
from complexity_lab.sweeps import (
    boids_order_sweep, life_rule_sweep,
    schelling_segregation_sweep, sir_final_size_sweep,
)
from complexity_lab.chaos.logistic_map import iterate
from complexity_lab.criticality.percolation import percolation_sweep""",
            ),
            (
                "md",
                """## 1 · Four phase diagrams""",
            ),
            (
                "md",
                """**Schelling.** Segregation index across (threshold × density), after 30 rounds on a 40×40 grid. Random mixing scores about 0.5. Read the map left to right: even at threshold 0.15 the index is already 0.53–0.57, it climbs to 0.92–0.99 by 0.55–0.65, and then it falls, to 0.57–0.72 at 0.75 and 0.50–0.51 at 0.85. Those two columns mean different things. At 0.75, six like neighbours in eight, the city is only slow: left alone, cities 70 % to 90 % full settled after 97 to 283 rounds with an index of about 0.997, so here the map shows its 30-round limit. At 0.85 the agents ask for seven in eight, more than the city can give, so they keep moving, and the moving keeps the city mixed: about 0.5, and still churning, after 3,000 rounds. Density matters far less than the threshold: from 70 % to 97 % full the rows look alike, except that the fullest city starts to lose segregation early (0.85 at 0.65).""",
            ),
            (
                "code",
                """thresholds = np.arange(0.15, 0.86, 0.1)
densities = np.array([0.70, 0.80, 0.90, 0.97])
M_sch = schelling_segregation_sweep(thresholds, densities, L=40, rounds=30, seed=1)

fig, ax = plt.subplots(figsize=(7, 4.6))
viz.heatmap(ax, M_sch.T, thresholds, densities,
            xlabel="tolerance threshold", ylabel="occupancy density",
            title="Schelling segregation index")""",
            ),
            (
                "md",
                """**Boids.** Order parameter across (separation × cohesion), 100 boids after 150 steps, one run per cell. No phase boundary shows here. The cells run from under 0.4 to over 0.9, scattered with no trend along either weight, and with one run per cell the map cannot tell a weak trend from run-to-run scatter. The scatter is wide: over twenty other seeds the lowest cell fell anywhere from 0.05 to 0.39. The flock is also sensitive to its start. Moving one bird by about a trillionth of a unit shifts the lowest cell of this map between 0.28 and 0.36, so the last digits here can differ from one computer to the next. In Vicsek et al.'s (1995) model it is noise that carries a flock between disorder and order; these boids have no noise term, so this map has no knob that would show that transition.""",
            ),
            (
                "code",
                """seps = np.arange(0.2, 2.81, 0.4)
cohs = np.arange(0.1, 1.61, 0.3)
M_boids = boids_order_sweep(seps, cohs, n_boids=100, steps=150, seed=2)

fig, ax = plt.subplots(figsize=(7, 4.6))
viz.heatmap(ax, M_boids.T, seps, cohs,
            xlabel="separation weight", ylabel="cohesion weight",
            title="Boids order parameter |⟨v̂⟩|")""",
            ),
            (
                "md",
                """**Epidemics.** Final size across (β × mean degree), with recovery rate γ = 0.1. The white dashed curve is the mean-field onset R₀ = β⟨k⟩/γ = 1. On the denser networks (⟨k⟩ = 4 to 9) the measured edge sits close to it. On the sparsest (⟨k⟩ = 2) the outbreak comes late: the final size stays at or below 0.14 up to β ≈ 0.08, where the curve predicts onset at 0.05. The curve lets a sick node pass the disease on at rate β for as long as it is sick. Here each step an infected node infects each neighbour with probability β and then recovers with probability γ, so the chance that it ever infects a given neighbour is T = β/(β + γ − βγ), never more than 1. On a random network an outbreak needs T⟨k⟩ > 1 (Newman 2002), which puts the onset at β = γ/(⟨k⟩ − 1 + γ): 0.091 at ⟨k⟩ = 2, 0.048 at 3, 0.032 at 4, 0.020 at 6 and 0.012 at 9 (the dotted curve). The two curves differ most where nodes have few links. Below we'll see what hubs do to that edge.""",
            ),
            (
                "code",
                """betas = np.linspace(0.01, 0.12, 9)
degs = np.array([2.0, 3.0, 4.0, 6.0, 9.0])
M_sir = sir_final_size_sweep(betas, degs, n=250, n_trials=4, seed=3)

fig, ax = plt.subplots(figsize=(7, 4.6))
viz.heatmap(ax, M_sir.T, betas, degs,
            xlabel="infection probability per step, β", ylabel="mean degree ⟨k⟩",
            title="SIR final size")
box = ax.get_xlim(), ax.get_ylim()                 # keep the view on the map, not the curves
x = np.linspace(0.005, 0.13, 50)
ax.plot(x, 0.1 / x, "w--", lw=1.5, label="$R_0=1$: $\\\\beta\\\\langle k\\\\rangle/\\\\gamma$")
ax.plot(x, 0.1 / x + 0.9, "w:", lw=1.5, label="$T\\\\langle k\\\\rangle=1$ (Newman 2002)")
ax.set_xlim(box[0]); ax.set_ylim(box[1])
ax.legend(loc="upper right", fontsize=8, facecolor="0.25", labelcolor="w");""",
            ),
            (
                "md",
                """**Life in rule space.** Live density after 100 generations from a 35 % random soup, for rules with one birth count (B2, B3 or B4) and one survival count (S1 to S4). Only the B2 rules keep the grid alive, at 0.22–0.27 whatever the survival count; with birth on 3 or 4 the soup dies down to 0.04 or less. Conway's rule needs two survival counts (B3/S23), so it is not on this map: notebook 01 runs it.""",
            ),
            (
                "code",
                """births = np.array([2, 3, 4])
survives = np.array([1, 2, 3, 4])
M_life = life_rule_sweep(births, survives, L=40, steps=100, seed=4)

fig, ax = plt.subplots(figsize=(6.5, 4))
viz.heatmap(ax, M_life.T, births, survives,
            xlabel="birth rule B", ylabel="survival rule S",
            title="Game-of-Life rule space: surviving density")
for i, b in enumerate(births):
    for j, s in enumerate(survives):
        ax.text(b, s, f"{M_life[i, j]:.2f}", ha="center", va="center",
                color="w" if M_life[i, j] < 0.5 else "k", fontsize=9);""",
            ),
            (
                "md",
                """## 2 · Universality: the same numbers in different systems

**Feigenbaum's δ.** In the logistic map the period doublings arrive at r = 3, 3.4495, 3.5441, 3.5644 … Each gap is about 4.67 times shorter than the last, and that ratio, δ ≈ 4.6692, is the same for every map with a quadratic maximum. An experiment on convecting mercury measured 4.4 (Libchaber, Laroche & Fauve 1982).

Measuring δ from the points where a cycle is *born* is awkward: right at the birth, orbits settle onto the new cycle arbitrarily slowly, so "what is the period?" has no sharp answer. The clean route uses the **superstable** points rₙ, where x = 0.5 itself lies on the cycle of period 2ⁿ⁻¹ and the cycle's multiplier is exactly zero. They are located by solving one equation, f^(2ⁿ⁻¹)(0.5) = 0.5, and their gaps shrink by the same δ.""",
            ),
            (
                "code",
                """from complexity_lab.chaos.logistic_map import FEIGENBAUM_DELTA, feigenbaum_delta, superstable_r

levels = np.arange(2, 13)
r_values = [superstable_r(n) for n in levels]
estimates = feigenbaum_delta(12)                 # one estimate per n = 3 … 12

print(" n  period      superstable r_n")
for n, r in zip(levels, r_values):
    print(f"{n:2d}  {2 ** (n - 1):6d}   {r:.12f}")
r_accumulation = r_values[-1] + (r_values[-1] - r_values[-2]) / (estimates[-1] - 1)
print(f"\\naccumulation point r∞ ≈ {r_accumulation:.9f}")
print(f"δ estimates, n = 3 … 12:  {np.round(estimates, 7)}")
print(f"Feigenbaum's constant:    {FEIGENBAUM_DELTA:.7f}")
print(f"last estimate is off by {abs(estimates[-1] - FEIGENBAUM_DELTA):.1e}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.2))
ax1.plot(levels, r_values, "o-", color="C0")
ax1.axhline(r_accumulation, color="C3", ls="--", lw=1, label="accumulation point r∞")
ax1.set_xlabel("n"); ax1.set_ylabel("superstable $r_n$")
ax1.set_title("The $r_n$ pile up on a single value"); ax1.legend()
n_est = np.arange(3, 3 + len(estimates))
ax2.plot(n_est, estimates, "o-", color="C0", label="ratio of successive gaps")
ax2.axhline(FEIGENBAUM_DELTA, color="C3", ls="--", label=f"δ = {FEIGENBAUM_DELTA:.4f}")
ax2.set_ylim(4.60, 4.75); ax2.set_xlabel("n"); ax2.set_ylabel("gap ratio")
ax2.set_title("Closing in on δ"); ax2.legend()
fig.tight_layout();""",
            ),
            (
                "md",
                """The last estimate agrees with the accepted constant to seven decimal places. The first ones do not, and that is expected: they still remember the particular map they came from. Universality is a statement about the limit, not about the first few levels.

**Percolation exponents.** At p_c the number of clusters of size s falls off as a power law, n(s) ∝ s^−τ, and in two dimensions the exponent is known exactly: τ = 187/91 ≈ 2.055 (from the exponents of den Nijs 1979 and Nienhuis 1982). The answer depends on which clusters you count. On an open lattice every cluster that meets an edge is cut short, and there are so many of them that a fit comes out near 1.8. So the clusters are counted on the same grid wrapped into a torus (periodic boundaries, no edges), leaving out the largest cluster, the one that would span. The power law is still cut off by the size of the lattice: at p_c the largest cluster grows like L^(91/48) ≈ L^1.9. So the fit uses a window that avoids both the tiny clusters (which carry non-universal corrections) and that cutoff.""",
            ),
            (
                "code",
                """from complexity_lab.criticality import TAU_2D, cluster_size_histogram, critical_cluster_exponent

# lattice size, fitting window (smallest and largest cluster counted), number of lattices pooled
cases = [(50, 8, 150, 800), (100, 10, 600, 400), (200, 12, 2500, 250), (400, 15, 10_000, 50)]
results = [(L, critical_cluster_exponent(L, lo, hi, trials, seed=10_000))
           for L, lo, hi, trials in cases]

centres, counts = cluster_size_histogram(200, 12, 2500, 250, seed=10_000)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.2))
ax1.loglog(centres, counts, "o", color="C0", label="cluster counts, 200×200 lattice")
ax1.loglog(centres, counts[0] * (centres / centres[0]) ** (1 - TAU_2D), "--", color="C3",
           label=f"exact exponent τ = 187/91")
ax1.set_xlabel("cluster size s"); ax1.set_ylabel("count per log bin")
ax1.set_title("The cluster-size distribution at p$_c$"); ax1.legend()

sizes = [L for L, _ in results]
taus = [t for _, t in results]
ax2.semilogx(sizes, taus, "o-", color="C0", label="measured τ")
ax2.axhline(TAU_2D, color="C3", ls="--", label="exact 187/91")
for L, t in results:
    ax2.annotate(f"{100 * (t / TAU_2D - 1):+.1f} %", (L, t), textcoords="offset points",
                 xytext=(0, 9), ha="center", fontsize=9)
ax2.set_xlabel("lattice size L"); ax2.set_ylabel("fitted exponent τ")
ax2.set_ylim(1.90, 2.15); ax2.set_title("Within a few percent at every size"); ax2.legend()
fig.tight_layout()

print(f"exact τ = 187/91 = {TAU_2D:.4f}")
for L, t in results:
    print(f"L = {L:4d}:  τ = {t:.3f}   ({100 * (t / TAU_2D - 1):+.1f} %)")""",
            ),
            (
                "md",
                """At every size the exponent lands within 3 % of 187/91: 1.8 % low at 50, 1.6 % low at 100, 2.9 % low at 200 and 0.8 % high at 400. The error does not shrink steadily as the lattice grows, because only a handful of clusters reach the top of each window, so one set of trials scatters by a few percent from the next. The exponent belongs to the infinite lattice; these finite ones measure it to a few percent.

**What the two results share.** In each, a number computed from one particular system does not depend on that system's details. Notebook 16 looks at the same idea from the renormalization-group side.""",
            ),
            (
                "md",
                """## 3 · Two more maps: economics and opinions

**The policy plane**: the Gini coefficient (0 when everyone holds the same, near 1 when one agent holds everything) across (advantage × tax). **The opinion map**: final opinion spread across (tolerance ε × two-sided propaganda), with each half of the population pulled toward its own pole. Any propaganda above zero also puts up echo chambers: each half then meets only its own half. So the first column and the rest differ in two ways at once.""",
            ),
            (
                "code",
                """from complexity_lab.sweeps import wealth_gini_sweep, opinion_spread_sweep

advs = np.array([0.0, 0.2, 0.4, 0.6, 0.8])
taxes = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
M_wealth = wealth_gini_sweep(advs, taxes, n_agents=250, rounds=25,
                             n_transactions=2500, seed=11)

epsilons = np.array([0.2, 0.35, 0.5, 0.7, 0.95])
props = np.array([0.0, 0.01, 0.02, 0.04])
M_op = opinion_spread_sweep(epsilons, props, n_agents=250, rounds=30, seed=12)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))
viz.heatmap(ax1, M_wealth, taxes, advs, cmap="magma",
            xlabel="redistribution tax", ylabel="market advantage",
            title="Stationary Gini — the policy plane")
viz.heatmap(ax2, M_op, props, epsilons, cmap="viridis",
            xlabel="propaganda strength", ylabel="tolerance ε",
            title="Final opinion spread — the polarization map")
fig.tight_layout();

def show(matrix, rows, cols, row_name, col_name):
    print("           " + "  ".join(f"{col_name} {c:g}" for c in cols))
    for r, row in zip(rows, matrix):
        print(f"{row_name} {r:g}: " + "  ".join(f"{v:6.3f}" for v in row))

print("Gini coefficient:"); show(M_wealth, advs, taxes, "advantage", "tax")
print("opinion spread, 0 = consensus:"); show(M_op, epsilons, props, "tolerance", "propaganda")"""
            ),
            (
                "md",
                """Left: without tax (first column) the Gini coefficient climbs from 0.48 to 0.66 as advantage grows. A tax pulls it down everywhere and flattens the plane: at a 40 % tax the whole column lies between 0.03 and 0.14. Getting the Gini coefficient to about 0.2 takes a tax somewhere between 10 % and 20 % with no advantage, 20 % at an advantage of 0.4, and 30 % at 0.8. Redistribution matters with or without advantage.

Right: with no propaganda (first column) every tolerance above 0.2 ends in consensus, and ε = 0.2 ends fragmented. With propaganda on, the spread depends on its strength alone. It is about 0.14, 0.23 and 0.35 for strengths of 0.01, 0.02 and 0.04, nearly the same at every tolerance from 0.35 up. A high tolerance does not absorb two-sided media in this model. The echo chambers alone do little: with propaganda as weak as 10⁻⁹, the spread for tolerances from 0.5 up is about 0.01 and at most 0.04 over ten seeds, against at least 0.11 with propaganda at 0.01.""",
            ),
            (
                "md",
                """## Takeaways

- **A sweep shows what one run cannot.** The heatmaps show where behaviour changes, and a phase boundary is a prediction that can be tested.
- **Two exponents, measured and checked.** δ ≈ 4.6692 from the logistic map's superstable points, and τ = 187/91 from percolation clusters counted on a torus, to within a few percent. Each belongs to a whole class of systems, not only to the model that produced it here.
- **Order parameters make 'more or less' quantitative.** r for sync, |⟨v̂⟩| for flocking, spanning fraction for percolation, segregation index for cities.

**Next:** `07_criticality_percolation.ipynb`: sandpiles, forest fires, and the avalanches they share.""",
            ),
        ]
    )
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}})
    path = NOTEBOOKS_DIR / "06_phase_diagrams.ipynb"
    nbf.write(nb, path)
    print("wrote", path)


def build_07() -> None:
    cells = _cells(
        [
            (
                "md",
                """# 07 · Criticality & Avalanches: Systems That Tune Themselves

In an earthquake zone, stress builds slowly and steadily but quakes come in every magnitude. Stock markets can be calm for months and then crash. **Self-organised criticality (SOC)** is the proposal (Bak, Tang & Wiesenfeld, 1987) that such systems drive *themselves* to the critical point, with nothing to tune, and then obey power laws: avalanche sizes with no characteristic scale.

We build the two founding models:

1. **Abelian sandpile**: drop sand grain by grain; avalanches of all sizes emerge.
2. **Forest fire**: trees grow, lightning strikes, and fires clear patches of forest.

Then **percolation**, a critical phenomenon that does have to be tuned, for comparison.""",
            ),
            (
                "code",
                """%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt

from complexity_lab import viz
from complexity_lab.criticality import AbelianSandpile, ForestFire, SitePercolation, percolation_sweep""",
            ),
            (
                "md",
                """## 1 · The abelian sandpile""",
            ),
            (
                "md",
                """Rules: drop a grain on the centre. Any pile with ≥ 4 grains topples, giving one grain to each neighbour. Watch the pile grow to the critical slope, then every new grain triggers avalanches of unpredictable size:""",
            ),
            (
                "code",
                """pile = AbelianSandpile(41)
pile.drop_n(900)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
im = ax1.imshow(pile.grid, cmap="inferno")
fig.colorbar(im, ax=ax1, shrink=0.8)
ax1.set_title(f"Critical pile after {pile.total_grains} grains (heights ≤ 3)")
ax1.set_xticks([]); ax1.set_yticks([])

# A fresh pile: watch the transient into criticality.
fresh = AbelianSandpile(41)
means = []
for _ in range(40):
    fresh.drop_n(20)
    means.append(np.mean(fresh.avalanche_sizes[-20:]))
ax2.plot(np.arange(1, 41) * 20, means, color="C0")
ax2.set_xlabel("grains dropped")
ax2.set_ylabel("mean avalanche size")
ax2.set_title("The pile drives itself to the critical regime");""",
            ),
            (
                "md",
                """### The avalanche dial

Drop grains slowly and keep track of how big the avalanches are:""",
            ),
            (
                "code",
                """# The distribution of avalanche sizes after 4,000 grains on a 51 x 51 lattice.
settled = AbelianSandpile(51)
settled.drop_n(4000)
sizes = np.array(settled.avalanche_sizes)
sizes = sizes[sizes > 0]
print(f"{len(sizes)} avalanches; {np.mean(sizes == 1):.0%} were a single toppling")
print(f"median {np.median(sizes):.0f} topplings, 9 in 10 below {np.percentile(sizes, 90):.0f}, largest {sizes.max():,}")

edges = np.logspace(0, np.log10(sizes.max()), 14)
edges[-1] = sizes.max()          # exactly, or rounding can leave the largest avalanche out
hist, _ = np.histogram(sizes, bins=edges)
centres = np.sqrt(edges[:-1] * edges[1:])
keep = hist > 0
slope, intercept = np.polyfit(np.log10(centres[keep]), np.log10(hist[keep].astype(float)), 1)
fit_r2 = np.corrcoef(np.log10(centres[keep]), np.log10(hist[keep]))[0, 1] ** 2
print(f"a straight line fitted through the bins on log-log axes: slope {slope:.2f}, r² = {fit_r2:.2f}")

fig, ax = plt.subplots(figsize=(7.5, 4.4))
ax.loglog(centres[keep], hist[keep], "o", color="C0", label="avalanches")
ax.loglog(centres[keep], 10 ** (slope * np.log10(centres[keep]) + intercept), "--", color="C3",
          label=f"straight line, slope {slope:.2f}")
ax.set_xlabel("avalanche size (topplings)"); ax.set_ylabel("count in the bin")
ax.legend(); ax.set_title("Avalanche sizes: broad, but not a straight line on log-log axes");""",
            ),
            (
                "md",
                """Half of the 1,000 avalanches were a single toppling. The rest run from a handful to more than ten thousand with no peak in between: the median is 6 topplings, nine in ten are below 592, and the largest was 10,936. Beyond the single toppling no size stands out as typical.

The histogram is not a straight line on log-log axes, though. The line drawn through the bins has a slope of −0.32 and an r² of 0.85, and half the avalanches sit in the first bin. The defensible statement is "broadly distributed", not "a power law". Measuring a critical exponent takes far larger lattices and many more avalanches.""",
            ),
            (
                "md",
                """Drag the number of grains to watch the distribution build up. With a few hundred grains the pile is still small, and so are its avalanches: with 400 grains, nine in ten stay below 80 topplings."""
            ),
            (
                "code",
                """from ipywidgets import interact
import ipywidgets as widgets

def avalanche_demo(n_grains=4000):
    demo = AbelianSandpile(51)
    demo.drop_n(n_grains)
    sizes = np.array(demo.avalanche_sizes)            # a list until it is turned into an array
    sizes = sizes[sizes > 0]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bins = np.logspace(np.log10(max(sizes.min(), 1)), np.log10(sizes.max()), 16)
    bins[-1] = sizes.max()                            # exactly, so the largest is counted
    hist, edges = np.histogram(sizes, bins=bins)
    centers = np.sqrt(edges[:-1] * edges[1:])
    ax.loglog(centers[hist > 0], hist[hist > 0], "o", color="C0", label="avalanches")
    ax.set_xlabel("avalanche size (topplings)")
    ax.set_ylabel("count")
    tail = hist > 0
    if tail.sum() > 3:
        slope, _ = np.polyfit(np.log10(centers[tail]), np.log10(hist[tail].astype(float)), 1)
        first = int(np.argmax(tail))                 # anchor the line at the first non-empty bin
        ax.loglog(centers, hist[first] * (centers / centers[first]) ** slope, "--", color="C3",
                  label=f"straight line, slope ≈ {slope:.2f}")
    ax.legend()
    ax.set_title(f"Avalanche sizes after {n_grains} grains")
    plt.show()

interact(avalanche_demo, n_grains=widgets.IntSlider(value=4000, min=300, max=8000, step=100));""",
            ),
            (
                "md",
                """**Why "abelian"?** Abelian means the order does not matter. Give two identical piles the same grains in *different orders*, or topple their unstable cells in different orders, and they end in the same stable pile (Dhar 1990). That is what makes the stable piles an algebra. The ones the dynamics keeps coming back to, the *recurrent* piles, form a group under "add the heights cell by cell, then relax", and the group has an identity I: added to any recurrent pile S, it relaxes back to S. It belongs to the grid, not to any one pile, and it can be computed as I = stab(2·c_max − stab(2·c_max)), where c_max is the full pile with 3 grains on every cell. On a 61 × 61 grid it looks like this; the cell below checks that it is the identity.""",
            ),
            (
                "code",
                """from complexity_lab.criticality.sandpile import stabilize

pile_id = AbelianSandpile(61)
diamond = pile_id.identity_diamond()
full = np.full((61, 61), 3)                       # the full pile, recurrent
busy = AbelianSandpile(61); busy.grid[:] = 3; busy.drop_n(2000)   # another recurrent pile
print("I + I relaxes to I:          ", np.array_equal(stabilize(diamond + diamond), diamond))
print("I + full pile relaxes to it: ", np.array_equal(stabilize(diamond + full), full))
print("I + a busy pile relaxes to it:", np.array_equal(stabilize(diamond + busy.grid), busy.grid))

fig, ax = plt.subplots(figsize=(6, 6))
im = ax.imshow(diamond, cmap="coolwarm", vmin=0, vmax=3)
fig.colorbar(im, ax=ax, shrink=0.7, ticks=[0, 1, 2, 3], label="grains")
ax.set_title("The abelian identity: $I + \\\\mathcal{S} = \\\\mathcal{S}$")
ax.set_xticks([]); ax.set_yticks([]);""",
            ),
            (
                "md",
                """## 2 · The forest-fire model

Trees grow at rate p, lightning strikes at rate f, and fire spreads from a burning tree to its eight neighbours. With f far smaller than p the forest settles into a patchy landscape in which what burned last shapes what burns next. Watch the forest, and count what burns:""",
            ),
            (
                "code",
                """ff = ForestFire((60, 60), p_growth=0.05, f_ignite=1e-3, seed=5)
ff_cmap = plt.matplotlib.colors.ListedColormap(["#f5f7fa", "#2a9d8f", "#e63946"])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
im = ax1.imshow(ff.grid, cmap=ff_cmap, vmin=0, vmax=2, interpolation="nearest")
ax1.set_title(f"forest at t = {ff.time} (teal tree, red fire)")
ax1.set_xticks([]); ax1.set_yticks([])

for _ in range(1200):
    ff.step()
im.set_data(ff.grid)
ax1.set_title(f"forest at t = {ff.time}")
burned = np.array(ff.run(1200))              # trees ignited per step, over the whole forest
ax2.plot(burned, lw=0.8, color="C3")
ax2.set_xlabel("step"); ax2.set_ylabel("trees burned")
ax2.set_title("Trees burned per step, over the whole forest")

empty, trees, _ = ff.counts()
print(f"steps with burning: {len(burned)} of 1200;  trees standing at the end: {trees} of {ff.grid.size}")
print(f"trees burned per step: fewest {burned.min()}, median {np.median(burned):.0f}, most {burned.max()}")
print(f"lightning strikes expected per step at that tree count: {ff.f_ignite * trees:.1f}")""",
            ),
            (
                "md",
                """The forest reaches a steady state. Trees burn on every one of the 1,200 steps, between 61 and 222 a step with a median of 125, and about a quarter of the sites are standing at the end.

One caution. These are totals for the whole forest. Lightning strikes about once a step here and a fire can smoulder for many steps, so a step's total is not the size of a fire. This notebook does not measure the distribution of individual fire sizes, which is the claim the model is known for."""
            ),
            (
                "code",
                """fig, ax = plt.subplots(figsize=(5.5, 5.5))
img = ax.imshow(ff.grid, cmap=ff_cmap, vmin=0, vmax=2, interpolation="nearest")
ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
ax.set_title("Forest fire")

def update(i):
    ff.step()
    img.set_data(ff.grid)
    ax.set_title(f"Forest fire — t={ff.time}, burning={ff.counts()[2]}")
    return (img,)

gif = viz.save_gif(update, "forest_fire.gif", n_frames=120, fps=8, fig=fig)
print("saved:", gif.name)""",
            ),
            (
                "md",
                """## 3 · Percolation: criticality you must tune

Every lattice site is open with probability p. Below p_c ≈ 0.5927 only droplets; above, a spanning cluster crosses the box. Unlike in the sandpile, *you* set the dial, which is why percolation is called an ordinary (non-self-organised) critical phenomenon.""",
            ),
            (
                "code",
                """fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
for ax, p in zip(axes, (0.4, 0.5927, 0.8)):
    pc = SitePercolation(70, p, seed=10)
    ax.imshow(pc.open, cmap="Greys", interpolation="nearest")
    ax.set_title(f"p = {p}  —  {'PERCOLATES' if pc.percolates() else 'no spanning cluster'}"
                 f"\\nspanning fraction {pc.spanning_cluster_fraction():.2f}")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
fig.tight_layout();""",
            ),
            (
                "md",
                """### The percolation dial

Sweep p across the threshold and watch the spanning fraction switch on. The transition is sharp only for large L; finite systems blur it.""",
            ),
            (
                "code",
                """from ipywidgets import interact
import ipywidgets as widgets

def perc_demo(p=0.59, L=60):
    pc = SitePercolation(int(L), float(p), seed=10)
    fig, ax = plt.subplots(figsize=(5.8, 5.8))
    labelled = pc.label_image().astype(float)
    labelled[labelled < 0] = -1
    ax.imshow(labelled != -1, cmap="Greys", interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    status = "PERCOLATES ✓" if pc.percolates() else "does not percolate ✗"
    ax.set_title(f"p = {p:.3f} — {status}, largest cluster {pc.largest_cluster_fraction():.0%} of open")
    plt.show()

interact(perc_demo, p=widgets.FloatSlider(value=0.59, min=0.3, max=0.9, step=0.005),
         L=widgets.SelectionSlider(options=[30, 60, 100, 150], value=60));""",
            ),
            (
                "code",
                """ps = np.linspace(0.45, 0.75, 13)
curve = percolation_sweep(50, ps, trials=10, seed=20)

fig, ax = plt.subplots(figsize=(7.5, 4))
ax.plot(ps, curve, "o-", color="C0")
ax.axvline(0.5927, color="crimson", ls="--", label="p_c ≈ 0.5927 (infinite lattice)")
ax.set_xlabel("open probability p")
ax.set_ylabel("mean spanning-cluster fraction")
ax.legend()
ax.set_title("The order parameter turns on near the threshold (50 × 50 lattice)");""",
            ),
            (
                "md",
                """## Takeaways

- **SOC = self-tuning to the critical point.** The sandpile needs no knob: its own dynamics carry it to a state without a characteristic scale. The forest fire needs one setting, lightning far rarer than growth (f ≪ p; Drossel & Schwabl 1992), and organises itself only once that is set. Whether the distributions are exact power laws is a harder question than this notebook can answer.
- **No characteristic scale.** Once the pile is critical, you cannot predict whether the next grain triggers two topplings or a system-wide avalanche; only the *distribution* is stable.
- **Tuned vs self-organised.** Percolation gives the clean textbook transition (you turn the dial); in SOC the dynamics find the critical point themselves.

**Next:** `08_synchronization_games.ipynb`: coupled clocks, and cooperation on a lattice.""",
            ),
        ]
    )
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}})
    path = NOTEBOOKS_DIR / "07_criticality_percolation.ipynb"
    nbf.write(nb, path)
    print("wrote", path)


def build_08() -> None:
    cells = _cells(
        [
            (
                "md",
                """# 08 · Synchronization & Games: Rhythm and Strategy Emerge

Two more collective phenomena that exist only in the interaction:

1. **Kuramoto synchronization**: give every oscillator its own clock and only weak coupling to neighbours; past a critical coupling, out-of-step clocks begin to fall into one rhythm (Kuramoto 1975). Fireflies, crickets, cardiac pacemaker cells, power grids.
2. **Spatial Prisoner's Dilemma**: pure selfishness (defect) dominates well-mixed populations. On a *lattice*, cooperation can survive in spatial patterns.""",
            ),
            (
                "code",
                """%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt

from complexity_lab import viz
from complexity_lab.synchronization import Kuramoto
from complexity_lab.games import SpatialPrisonersDilemma, DEFECT
from complexity_lab.networks import erdos_renyi, watts_strogatz""",
            ),
            (
                "md",
                """## 1 · Kuramoto: oscillators falling into step

Oscillator *i* ticks at its own frequency ωᵢ and nudges its neighbours: $\\dot{\\theta}_i = \\omega_i + K\\sum_j \\sin(\\theta_j - \\theta_i)/k_i$. The order parameter r = |⟨e^{iθ}⟩| is 0 for noise and 1 for unison.""",
            ),
            (
                "code",
                """net = watts_strogatz(150, k=6, p=0.1, seed=1)
low = Kuramoto(net, K=0.5, seed=1)
high = Kuramoto(net, K=5.0, seed=1)

fig, ax = plt.subplots(figsize=(8.5, 4))
ax.plot(np.arange(61) * 0.1, low.run(6.0), label="K = 0.5 (weak coupling)", color="C0")
ax.plot(np.arange(61) * 0.1, high.run(6.0), label="K = 5.0 (strong coupling)", color="C3")
ax.set_xlabel("time"); ax.set_ylabel("coherence r")
ax.legend(); ax.set_title("Same network, same natural frequencies: coupling decides");""",
            ),
            (
                "code",
                """synced = Kuramoto(net, K=4.0, seed=2)
synced.run(8.0)

import networkx as nx
pos = nx.spring_layout(net, seed=3)

fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
for ax, model, label in zip(axes, (low, synced), ("K = 0.5 — incoherent", "K = 4.0 — synchronized")):
    colors = plt.cm.hsv(model.theta / (2 * np.pi))
    nx.draw_networkx(net, pos, ax=ax, node_size=42, node_color=colors,
                     with_labels=False, edge_color="grey", width=0.5)
    ax.set_title(f"{label}  (r = {model.coherence():.2f})")
    ax.axis("off")
fig.suptitle("Node colour = phase", y=1.02);""",
            ),
            (
                "md",
                """### The coupling dial

Drag K and watch the coherence of the network change. On 120 oscillators there is no sharp jump: averaged over ten runs (the table below), r climbs steadily from K ≈ 1 to 4 and more slowly after that. The dial shows a single run, which can sit well above or below the average.""",
            ),
            (
                "code",
                """from ipywidgets import interact
import ipywidgets as widgets

sync_net = watts_strogatz(120, k=6, p=0.1, seed=5)

def kuramoto_demo(K=1.5):
    model = Kuramoto(sync_net, K=K, seed=7)
    r_hist = model.run(10.0)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(np.arange(len(r_hist)) * 0.1, r_hist, color="C0")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("time"); ax.set_ylabel("r")
    state = "LOCKED" if r_hist[-1] > 0.7 else ("struggling" if r_hist[-1] > 0.35 else "incoherent")
    ax.set_title(f"K = {K:.2f} → r = {r_hist[-1]:.2f} ({state})")
    plt.show()

interact(kuramoto_demo, K=widgets.FloatSlider(value=1.5, min=0.0, max=8.0, step=0.1));""",
            ),
            (
                "code",
                """Ks = np.linspace(0.5, 8.0, 12)
# Ten runs for each K, each with its own frequencies and starting phases; r averaged over t = 20 to 40.
late = np.array([[np.mean(Kuramoto(sync_net, K=K, seed=seed).run(40.0)[200:]) for seed in range(10)] for K in Ks])

print("late-time coherence r on the 120-oscillator small-world network, ten runs")
for K, r in zip(Ks, late):
    print(f"  K = {K:4.2f}:  mean r = {r.mean():.2f}   (lowest to highest run: {r.min():.2f} to {r.max():.2f})")

fig, ax = plt.subplots(figsize=(7.5, 4))
ax.fill_between(Ks, late.min(axis=1), late.max(axis=1), color="C0", alpha=0.15, label="lowest to highest run")
ax.plot(Ks, late.mean(axis=1), "o-", color="C0", label="mean of ten runs")
ax.legend(loc="lower right")
ax.set_xlabel("coupling K"); ax.set_ylabel("r, averaged over t = 20 to 40")
ax.set_ylim(0, 1.02)
ax.set_title("Coherence against coupling, 120 oscillators on a small-world network");""",
            ),
            (
                "md",
                """The mean r is 0.10 at K = 0.5, about what 120 unrelated phases give by chance. It has reached 0.26 at K = 1.86 and 0.60 at K = 3.91, and then rises more slowly, to 0.86 at K = 8. Single runs scatter widely around it: at K = 4.59 the ten end between 0.30 and 0.90, so one run says little about K.

So coupling buys partial synchrony on this network, and it buys it by a ramp, not a jump. The theory for infinitely many oscillators, each coupled to all the others, says the same: with a single-peaked spread of natural frequencies the transition is continuous, and r grows from zero instead of snapping to one (Kuramoto 1975; Strogatz 2000)."""
            ),
            (
                "md",
                """## 2 · The spatial Prisoner's Dilemma

Payoffs against each neighbour: mutual cooperation = 1; defecting on a cooperator = temptation **b**; the sucker's payoff = 0; mutual defection = 0. Update: adopt the best strategy in your 3×3 neighbourhood. In a well-mixed population defection wins for any b > 1. On a lattice cooperators form clusters that shield each other. What happens then depends on b and on how the fight starts. The game is Nowak and May's (1992), with one difference: their cells also played against themselves, and these do not, so the values of b at which the picture changes are not theirs.""",
            ),
            (
                "code",
                """game = SpatialPrisonersDilemma(64, b=1.85, seed=3)
game.seed_single_defector()
snapshots = {0: game.strategy.copy()}
for t in range(1, 41):
    game.step()
    if t in (5, 40):
        snapshots[t] = game.strategy.copy()

fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
pd_cmap = plt.matplotlib.colors.ListedColormap(["#c1121f", "#2a9d8f"])
for ax, t in zip(axes, (0, 5, 40)):
    ax.imshow(snapshots[t], cmap=pd_cmap, vmin=0, vmax=1, interpolation="nearest")
    ax.set_title(f"t = {t}")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
fig.suptitle("One defector in a world of cooperators (b = 1.85): fractal invasion stalls", y=1.03)
fig.tight_layout();""",
            ),
            (
                "md",
                """### The temptation dial

Every run starts from a single defector, so there is no randomness. At b = 1.0 the cooperators wipe the defector out. Above it the defector is never removed: from 1.05 to 1.35 a little knot pulses between one and nine defectors, and from 1.4 to 1.55 it settles as a still 3 × 3 block. From 1.8 to 1.95 the defector's descendants grow into a four-armed cross and stop, and the cooperators keep 87 % of the lattice for as long as the run lasts. At b = 2.0 the defectors take almost everything. In between, from 1.6 to 1.75, the outcome swings hard with b and is still changing at t = 40: cooperators hold 82 %, 25 %, 0 % and 39 % at t = 40, and 49 %, 11 %, 0 % and 7 % at t = 100. Two of these values are knife-edges: at b = 1.6 a defector with five cooperating neighbours earns exactly what a cooperator with eight does (5 × 1.6 = 8), and at b = 2.0 four cooperating neighbours do (4 × 2 = 8).""",
            ),
            (
                "code",
                """def pd_demo(b=1.8, generations=40):
    demo = SpatialPrisonersDilemma(64, b=b, seed=4)
    demo.seed_single_defector()
    demo.run(generations)
    fig, ax = plt.subplots(figsize=(5.8, 5.8))
    ax.imshow(demo.strategy, cmap=pd_cmap, vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_title(f"b = {b:.2f}, t = {generations} — cooperation {demo.cooperation_fraction:.0%}")
    plt.show()

from ipywidgets import interact
import ipywidgets as widgets
interact(pd_demo, b=widgets.FloatSlider(value=1.8, min=1.0, max=2.0, step=0.05),
         generations=widgets.IntSlider(value=40, min=5, max=100));""",
            ),
            (
                "code",
                """# Two starting states: an even mix of cooperators and defectors, and one defector in a world of cooperators.
# Six runs of each, 60 rounds on a 50 x 50 lattice.
bs = np.round(np.linspace(1.0, 2.0, 11), 2)
mixed, single = [], []
for b in bs:
    vals = []
    for seed in range(6):
        g = SpatialPrisonersDilemma(50, b=float(b), seed=seed)
        g.randomize(0.5)
        g.run(60)
        vals.append(g.cooperation_fraction)
    mixed.append(vals)
    vals = []
    for seed in range(6):
        g = SpatialPrisonersDilemma(50, b=float(b), seed=seed)
        g.seed_single_defector()
        g.run(60)
        vals.append(g.cooperation_fraction)
    single.append(vals)
mixed, single = np.array(mixed), np.array(single)

print("   b | even mix: mean (lowest to highest) | one defector: mean (lowest to highest)")
for b, m, s in zip(bs, mixed, single):
    print(f"  {b:.1f} |      {m.mean():4.2f}  ({m.min():.2f} to {m.max():.2f})        |       {s.mean():4.2f}  ({s.min():.2f} to {s.max():.2f})")

fig, ax = plt.subplots(figsize=(7.5, 4))
ax.plot(bs, mixed.mean(axis=1), "o-", color="C3", label="even mix of cooperators and defectors")
ax.plot(bs, single.mean(axis=1), "s-", color="C2", label="one defector in a world of cooperators")
ax.set_xlabel("temptation b"); ax.set_ylabel("cooperation after 60 rounds (mean of 6 runs)")
ax.set_ylim(-0.03, 1.03)
ax.legend(fontsize=9); ax.set_title("Where cooperation survives depends on how the fight starts");""",
            ),
            (
                "md",
                """From an even mix, cooperation holds 86 % to 94 % of the lattice up to b = 1.4, is lost in one run in six at 1.5, survives in three runs in six at 1.6, and is extinct at 1.7 and above.

From a single defector the picture is different, and it does not move in one direction. At b = 1.0 the cooperators eliminate the intruder. From 1.1 to 1.5 they contain it: it never spreads past nine cells, which the table rounds to 1.00. At 1.7 the intruder wins. From 1.8 to 1.9 its descendants freeze into a four-armed cross and the cooperators keep 83 % of the lattice. At 2.0 the defectors win again. (1.6 and 2.0 are the two knife-edge ties of the dial above, so read those rows as showing how the code breaks a tie.) This start is deterministic, so all six runs give the same answer; only a different lattice size would change it."""
            ),
            (
                "md",
                """## Takeaways

- **Rhythm builds with coupling.** The mean coherence of the small-world network climbs from K ≈ 1 to 4 and more slowly after. On 120 oscillators the transition is a ramp, not a snap.
- **Space can protect cooperation, within limits.** A world of cooperators keeps most of the lattice against one defector's descendants at values of b where a well-mixed population would have defected. But an even mix of the two strategies collapses above b ≈ 1.6. And the protection does not hold at every b: at 1.7 and 2.0 a single defector still takes the lattice.

**Next:** `09_natural_patterns.ipynb`: a slime mould that links its food sources with trails that stay put, ants holding a steady trail, chemistry painting spots and worms, and frost growing fractals.""",
            ),
        ]
    )
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}})
    path = NOTEBOOKS_DIR / "08_synchronization_games.ipynb"
    nbf.write(nb, path)
    print("wrote", path)


def build_09() -> None:
    cells = _cells(
        [
            (
                "md",
                """# 09 · Natural Patterns: Four Ways They Form

Four mechanisms:

1. **Physarum**: two models of a slime mould. Jones's (2010) agents weave a mesh of trails whether there is food or not; Tero, Kobayashi and Nakagaki's (2007) tubes carry flux and close unless they are used, and that finds the short routes between the food.
2. **Ant trails**: stigmergy (Grassé 1959): a colony lays a path to its food without any ant knowing the map.
3. **Gray-Scott reaction-diffusion**: two chemicals, two rates (Gray & Scott 1983), and spots and stripes grow out of a few drops (Pearson 1993), in the spirit of Turing's 1952 idea of how a uniform embryo gets its pattern.
4. **DLA**: diffusion-limited aggregation (Witten & Sander 1981): branches like frost on a window, grown by random walkers that stick where they touch.""",
            ),
            (
                "code",
                """%matplotlib inline
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import matplotlib.pyplot as plt

from complexity_lab import viz
from complexity_lab.patterns import Physarum, trail_history, GrayScott, AntTrails, DLA
from matplotlib.collections import LineCollection

from complexity_lab.patterns.physarum import (
    OLD_RULES, food_control, food_layout, jones_tightening, minimum_spanning_tree, old_food_sites,
)
from complexity_lab.patterns.physarum_flow import physarum_flow
from complexity_lab.patterns import physarum_sweep""",
            ),
            (
                "md",
                r"""## 1 · Physarum: two models of a slime mould

The real slime mould *Physarum polycephalum* finds food sources and links them with a network of tubes that settles on short, efficient routes: it solved a maze (Nakagaki, Yamada and Tóth 2000) and, with oats standing for cities, it redrew something close to Tokyo's rail network (Tero et al. 2010). Two models of it are grown here. Jones's (2010) agents draw a mesh, whether there is food or not. Tero, Kobayashi and Nakagaki's (2007) tubes carry flux and close unless they are used, and that is what finds the short routes.

### 1.1 Jones's agents: how a swarm draws a mesh

Jones (2010, *Artificial Life* 16, 127–153) approximated the mould with point agents on a trail of chemoattractant. His rules, as the web app runs them:

- **One agent per cell.** An agent that finds the cell ahead taken stays put, lays no trail and picks a direction at random.
- **Move first, then smell.** Each step the agents try to step forward in a fresh random order; then every agent smells the trail ahead-left, ahead and ahead-right (nine cells away, 45° apart) and turns 45° toward the strongest. Facing the weakest of the three, it turns left or right at random. (Jones's 2011 paper on the same model, *Natural Computing* 10, 1345–1369, puts smelling first. Over twenty seeds at the app's settings the order made no measurable difference to the mesh.)
- **The trail fades.** Each step it moves 45% toward its 3 × 3 mean and loses 5% of what is left.
- **Food never fades.** Each food site is a disc of five cells that releases ten units of trail a step for good, so it stays strong while the trail round it fades.

The lab's first rules were different (several agents could share a cell, each smelled before it moved, with a random wobble on every turn, and a food site fed a single cell), and that colony never linked its food. Both are kept, so the old result can be repeated next to the new one.

The ruler. A cell counts as *trail* when it holds at least one deposit's worth; a single pass leaves less than that behind, so only cells with traffic count (and the small pool each food site keeps around itself). Two food sites are *joined* when one connected trail touches both. The trail's *length* is the length of its skeleton, so a wide trail counts once, and it is compared with the length of the minimum spanning tree of the sites, the shortest tree whose links run straight from site to site. (A network allowed extra junctions between the sites, a Steiner tree, can be shorter still.)""",
            ),
            (
                "code",
                r"""BOOK = (200, 200)                                   # a smaller box than the web app's, so 6,000 steps take seconds
slime = Physarum(2000, BOOK, seed=4)                # one agent in twenty cells, the defaults otherwise
SNAPSHOTS = (250, 1000, 3000, 6000)

print(f"{'t':>5}  {'joined':>7}  {'trail / MST':>11}  {'trail cells':>11}  {'trails':>6}")
rows, images = {}, {}
for t in SNAPSHOTS:
    slime.run(t - slime.time)
    rows[t], images[t] = slime.network(), slime.image()
    print(f"{t:5d}  {rows[t]['joined']} of {rows[t]['pairs']}  {rows[t]['ratio']:11.2f}  {rows[t]['cells']:11d}  {rows[t]['segments']:6d}")

def mark_sites(ax, net):                            # food sites, and the shortest tree that could join them, for the eye
    ax.plot(slime.food_sites[:, 1], slime.food_sites[:, 0], "o", mfc="none", mec="cyan", ms=10)
    for a, b in minimum_spanning_tree(slime.food_sites):   # the shortest site-to-site tree
        ax.plot(slime.food_sites[[a, b], 1], slime.food_sites[[a, b], 0], "--", color="cyan", lw=1)

fig, axes = plt.subplots(1, 4, figsize=(17, 4.5))
for ax, t in zip(axes, SNAPSHOTS):
    ax.imshow(images[t], cmap="magma", vmin=0, vmax=12, interpolation="nearest")   # a fixed scale: the food discs are brighter than any trail
    mark_sites(ax, rows[t])
    ax.set_title(f"t = {t}: {rows[t]['joined']} of {rows[t]['pairs']} pairs joined, "
                 f"trail {rows[t]['ratio']:.1f} x the minimum tree", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
fig.suptitle("Jones's rules, seed 4: five food sites (rings), the minimum spanning tree (dashed)", y=1.01)
fig.tight_layout();""",
            ),
            (
                "md",
                r"""At t = 250 the two thousand agents have laid a mesh over the whole box, and some path of it already runs between every pair of food sites. That part is cheap: a mesh joins everything. The question is what happens when the mesh thins. By t = 6,000 the trail has lost more than half its cells (4,941, from 11,052), all ten pairs are still joined, and the trail that joins them is 2.4 times as long as the shortest tree that could (dashed), down from 7.7. So a network forms and the food is on it. Whether the food had anything to do with the network is the next question.""",
            ),
            (
                "code",
                r"""SURVEYS = {                                        # 20 seeds each (ten for the removal run), 6,000 steps, all in the 200 x 200 box
    "Jones's rules (the defaults)": dict(n_agents=2000),
    "the lab's first rules": dict(n_agents=6000, food_sites=old_food_sites(BOOK), **OLD_RULES),
    "divide on rich trail, die on sparse trail": dict(n_agents=2000, population="adapt", max_agents=8000),
    "Jones's random removal from a half-full box, on a torus": dict(n_agents=20000, population="apoptosis", boundary="torus"),
}
TIMES = (1000, 3000, 6000)

survey = {}
with ProcessPoolExecutor(max_workers=10) as pool:           # one colony per process
    for name, settings in SURVEYS.items():
        count = 10 if "removal" in name else 20
        survey[name] = list(pool.map(partial(trail_history, steps=6000, every=1000, shape=BOOK, **settings), range(count)))

def at(runs, t, key):
    return np.array([next(row for row in run[0] if row["t"] == t)[key] for run in runs])

for name, runs in survey.items():
    print(f"\n{name}")
    print(f"  {'t':>5}  {'pairs joined':>12}  {'all pairs joined':>16}  {'trail / MST':>11}  {'trail cells':>11}  {'trails':>6}  {'agents':>6}")
    for t in TIMES:
        print(f"  {t:5d}  {at(runs, t, 'linked').mean():12.2f}  {int((at(runs, t, 'joined') == at(runs, t, 'pairs')).sum()):10d} of {len(runs)}"
              f"  {np.median(at(runs, t, 'ratio')):11.2f}  {int(np.median(at(runs, t, 'trail_cells'))):11d}  {np.median(at(runs, t, 'trails')):6.0f}"
              f"  {int(np.median(at(runs, t, 'agents'))):6d}")

with ProcessPoolExecutor(max_workers=10) as pool:           # the defaults again, twice as long
    longer = list(pool.map(partial(trail_history, steps=12000, every=6000, shape=BOOK, n_agents=2000), range(20)))
print("\nJones's rules (the defaults), 20 seeds, twice as long")
print(f"  {'t':>5}  {'pairs joined':>12}  {'all pairs joined':>16}  {'trail / MST':>11}  {'trail cells':>11}  {'trails':>6}")
for t in (6000, 12000):
    print(f"  {t:5d}  {at(longer, t, 'linked').mean():12.2f}  {int((at(longer, t, 'joined') == at(longer, t, 'pairs')).sum()):10d} of {len(longer)}"
          f"  {np.median(at(longer, t, 'ratio')):11.2f}  {int(np.median(at(longer, t, 'trail_cells'))):11d}  {np.median(at(longer, t, 'trails')):6.0f}")""",
            ),
            (
                "md",
                r"""**Twenty seeds.** In all twenty, every pair of food sites is joined at t = 1,000, and still at 3,000 and 6,000, while the network shrinks the same way each time: the median trail falls from 5.3 times the minimum tree to 3.5 and then 2.8, and from 8,562 trail cells to 6,272 and then 5,290. Grown for 12,000 steps, all twenty still have every pair joined, with the trail at 2.4 times the tree and 4,662 cells: it settles, shortening more and more slowly, and does not fade away. So the agents keep a network that runs through the food for as long as anyone has watched. What kind of network that is, and how much of it the food is responsible for, the control below says.

**The lab's first rules** join nothing: none of the three pairs, in none of twenty seeds, at any of the three times. Their trail cells fall too (3,328 to 2,719, in two or three straight pieces), but no piece runs from one food site to another. The two sets of rules differ in almost every particular (three food sites instead of five, 6,000 agents instead of 2,000, several agents to a cell, smell then move, a wobble on every turn, food fed into one cell, open edges), so this says that the new rules work and the old ones do not, not which change made the difference.

**Dividing on rich trail and dying on sparse** is not in Jones (2010): his population is fixed, except where he removes agents at random. The rule was tried here as `population="adapt"`. It does join every pair in every seed, but not by building a network. The population climbs to its cap of 8,000 in every seed (one agent in five cells), and more than a quarter of the box is trail at t = 6,000 (11,050 cells, against 5,290): the sites are joined through a carpet, one connected sheet whose trail is 5.6 times the minimum tree. The real mould thins; this thickens.

**Jones's own way of changing a population** is to remove agents at random, which he likens to apoptosis. Started with 20,000 agents (one in every two cells) and losing one agent in 4,000 per step, the colony keeps every pair joined in all ten seeds from t = 1,000 to 6,000 while it shrinks to 4,468 agents, and its trail shortens from 7.2 to 4.1 times the tree. This run is on a torus, the boundary Jones lists as typical.""",
            ),
            (
                "code",
                r"""with ProcessPoolExecutor(max_workers=10) as pool:           # every seed grown twice from the same start: with its food, and with none
    control = list(pool.map(partial(food_control, steps=6000, every=1000, shape=BOOK, n_agents=2000), range(20)))

COLUMNS = (("linked", "five food places joined", "mean", "{:.3f}"),          # the web app's five places, whether or not they hold food
           ("linked_x4", "joined by a busy trail", "mean", "{:.3f}"),        # counting only cells with four deposits' worth of trail
           ("points_linked", "five random trail cells joined", "mean", "{:.3f}"),
           ("coverage", "of the box is trail", "median", "{:.0%}"),
           ("largest", "in one connected piece", "median", "{:.0%}"),
           ("ratio", "trail / minimum tree", "median", "{:.2f}"))

for name in ("with food", "without food"):
    print(f"\n{name}")
    print(f"  {'t':>5}" + "".join(f"  {label:>27}" for _, label, _, _ in COLUMNS))
    for t in TIMES:
        cells = []
        for key, _, middle, form in COLUMNS:
            values = np.array([next(row for row in run if row["t"] == t)[name][key] for run in control])
            cells.append(form.format(getattr(np, middle)(values)))
        print(f"  {t:5d}" + "".join(f"  {cell:>27}" for cell in cells))""",
            ),
            (
                "md",
                r"""**The control: the same colony with no food.** Each seed was grown twice from the same start, once with its five food sources and once with none, and both were measured at the same five places. Without food the agents weave the same mesh. A fifth of the box is trail, in one connected piece, and five trail cells picked at random are joined 96 to 100% of the time, with food or without. So "joined" is what a mesh does for any points it covers; on its own it is no evidence that the food organised anything.

The food does one thing: it pulls the mesh through five fixed places. With food, every pair of those places is joined in every seed. Without it, a tenth of the pairs are joined at t = 1,000 and one in twenty-five at t = 6,000, because the food-free mesh does not pass that way. What the food does not do is make the network smaller or shorter. The trail covers 21% of the box at t = 1,000 either way, 13% against 12% at t = 6,000, and at t = 6,000 it is 2.8 times the minimum tree with food and 2.6 times without. Nor has it become a route: counting only cells that hold four deposits' worth of trail, what a busy trail leaves, no food pair is joined in any seed, with food or without.

Jones's rules weave a connected mesh across the whole box with or without food; the food sources pull the mesh through them, so they end up joined, but the network is not shaped by the food the way the real mould's is.""",
            ),
            (
                "code",
                r"""sweep = physarum_sweep.load()                      # tools/physarum_sweep.py: 243 settings x five seeds, about 25 minutes
results = sweep["results"]

def good(setting):                                   # a setting "links the food" when 80% or more of the pairs are joined at all three times
    return min(results[setting]["linked"]) >= 0.8

print(f"{len(results)} settings, {sweep['seeds']} seeds each; {sum(good(s) for s in results)} of them have at least 80% of the pairs joined at all three times")
print(f"\n{'level':24s}  {'links the food':>14}  {'pairs joined at t = 1000 / 3000 / 6000':>36}  {'trail / MST at 6000':>18}")
for factor in physarum_sweep.FACTORS:
    for level in sweep["levels"][factor]:
        names = [s for s in results if results[s]["levels"][factor] == level]
        share = np.mean([good(s) for s in names])
        joined = [np.mean([results[s]["linked"][i] for s in names]) for i in range(3)]
        ratio = np.median([results[s]["ratio"][2] for s in names])
        print(f"{factor + ' = ' + level:24s}  {share:14.0%}  {joined[0]:11.2f} / {joined[1]:.2f} / {joined[2]:.2f}{'':6s}  {ratio:18.2f}")

best = sorted((s for s in results if min(results[s]["linked"]) == 1.0), key=lambda s: results[s]["ratio"][2])[:5]
print("\nsettings with every pair joined in every seed at all three times, shortest trail first:")
for s in best:
    r = results[s]
    print(f"  {s:75s}  trail / MST {r['ratio'][2]:.2f}")
typical = physarum_sweep.name(physarum_sweep.TYPICAL)
r = results[typical]
print(f"\nJones's typical values {typical}: pairs joined {' / '.join(f'{v:.2f}' for v in r['linked'])}, trail / MST {r['ratio'][2]:.2f}")""",
            ),
            (
                "md",
                r"""**The sweep.** Jones gives ranges for most of his parameters and says which values he usually used. Crossing three values of each of the five that shape the trail, with everything else at the defaults, gives 243 settings, five seeds each. After the control, "the food is joined" has to be read for what it is: the mesh lasted to that time and was pulled through the five places. A setting counts when at least 80% of the pairs are joined at all three times; 82 of the 243 do.

One of the five parameters decides almost alone: the decay. At 0.05, 83% of the settings keep a mesh over the food; at Jones's usual 0.1, 19%; at 0.2, none, and the share of pairs joined rounds to zero at all three times. A trail that fades that fast breaks faster than the agents can repair it. The other four move the share only between 19% and 43%: a sensor angle of 45° or 22.5° beats 67.5° (40% and 43% against 19%), and feelers 9 or 15 cells out beat 5.

Jones's own typical values (45°, 45°, 9 cells, a deposit of 5, decay 0.1) keep every pair joined in all five seeds at all three times, with a trail 2.8 times the tree. The defaults keep his angles, his feeler length and his deposit and take the slower decay, because with it four settings in five last the course wherever the other four parameters stand, and with his one in five does. The five settings at the top of the list, every pair joined in every seed and the shortest trail, have longer feelers (15 cells in four of them, 9 in the other): their trail is 1.8 to 2.3 times the tree at t = 6,000, against 2.8 for the defaults. **Try it:** grow one of them with and without food, as above, and see how much of it the food is responsible for.""",
            ),
            (
                "code",
                r"""slime_gif = Physarum(2000, (200, 200), seed=4)
fig, ax = plt.subplots(figsize=(5.5, 5.5))
img = ax.imshow(slime_gif.image(), cmap="magma", vmin=0, vmax=12, interpolation="nearest")   # fixed scale, as above
ax.plot(slime_gif.food_sites[:, 1], slime_gif.food_sites[:, 0], "o", mfc="none", mec="cyan", ms=10)
ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)

def update(i):
    for _ in range(60):
        slime_gif.step()
    img.set_data(slime_gif.image())
    ax.set_title(f"Jones's slime mould — t={slime_gif.time}")
    return (img,)

gif = viz.save_gif(update, "physarum.gif", n_frames=90, fps=10, fig=fig)
print("saved:", gif.name, "— the last frame is t =", slime_gif.time)""",
            ),
            (
                "code",
                r"""def table(rows, title):                            # Jones's last step: agents removed at random to about 600, then the food made ten times stronger
    print(f"\n{title}")
    print(f"  {'agents':>6}  {'pairs joined':>12}  {'trail / MST':>11}  {'trail cells':>11}")
    for agents, net in rows:
        print(f"  {agents:6d}  {net['joined']:12d}  {net['ratio']:11.2f}  {net['cells']:11d}")

with ProcessPoolExecutor(max_workers=5) as pool:
    tightened = list(pool.map(partial(jones_tightening, shape=BOOK, n_agents=2000), range(5)))
table([(r["agents"], r["before"]) for r in tightened], "before, with about 600 agents left:")
table([(r["agents"], r["after"]) for r in tightened], "3,000 steps after the food was made ten times stronger:")
print(f"\nmedian trail / MST: {np.median([r['before']['ratio'] for r in tightened]):.2f} before, {np.median([r['after']['ratio'] for r in tightened]):.2f} after;"
      f" every pair still joined in {sum(r['after']['joined'] == r['after']['pairs'] for r in tightened)} of {len(tightened)} seeds")""",
            ),
            (
                "md",
                r"""### 1.2 Tubes that carry flux: how the mould finds efficient networks

The efficient network is the work of the tubes, and Tero, Kobayashi and Nakagaki (2007, *Journal of Theoretical Biology* 244, 553–564) put the tubes on a graph. Every edge is a tube with a conductivity $D$ and a length $L$. The pressures $p$ at the nodes obey Kirchhoff's law, with one food site a source and one a sink. The flux through a tube is $Q = (D/L)(p_u - p_v)$, and a tube thickens with the flux it carries and closes when it is idle:

$$\frac{dD}{dt} = |Q|^{\mu} - D$$

(their equation 5, in its dimensionless form). Here the graph is a lattice, 100 × 100, every cell joined to its eight neighbours, with the five food sites in the same places as above. The paper has one source and one sink; with five sites this notebook makes the first the drain and pours one unit of flux into it from each of the others. The exponent is μ = 1.2, one of the values the paper simulates (its Figure 5; it also runs 2.0, 1.0, 0.9 and 0.5). Above μ = 1, the paper finds, a longer path can win if it starts with enough of a lead, so the network that survives depends partly on where the tubes start. Every tube starts open, with a conductivity between 0.5 and 1 as in the paper.

The ruler here is the same one: the length of the tubes left against the minimum spanning tree of the food. A lattice can only run straight or at 45 degrees, so the shortest tree it allows is also shown. The lattice is half the agent box's resolution, so that a run takes seconds.""",
            ),
            (
                "code",
                r"""FLOW = (100, 100)                                      # half the agent box's resolution, so a run takes seconds
flow_sites = food_layout(FLOW)                         # the same five places

stages = [(steps, physarum_flow(FLOW, flow_sites, steps=steps)) for steps in (5, 25, 60, 100)]   # mu = 1.2, seed 0
print(f"{'t':>5}  {'tubes left':>10}  {'of':>6}  {'length':>8}  {'/ minimum tree':>14}  {'/ lattice tree':>14}")
for steps, stage in stages:
    m = stage.measure()
    print(f"{steps:5d}  {m['edges_kept']:10d}  {m['edges']:6d}  {m['length']:8.1f}  {m['ratio']:14.2f}  {m['lattice_ratio']:14.2f}")

def draw_tubes(ax, flow, title):                       # the tubes left (yellow), the food sites (rings), the shortest tree (dashed)
    ax.add_collection(LineCollection(flow.segments(), colors="#f0e442", linewidths=1.6))
    for a, b in minimum_spanning_tree(flow_sites):
        ax.plot(flow_sites[[a, b], 1], flow_sites[[a, b], 0], "--", color="cyan", lw=1)
    ax.plot(flow_sites[:, 1], flow_sites[:, 0], "o", mfc="none", mec="cyan", ms=9)
    ax.set_xlim(-1, FLOW[1]); ax.set_ylim(FLOW[0], -1); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=9)

fig, axes = plt.subplots(1, 4, figsize=(17, 4.8))
for ax, (steps, stage) in zip(axes, stages):
    m = stage.measure()
    draw_tubes(ax, stage, f"t = {steps}: {m['length']:.0f} long, {m['ratio']:.2f} x the minimum tree\n{m['edges_kept']} of {m['edges']} tubes left")
fig.suptitle("Tero, Kobayashi and Nakagaki's tubes on a 100 x 100 lattice (mu = 1.2, seed 0)", y=1.03)
fig.tight_layout();

with ProcessPoolExecutor(max_workers=5) as pool:                # five seeds: the seed only sets where the tubes start
    runs = list(pool.map(partial(physarum_flow, FLOW, flow_sites, 1.2, 100), range(5)))
print(f"{'seed':>4}  {'tubes left':>10}  {'of':>6}  {'kept':>6}  {'length':>7}  {'minimum tree':>12}  {'lattice tree':>13}  {'length / tree':>13}")
for seed, run in enumerate(runs):
    m = run.measure()
    print(f"{seed:4d}  {m['edges_kept']:10d}  {m['edges']:6d}  {m['kept_fraction']:6.2%}  {m['length']:7.1f}  {m['mst_length']:12.1f}  {m['lattice_tree']:13.1f}  {m['ratio']:13.2f}")
print(f"median: {np.median([r.measure()['length'] for r in runs]):.1f} long, {np.median([r.measure()['ratio'] for r in runs]):.2f} x the minimum tree, "
      f"{np.median([r.measure()['lattice_ratio'] for r in runs]):.2f} x the lattice's shortest tree")

starved = physarum_flow(FLOW, [], 1.2, 100).measure()
flat = physarum_flow(FLOW, flow_sites, 1.0, 100).measure()
print(f"\nno food: {starved['edges_kept']} of {starved['edges']} tubes kept, {starved['length']:.1f} long")
print(f"mu = 1: {flat['edges_kept']} of {flat['edges']} tubes kept, {flat['length']:.0f} long, {flat['ratio']:.1f} x the minimum tree")""",
            ),
            (
                "md",
                r"""**The tubes find the short routes.** Starting with every tube open, the network closes in on the food: by t = 25 only 8% of its length is left, by t = 60 it is two and a half times the minimum tree, and by t = 100 it has all but stopped changing. On five seeds it keeps 136 to 145 of the lattice's 39,402 tubes, 0.35 to 0.37% of them, and the tubes it keeps are 153.8 to 164.1 long: a median of 1.28 times the minimum spanning tree of the food (1.22 to 1.30), and 1.21 times the shortest tree the lattice itself allows. Jones's agents, given 6,000 steps and the same five places, were left with a trail 2.8 times the tree.

Two controls say where that comes from. **With no food**, nothing flows and every tube closes: none of the 39,402 is kept. The network exists only where flux goes, which is the opposite of the agents, whose mesh was the same size with or without food. **At μ = 1**, the paper's simplest exponent, the lattice thins but never comes near a tree: 3,054 tubes are left after 100 steps, 29 times the minimum tree, and the count is still falling slowly, to 2,045 (20 times the tree) after 1,000 steps.

What it has not reached is a Steiner tree. That would be shorter than the minimum spanning tree, and this network is 22 to 30% longer. Part of the cost is the lattice, which can only run straight or at 45 degrees (the lattice's own shortest tree is 5% longer than the Euclidean one), which leaves most of the gap; where the rest comes from was not measured. Tero et al. (2010) compared the networks of a later version of this model with Tokyo's rail network. That version sends flux between pairs of food sites drawn at random, and the comparison needed a real map for a graph; neither is done here.""",
            ),
            (
                "md",
                r"""**What the models do not do.**

- **The agents' network is not shaped by the food.** It is a mesh the agents weave anyway, which the food pulls through five places. It is not efficient either: at t = 6,000 the trail is still 2.8 times as long as the shortest tree that would join the sites, and at 12,000 2.4 times, shortening more and more slowly. Jones reports networks that tighten into Steiner trees and, with the food's weight raised, into a minimum spanning tree (his Figures 19 and 20). His last step was run here as he describes it, in his order: agents removed at random until about 600 are left, then the food made ten times stronger. It does not tighten. The trail is a little shorter (the median over five seeds falls from 2.4 to 2.2 times the tree, and in one of the five it grows instead), every pair stays joined, and the network is still 1.9 to 2.4 times the tree.
- **The tube model is not the mould.** It has tubes and flux and nothing else: no agents, no trail to smell. Its one food-driven act is to keep a tube open when flux goes through it, so with no food there is no network at all. On this lattice it settles 22 to 30% above the minimum spanning tree, not on a Steiner tree. It solved the paper's maze (a test in `tests/test_physarum.py` grows the maze and checks that only the short way is kept); there is no maze in this box.
- **Neither model eats.** Food is a place that never runs out. The agents are points with no size, and a trail is strong because many points pass along it, not because a tube carries protoplasm.
- **Neither model's population adapts to the trail.** Jones's does not. The one rule here that would make the agents do so carpets the box instead of pruning it.
- **Neither model solves a maze here.** The box holds nothing but five discs of food. Nakagaki et al. (2000) set their mould in a maze with two food sources and watched it give up the longer path; here there is no maze, and no second path to give up.

The lab's first rules are still here as `rules="trail"`, with `update="sequential"` or `"parallel"` and `boundary="wall"` or `"torus"`, so the earlier result, a network that thins to a few straight trails and never links its food, can be grown again next to this one.

**References.** Jones, J. (2010). Characteristics of pattern formation and evolution in approximations of Physarum transport networks. *Artificial Life* 16(2), 127–153. · Nakagaki, T., Yamada, H. and Tóth, Á. (2000). Maze-solving by an amoeboid organism. *Nature* 407, 470. · Tero, A., Kobayashi, R. and Nakagaki, T. (2007). A mathematical model for adaptive transport network in path finding by true slime mold. *Journal of Theoretical Biology* 244, 553–564. · Tero, A. et al. (2010). Rules for biologically inspired adaptive network design. *Science* 327, 439–442.""",
            ),
            (
                "md",
                """## 2 · Ant trails: stigmergy

Ants wander until they find food. Carriers head home and lay trail, other ants follow it, and evaporation removes the routes nobody uses:""",
            ),
            (
                "code",
                """colony = AntTrails(shape=(50, 50), n_ants=120, seed=8)
trail_cmap = plt.matplotlib.colors.ListedColormap(["#101418", "#f4a261", "#e76f51"])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5))
colony.run(1500)
im = ax1.imshow(colony.pheromone, cmap="hot")
fig.colorbar(im, ax=ax1, shrink=0.8)
for site, left in colony.food_remaining.items():
    ax1.plot(site[1], site[0], "s", ms=9, color="#2a9d8f" if left > 0 else "grey")
ax1.plot(colony.nest[1], colony.nest[0], "^", ms=11, color="#e9c46a")
ax1.set_title(f"Trail network — {colony.food_delivered} deliveries")
ax1.set_xticks([]); ax1.set_yticks([])

history = [colony.food_delivered]
for _ in range(1500):
    colony.step()
    history.append(colony.food_delivered)
im.set_data(colony.pheromone)
history = np.array(history)
ax2.plot(history, color="C1")
ax2.set_xlabel("tick"); ax2.set_ylabel("total food delivered")
ax2.set_title("Once the trail is laid, food arrives at a steady rate")

rates = [(history[b] - history[a]) / (b - a) for a, b in ((0, 500), (500, 1000), (1000, 1500))]
print("deliveries per tick in three 500-tick windows:", " ".join(f"{r:.2f}" for r in rates))
print("food left at the two piles (400 in each to start with):", list(colony.food_remaining.values()))""",
            ),
            (
                "md",
                """After 3,000 ticks a trail joins the nest to both piles of food. The colony brings in about 0.14 items a tick, and the rate neither grows nor fades: 0.13, 0.15 and 0.13 per tick over the three 500-tick windows. One pile is down to its last quarter. The other still holds 261 of its 400.""",
            ),
            (
                "md",
                """## 3 · Gray-Scott: two chemicals that form patterns

U is fed at rate f. V catalyses its own production from U and is removed at rate f + k. U diffuses twice as fast as V, so the activator spreads slowly on a fast substrate. Which pattern forms is set by the two rates. Each run below starts from 30 small discs of activator: with these diffusion constants a single cell would vanish before it could react.""",
            ),
            (
                "code",
                """# One protocol for all four: a uniform bath of U with 30 discs of V, then 8,000 steps.
# Colours are pinned (0 to 0.5) so that a dead pattern looks dead.
regimes = [
    (0.014, 0.051, "isolated spots"),
    (0.058, 0.065, "parallel stripes"),
    (0.037, 0.060, "labyrinth"),
    (0.062, 0.061, "holes"),
]
fig, axes = plt.subplots(1, 4, figsize=(15, 3.9))
for ax, (f, k, label) in zip(axes, regimes):
    gs = GrayScott((120, 120), f=f, k=k, seed=9)
    gs.seed_blobs(30)
    gs.run(8_000)
    ax.imshow(gs.V, cmap="magma", vmin=0, vmax=0.5)
    ax.set_title(f"f = {f}, k = {k}: {label}", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    print(f"f = {f:<6} k = {k:<6} {label:18s} brightest V {gs.V.max():.2f}, mean V {gs.V.mean():.3f}, "
          f"share of cells with V above 0.2: {(gs.V > 0.2).mean():.0%}")
fig.tight_layout();""",
            ),
            (
                "md",
                """Same equations, same start (30 discs of activator on a uniform bath of U), same 8,000 steps. Only f and k change, and the four outcomes share no geometry: round dots of different sizes scattered on black, short parallel stripes, a labyrinth, and holes in a bright sheet. The share of the canvas carrying more than a trace of V runs from 14 % to 71 %.

None of this is guaranteed. Most pairs of f and k end in a single uniform colour: the activator dies out, or it covers everything. In a sweep of 168 pairs spread over the range of the two sliders below, 46 produced a pattern. The four above are among them, chosen because they look nothing like each other.""",
            ),
            (
                "md",
                """### The Turing dial

Most pairs of f and k in this range give one of two things after 8,000 steps: a pattern, or a single uniform colour. The four in the figure above are among the pairs that do pattern. Nothing much happens before about two thousand steps.""",
            ),
            (
                "code",
                """from ipywidgets import interact
import ipywidgets as widgets

def turing_demo(f=0.037, k=0.060, steps=8000):
    gs = GrayScott((100, 100), f=f, k=k, seed=9)
    gs.seed_blobs(30)
    gs.run(int(steps))
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.imshow(gs.V, cmap="magma", vmin=0, vmax=0.5)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_title(f"Gray-Scott: f={f:.3f}, k={k:.3f}, {steps} steps; brightest V {gs.V.max():.2f}")
    plt.show()

interact(turing_demo,
         f=widgets.FloatSlider(value=0.037, min=0.010, max=0.062, step=0.002),
         k=widgets.FloatSlider(value=0.060, min=0.045, max=0.068, step=0.001),
         steps=widgets.IntSlider(value=8000, min=2000, max=20000, step=2000));""",
            ),
            (
                "md",
                """## 4 · DLA: fractals by random walkers

Witten and Sander's (1981) rule. A seed at the centre; walkers start on a circle just outside the cluster, random-walk in, and stick on contact. (Starting further out changes nothing but the wait: a walker from far away crosses that circle at a uniformly random point.) Tips catch more walkers than fjords (they stick out into the stream), so structure amplifies structure: dendrites.""",
            ),
            (
                "code",
                """dla = DLA(radius=110, seed=11)
dla.grow(6000)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.6))
ax1.imshow(dla.cluster, cmap="Greys", interpolation="nearest")
ax1.set_title(f"DLA cluster, {dla.n_stuck} particles")
ax1.set_xticks([]); ax1.set_yticks([])
coloured = np.zeros((*dla.cluster.shape, 3))
age = dla.birth_order[dla.birth_order > 0] / dla.birth_order.max()
cmap = plt.cm.viridis
for (r, c) in zip(*np.nonzero(dla.cluster)):
    coloured[r, c] = cmap(dla.birth_order[r, c] / dla.n_stuck)[:3]
ax2.imshow(coloured, interpolation="nearest")
ax2.set_title("Same cluster, coloured by birth order (dark = early)")
ax2.set_xticks([]); ax2.set_yticks([])
fig.tight_layout();""",
            ),
            (
                "md",
                """## Takeaways

- **Agents can coordinate through their surroundings.** Physarum meshes and ant trails come from agents that sense a trail and add to it.
- **Rates choose the pattern.** Two rate constants decide whether a few seeded drops grow into spots, stripes or mazes (Pearson 1993). It is Turing's idea in spirit, though not his mechanism: here the uniform soup is stable, and the patterns grow from the seeds.
- **Randomness builds structure.** DLA is random walks plus one sticking rule. Tips catch walkers before the gaps behind them do, so the cluster branches.

**Next:** `10_chaos_gallery.ipynb`: a double pendulum that never repeats, and Newton's method painting fractals.""",
            ),
        ]
    )
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}})
    path = NOTEBOOKS_DIR / "09_natural_patterns.ipynb"
    nbf.write(nb, path)
    print("wrote", path)


def build_10() -> None:
    cells = _cells(
        [
            (
                "md",
                """# 10 · Chaos Gallery: A Pendulum and a Root-Finder

Two more chaotic systems:

1. **The double pendulum**: energy is exactly conserved, yet prediction fails within seconds. We verify energy conservation numerically, then watch twin pendulums a millionth of a degree apart decouple.
2. **The Newton fractal**: Newton's root-finder applied across the complex plane. The basins of attraction have fractal boundaries.""",
            ),
            (
                "code",
                """%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt

from complexity_lab import viz
from complexity_lab.chaos.double_pendulum import energy, integrate, positions
from complexity_lab.chaos.newton_fractal import newton_fractal""",
            ),
            (
                "md",
                """## 1 · The double pendulum""",
            ),
            (
                "code",
                """t, traj = integrate((1.8, 0.0, -1.9, 0.5), t_max=30, dt=0.001)
p1, p2 = positions(traj)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2))
ax1.plot(p2[:, 0], p2[:, 1], lw=0.25, color="C0", alpha=0.8)
ax1.plot(p1[:, 0], p1[:, 1], lw=0.4, color="C1", alpha=0.6)
ax1.plot([0, p1[0, 0]], [0, p1[0, 1]], "o-", color="k", ms=5)
ax1.set_aspect("equal")
ax1.set_xlabel("x"); ax1.set_ylabel("y")
ax1.set_title("Tip trajectories over 30 s — the tangle never repeats")

ax2.plot(t, traj[:, 2], lw=0.6, color="C3")
ax2.set_xlabel("time"); ax2.set_ylabel("lower-arm angle θ₂")
ax2.set_title("θ₂(t): swings flip into spins without warning")
fig.tight_layout();""",
            ),
            (
                "md",
                """**The numerics check.** The equations conserve energy exactly; our RK4 should hold it nearly flat:""",
            ),
            (
                "code",
                """E = energy(traj)
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.plot(t, E, lw=1, color="C2")
ax.set_xlabel("time"); ax.set_ylabel("total energy")
ax.set_title(f"Energy drift over 30 s: {abs(E[-1] - E[0]):.2e} (initial E = {E[0]:.3f})");""",
            ),
            (
                "md",
                """**The butterfly check.** Two pendulums differing by 10⁻⁶ radians:""",
            ),
            (
                "code",
                """_, twin = integrate((1.8 + 1e-6, 0.0, -1.9, 0.5), t_max=30, dt=0.001)
gap = np.linalg.norm(traj - twin, axis=1)

fig, ax = plt.subplots(figsize=(8.5, 3.6))
ax.semilogy(t, np.maximum(gap, 1e-16), color="C3")
ax.set_xlabel("time"); ax.set_ylabel("separation of twin pendulums")
ax.set_title("1e-6 → complete decorrelation: the Lyapunov clock");""",
            ),
            (
                "md",
                """### The energy dial

More energy makes the chaos wilder, up to a point. The title shows the energy E, from about −29 (hanging nearly still) to about +31 with these sliders. Below −15 more than nine starts in ten are regular. Above that, two almost equal pendulums part faster and faster: the gap's growth rate (the Lyapunov exponent) is typically 0.8 per second just below E = 0 and about 1.5 near E = 19. Then it eases off, to about 1.3 at the top.""",
            ),
            (
                "code",
                """from ipywidgets import interact
import ipywidgets as widgets

def pendulum_demo(theta1=1.8, theta2=-1.9, omega2=0.5):
    _, tr = integrate((theta1, 0.0, theta2, omega2), t_max=25, dt=0.002)
    _, p_tip = positions(tr)
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.plot(p_tip[:, 0], p_tip[:, 1], lw=0.3, color="C0", alpha=0.85)
    ax.set_aspect("equal")
    ax.set_xlim(-2.2, 2.2); ax.set_ylim(-2.2, 2.2)
    E = energy(tr)
    ax.set_title(f"θ₁={theta1:.2f}, θ₂={theta2:.2f}, ω₂={omega2:.2f} — E = {E[0]:.2f}")
    plt.show()

interact(pendulum_demo,
         theta1=widgets.FloatSlider(value=1.8, min=-3.1, max=3.1, step=0.1),
         theta2=widgets.FloatSlider(value=-1.9, min=-3.1, max=3.1, step=0.1),
         omega2=widgets.FloatSlider(value=0.5, min=-2.0, max=2.0, step=0.1));""",
            ),
            (
                "md",
                """## 2 · The Newton fractal

Solve z³ = 1 by Newton's iteration z → z − p(z)/p′(z), from *every* pixel. There are three roots and three basins, and the boundaries between them are fractal: zooming in shows more boundary.""",
            ),
            (
                "code",
                """fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
basin, iters = newton_fractal([1, 0, 0, -1], width=721, height=541, scale=1.6, max_iter=40)
axes[0].imshow(basin, cmap="coolwarm")
axes[0].set_title("Basins of z³ = 1 (which root wins)")
im = axes[1].imshow(np.where(iters > 0, iters, np.nan), cmap="viridis")
fig.colorbar(im, ax=axes[1], shrink=0.8)
axes[1].set_title("Iterations to converge (bright = slow: the basin boundaries)")
for ax in axes:
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
fig.tight_layout();""",
            ),
            (
                "code",
                """fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
for ax, coeffs, title in zip(
    axes,
    ([1, 0, 0, -1], [1, 0, 0, 0, -1], [1, 0, 0, 0, 0, -1]),  # z^3-1, z^4-1, z^5-1
    ("z³ = 1", "z⁴ = 1", "z⁵ = 1"),
):
    b, it = newton_fractal(coeffs, width=481, height=421, scale=1.5, max_iter=40)
    ax.imshow(b, cmap="turbo")
    ax.set_title(title)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
fig.tight_layout();""",
            ),
            (
                "md",
                """### The degree dial

Polynomials of higher degree have more roots and finer boundaries. Pixels near a boundary take longest, and a few (1.6 % for z⁵ = 1) have not settled after the 40 steps allowed.""",
            ),
            (
                "code",
                """def newton_demo(degree=4):
    coeffs = np.zeros(degree + 1)
    coeffs[0] = 1.0
    coeffs[-1] = -1.0
    b, it = newton_fractal(coeffs, width=421, height=361, scale=1.5, max_iter=40)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.imshow(b, cmap="turbo")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_title(f"z^{degree} = 1 — {degree} basins")
    plt.show()

interact(newton_demo, degree=widgets.IntSlider(value=4, min=3, max=9));""",
            ),
            (
                "md",
                """## Takeaways

- **Deterministic does not mean predictable.** The pendulum's energy drifts by less than 2 × 10⁻⁷ in 30 seconds while its trajectory is unknowable past ten seconds; Newton's iteration is a textbook algorithm whose *basin boundaries* are chaotic.
- **Verification and chaos coexist.** We validated the integrator on the invariant (energy) even though the trajectory itself is unpredictable.
- **Everyday algorithms can be chaotic.** Root-finding runs inside every numerical library, and near these fractal boundaries a tiny change of starting point changes which root it finds.

**Next:** `11_playground.ipynb` to click things, then `12_economics_geopolitics.ipynb`, the first of the notebooks that take the same idea out of the physics lab.""",
            ),
        ]
    )
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}})
    path = NOTEBOOKS_DIR / "10_chaos_gallery.ipynb"
    nbf.write(nb, path)
    print("wrote", path)


def build_playground() -> None:
    cells = _cells(
        [
            (
                "md",
                """# Playground: five interactive toys

Move your cursor, click, drag and press buttons, and the simulations respond. (Run the cells in Jupyter Lab: `%matplotlib widget` canvases need a live kernel; each toy is self-contained, so run whichever you like and press ■ Stop when done.)

1. **Hawk & flock**: your cursor is a hawk; scatter the boids.
2. **Turing paint**: drag to paint chemistry, watch patterns grow.
3. **Sand garden**: click to drop grains, avalanche flashes show the reach.
4. **Black-hole camera**: live ray-traced view with camera dials.
5. **Vaccine challenge**: a mini-game: spend your budget, stop the outbreak.""",
            ),
            (
                "md",
                """## Toy 1 · Hawk & flock

Run the cell, then **sweep your cursor through the flock**. The boids treat it as a predator, scatter, then flock again. The order meter in the title shows how much organisation your hawk destroyed.""",
            ),
            (
                "code",
                """%matplotlib widget
import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as wdg
from matplotlib.animation import FuncAnimation

from complexity_lab.agents.boids import Boids

hawk_flock = Boids(n_boids=220, size=100, perception=12, separation_radius=4, seed=11)
hawk = {"xy": None}

fig_hawk, ax_hawk = plt.subplots(figsize=(6, 6))
pts_hawk = ax_hawk.scatter(hawk_flock.positions[:, 0], hawk_flock.positions[:, 1],
                           s=14, c=range(220), cmap="turbo")
ax_hawk.set_xlim(0, 100); ax_hawk.set_ylim(0, 100)
ax_hawk.set_xticks([]); ax_hawk.set_yticks([]); ax_hawk.grid(False)

def _on_move(event):
    if event.inaxes is ax_hawk and event.xdata is not None:
        hawk["xy"] = (event.xdata, event.ydata)

fig_hawk.canvas.mpl_connect("motion_notify_event", _on_move)

def _tick(_):
    hawk_flock.step()
    if hawk["xy"] is not None:
        d = hawk_flock.positions - np.array(hawk["xy"])
        d -= 100 * np.round(d / 100)
        dist = np.linalg.norm(d, axis=1, keepdims=True)
        push = (d / np.maximum(dist, 1e-9)) * np.where(dist < 16, (16 - dist) * 0.55, 0.0)
        hawk_flock.positions = (hawk_flock.positions + push) % 100
        # A shove alone leaves every heading untouched (the meter sat at 1.00); the
        # startled boids also turn to flee, which is what the order meter registers.
        hawk_flock.velocities = hawk_flock.velocities + 0.5 * push
    pts_hawk.set_offsets(hawk_flock.positions)
    ax_hawk.set_title(f"order {hawk_flock.order_parameter():.2f} — sweep your cursor through")
    return (pts_hawk,)

hawk_anim = FuncAnimation(fig_hawk, _tick, interval=50, cache_frame_data=False, blit=False)

btn_hawk = wdg.ToggleButton(value=True, description="⏸ Pause")
def _toggle_hawk(change):
    if change["new"]:
        hawk_anim.event_source.start()
        btn_hawk.description = "⏸ Pause"
    else:
        hawk_anim.event_source.stop()
        btn_hawk.description = "▶ Resume"
btn_hawk.observe(_toggle_hawk, names="value")
btn_hawk""",
            ),
            (
                "md",
                """## Toy 2 · Turing paint

A Gray-Scott canvas. **Click-drag to paint activator (V)**. What a daub becomes depends on the chemistry. With the default settings it grows into spreading pattern. Raise the feed rate and lower the kill rate and it floods the whole canvas; do the opposite and it fades at once. The f and k sliders change the chemistry *while it runs*.""",
            ),
            (
                "code",
                """%matplotlib widget
import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as wdg
from matplotlib.animation import FuncAnimation
from complexity_lab.patterns import GrayScott

gs = GrayScott((130, 130), f=0.037, k=0.06)
painting = {"on": False}

fig_gs, ax_gs = plt.subplots(figsize=(6, 6))
img_gs = ax_gs.imshow(gs.V, cmap="magma", vmin=0, vmax=1, interpolation="nearest")
ax_gs.set_xticks([]); ax_gs.set_yticks([]); ax_gs.grid(False)

def _paint(event):
    if event.inaxes is ax_gs and event.xdata is not None and painting["on"]:
        r, c = int(event.ydata), int(event.xdata)
        rr, cc = np.ogrid[-3:4, -3:4]
        gs.V[max(r-3,0):r+4, max(c-3,0):c+4] = np.maximum(
            gs.V[max(r-3,0):r+4, max(c-3,0):c+4], (rr**2 + cc**2 <= 9).astype(float) * 0.9)
        gs.U[max(r-3,0):r+4, max(c-3,0):c+4] *= 0.3

fig_gs.canvas.mpl_connect("button_press_event", lambda e: painting.update(on=True) or _paint(e))
fig_gs.canvas.mpl_connect("motion_notify_event", _paint)
fig_gs.canvas.mpl_connect("button_release_event", lambda e: painting.update(on=False))

def _tick_gs(_):
    for _ in range(6):
        gs.step()
    img_gs.set_data(gs.V)
    return (img_gs,)

gs_anim = FuncAnimation(fig_gs, _tick_gs, interval=60, cache_frame_data=False, blit=False)
ax_gs.set_title("paint with the cursor — patterns bloom")

fk = wdg.HBox([
    wdg.FloatSlider(value=0.037, min=0.01, max=0.05, step=0.001, description="feed f",
                    continuous_update=False),
    wdg.FloatSlider(value=0.06, min=0.05, max=0.068, step=0.0005, description="kill k",
                    continuous_update=False),
])
def _set_fk(change):
    gs.f = fk.children[0].value
    gs.k = fk.children[1].value
fk.children[0].observe(_set_fk, names="value")
fk.children[1].observe(_set_fk, names="value")
wdg.VBox([fk])""",
            ),
            (
                "md",
                """## Toy 3 · Sand garden

A critical sandpile. **Click anywhere to drop a grain there**. The flash shows every site that toppled and how many times. Same pile, same rules: some clicks do nothing, some set off half the garden. This is self-organised criticality (Bak, Tang & Wiesenfeld 1987).""",
            ),
            (
                "code",
                """%matplotlib widget
import numpy as np
import matplotlib.pyplot as plt
from complexity_lab.criticality import AbelianSandpile

garden = AbelianSandpile(51)
# Pre-drive at random sites until the whole garden is in its critical steady state
# (about 44 % of the sites sit at height 3). Dropping at the centre instead fills a
# disc of radius 13 and leaves the rest dead: 94 % of clicks then do nothing.
rng = np.random.default_rng(3)
for _ in range(10_000):
    garden.drop((int(rng.integers(0, 51)), int(rng.integers(0, 51))))

fig_sand, (ax_sand, ax_flash) = plt.subplots(1, 2, figsize=(11, 5.2))
img_sand = ax_sand.imshow(garden.grid, cmap="inferno", vmin=0, vmax=3, interpolation="nearest")
img_flash = ax_flash.imshow(garden.last_topple_map, cmap="viridis", vmin=0, vmax=8, interpolation="nearest")
ax_sand.set_title("pile heights — click to drop")
ax_flash.set_title("last avalanche (topple counts)")
for ax in (ax_sand, ax_flash):
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)

def _drop(event):
    if event.inaxes is ax_sand and event.xdata is not None:
        garden.drop((int(event.ydata), int(event.xdata)))
        img_sand.set_data(garden.grid)
        img_flash.set_data(garden.last_topple_map)
        ax_flash.set_title(f"last avalanche: size {int(garden.last_topple_map.sum())}")
        fig_sand.canvas.draw_idle()

fig_sand.canvas.mpl_connect("button_press_event", _drop)
fig_sand.canvas.draw_idle()""",
            ),
            (
                "md",
                """## Toy 4 · Black-hole camera

A small ray-traced view that updates live. The dials re-trace every photon path: tip the camera toward edge-on to see the disk's far side warp over the shadow; toggle Doppler to see one side brighten; spin the azimuth.""",
            ),
            (
                "code",
                """%matplotlib widget
import matplotlib.pyplot as plt
from complexity_lab.relativity import render_disk
import ipywidgets as widgets
from IPython.display import display

def bh_view(inclination=80.0, azimuth=0.0, disk_out=15.0, doppler=True):
    img = render_disk(width=120, height=88, camera_r=24.0,
                      inclination_deg=float(inclination),
                      azimuth_deg=float(azimuth),
                      r_out=float(disk_out), doppler=bool(doppler))
    fig, ax = plt.subplots(figsize=(6, 4.6))
    ax.imshow(img, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(f"incl {inclination:.0f}° · az {azimuth:.0f}° · disk ≤ {disk_out:.0f}M"
                 f" · {'Doppler on' if doppler else 'Doppler off'}")
    plt.show()

interact_bh = widgets.interactive(bh_view,
    inclination=widgets.FloatSlider(80.0, min=55.0, max=89.5, step=0.5, continuous_update=False),
    azimuth=widgets.FloatSlider(0.0, min=0.0, max=360.0, step=15.0, continuous_update=False),
    disk_out=widgets.FloatSlider(15.0, min=9.0, max=20.0, step=1.0, continuous_update=False),
    doppler=widgets.Checkbox(True, description="Doppler beaming"))
display(interact_bh)""",
            ),
            (
                "md",
                """## Toy 5 · The vaccine challenge

**You are the health ministry.** A hub-dominated contact network (120 people), an epidemic coming (β = 0.2). **Click nodes to vaccinate** (purple). You have **15 doses**. Then press *Outbreak!*: twelve seeded outbreaks run through your vaccinated network, each node turns redder the more often it was reached, and the average is set against the random and hub-targeted baselines for the same budget, judged on the same twelve outbreaks. To beat the targeted baseline you have to find the hubs by eye.""",
            ),
            (
                "code",
                """%matplotlib widget
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import ipywidgets as wdg
from complexity_lab.networks import barabasi_albert
from complexity_lab.networks.epidemics import vaccination_experiment

g_net = barabasi_albert(120, m=2, seed=6)
pos_net = nx.spring_layout(g_net, seed=7)
BUDGET = 15
vax = set()
game = {"over": False}

fig_game, ax_game = plt.subplots(figsize=(7.5, 6.5))
ax_game.set_xticks([]); ax_game.set_yticks([]); ax_game.grid(False)
ax_game.set_xlim(-1.05, 1.05); ax_game.set_ylim(-1.05, 1.05)

node_colors = lambda: ["#9a6df2" if n in vax else "#9aa5b1" for n in g_net.nodes()]
nodes_art = nx.draw_networkx_nodes(g_net, pos_net, ax=ax_game, node_size=48,
                                   node_color=node_colors(), edgecolors="white", linewidths=0.4)
nx.draw_networkx_edges(g_net, pos_net, ax=ax_game, edge_color="#c8cdd4", width=0.5)

def _vaccinate(event):
    if game["over"] or event.inaxes is not ax_game or event.xdata is None:
        return
    nodes = np.array([pos_net[n] for n in g_net.nodes()])
    d = np.linalg.norm(nodes - np.array([event.xdata, event.ydata]), axis=1)
    nearest = list(g_net.nodes())[int(d.argmin())]
    if d.min() < 0.05:
        if nearest in vax:
            vax.remove(nearest)
        elif len(vax) < BUDGET:
            vax.add(nearest)
        nodes_art.set_color(node_colors())
        ax_game.set_title(f"doses left: {BUDGET - len(vax)}")
        fig_game.canvas.draw_idle()

fig_game.canvas.mpl_connect("button_press_event", _vaccinate)
ax_game.set_title(f"click to vaccinate — doses: {BUDGET}")

def run_outbreak(_):
    if not vax or game["over"]:
        return
    game["over"] = True
    frac = len(vax) / g_net.number_of_nodes()
    kw = dict(beta=0.2, gamma=0.1, n_trials=12, seed=1)
    # Your choice is judged over the same twelve seeded outbreaks as the two baselines.
    # (Until 2026-12-01 one outbreak stood against their averages: vaccinating exactly the
    # hubs scored 11 % against "targeted 31 %" and won by the luck of a seed.)
    yours, outbreaks = vaccination_experiment(g_net, "targeted", frac, nodes=sorted(vax), details=True, **kw)
    rand = vaccination_experiment(g_net, "random", frac, **kw)
    targ = vaccination_experiment(g_net, "targeted", frac, **kw)
    reds = plt.colormaps["Reds"]
    colors = ["#9a6df2" if n in vax
              else "#9aa5b1" if outbreaks[n] == 0                    # never reached
              else reds(0.35 + 0.65 * outbreaks[n] / kw["n_trials"]) # reached in that share of outbreaks
              for n in g_net.nodes()]
    nodes_art.set_color(colors)
    if yours < targ - 0.005:
        verdict = "🏆 beat targeted!"
    elif yours <= targ + 0.005:
        verdict = "🤝 matched targeted"
    elif yours < rand - 0.005:
        verdict = "🙂 beat random"
    else:
        verdict = "😕 worse than random"
    ax_game.set_title(f"12 outbreaks: {yours:.0%} infected on average — "
                      f"random {rand:.0%}, targeted {targ:.0%}\\n{verdict}")
    fig_game.canvas.draw_idle()

btn_outbreak = wdg.Button(description="😈 Outbreak!", button_style="danger")
btn_outbreak.on_click(run_outbreak)
btn_reset = wdg.Button(description="↺ Reset")
def _reset(_):
    vax.clear()
    game["over"] = False
    nodes_art.set_color(node_colors())
    ax_game.set_title(f"click to vaccinate — doses: {BUDGET}")
    fig_game.canvas.draw_idle()
btn_reset.on_click(_reset)
wdg.HBox([btn_outbreak, btn_reset])""",
            ),
            (
                "md",
                """## Where to go next

Every toy is the library plus a few dozen lines of code, so you can change a parameter or build your own.

Back to the guided tour: `00_demo` to `10_chaos_gallery`; then `12` to `16` take the same idea into economics, evolution, scaling and critical points, and `17_exercises` lets you test yourself.""",
            ),
        ]
    )
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}})
    path = NOTEBOOKS_DIR / "11_playground.ipynb"
    nbf.write(nb, path)
    print("wrote", path)


def build_12() -> None:
    cells = _cells(
        [
            (
                "md",
                """# 12 · Economics & Geopolitics: Wealth, Markets, Arms Races and Opinions

**Econophysics** and **quantitative international relations** use the same tools: interacting agents, feedback and nonlinearity. Four models:

1. **The wealth machine**: money-conserving random exchanges reproduce Boltzmann-Gibbs statistics; an edge for the richer side in each trade empties the bottom; a tax refills it.
2. **The minority game**: Arthur's El Farol bar as a market: agents with zero communication beat coin-flipping when their memory has the right length, and herd when it is too short.
3. **The arms race**: Richardson's equations, first set out in 1919, developed in 1939 and published in full in 1960: two eigenvalues decide whether it settles or runs away.
4. **The opinion war**: bounded confidence and echo chambers.""",
            ),
            (
                "code",
                """%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt

from complexity_lab import viz
from complexity_lab.economics import AssetExchange, MinorityGame, gini
from complexity_lab.geopolitics import (
    ArmsRace, DeffuantOpinions, richardson_eigenvalues, richardson_fixed_point, richardson_outlook,
)""",
            ),
            (
                "md",
                """## 1 · The wealth machine

N agents start with identical money. Each meeting **pools the pair's money and re-divides it at random**. Nobody invests, saves, or cheats, yet the stationary distribution is the *exponential* (Boltzmann-Gibbs), with a Gini coefficient (0 when everyone holds the same, near 1 when one agent holds everything) of 0.5 on average: maximum-entropy statistics, not talent, already generates substantial inequality (Dragulescu & Yakovenko 2000).

Two dials change the picture:

- **advantage**: the richer side of each trade keeps at least a share of the pool, and in a fraction `advantage / 2` of trades (three in ten at 0.6) takes all of it;
- **tax**: skim a fraction of every transfer and hand it back equally.""",
            ),
            (
                "code",
                """regimes = [
    ("fair exchange", dict(advantage=0.0, tax_rate=0.0)),
    ("advantage 0.6", dict(advantage=0.6, tax_rate=0.0)),
    ("advantage 0.6 + 20% tax", dict(advantage=0.6, tax_rate=0.20)),
]
colors = ("C0", "C3", "C2")

economies = []
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))
for (label, kw), color in zip(regimes, colors):
    eco = AssetExchange(n_agents=600, seed=7)
    hist = eco.run(rounds=50, n_transactions=4000, **kw)
    economies.append(eco)
    ax1.plot(hist, lw=2, color=color, label=f"{label} → Gini {hist[-1]:.2f}")
    ax2.hist(eco.money, bins=np.arange(0, 510, 10), histtype="step", lw=2, color=color, label=label)
ax1.set_xlabel("round"); ax1.set_ylabel("Gini coefficient"); ax1.legend(fontsize=9)
ax1.set_title("Inequality trajectories")

money = np.arange(5, 500, 10)                       # bin centres; everyone started with 100
ax2.plot(money, 600 * 10 * np.exp(-money / 100) / 100, "k:", lw=2, label="exponential, mean 100")
ax2.set_yscale("log"); ax2.set_xlabel("money"); ax2.set_ylabel("agents per 10-unit bin")
ax2.set_title("Money after 50 rounds (600 agents)"); ax2.legend(fontsize=9);""",
            ),
            (
                "code",
                """print(f"{'regime':24s} {'Gini':>5s} {'own nothing':>13s} {'top 1%':>7s} {'richest':>8s} {'poorest half':>13s}")
for (label, kw), eco in zip(regimes, economies):
    m = np.sort(eco.money)
    nothing = int(np.sum(m == 0))
    print(f"{label:24s} {gini(m):5.2f} {nothing:5d} ({nothing / 600:3.0%}) {eco.top_share(0.01):7.0%} "
          f"{m[-1] / 100:7.0f}x {m[:300].sum() / m.sum():13.1%}")

others = [AssetExchange(600, seed=s).run(50, 4000)[-1] for s in range(12)]
print(f"\\nfair exchange, Gini after 50 rounds in 12 other runs: mean {np.mean(others):.3f}, standard deviation {np.std(others):.3f}")""",
            ),
            (
                "code",
                """# Is the top of the distribution a power law or an exponential?
# One economy of 600 agents is too small to tell, so pool twenty of a thousand.
def pooled_money(advantage, n_worlds=20, n_agents=1000):
    out = []
    for s in range(n_worlds):
        eco = AssetExchange(n_agents, seed=100 + s)
        eco.run(40, 4000, advantage=advantage)
        out.append(eco.money)
    return np.sort(np.concatenate(out))

print("Fit to P(money ≥ x) over a window: power law against exponential")
print(f"{'advantage':>9s} | {'window':>18s} | {'power-law exponent':>19s} | {'r² power':>8s} | {'r² exp.':>8s}")
for advantage in (0.0, 0.6):
    w = pooled_money(advantage)
    above = 1 - np.arange(1, w.size + 1) / w.size          # P(money ≥ x)
    for lo_p, hi_p in ((90, 99), (99, 99.9)):
        lo, hi = np.percentile(w, [lo_p, hi_p])
        m = (w >= lo) & (w <= hi)
        lx, ly = np.log(w[m]), np.log(above[m])
        slope = np.polyfit(lx, ly, 1)[0]
        print(f"{advantage:9.1f} | richest {100 - hi_p:4.1f}–{100 - lo_p:3.0f}% | {slope:19.2f} | "
              f"{np.corrcoef(lx, ly)[0, 1] ** 2:8.4f} | {np.corrcoef(w[m], ly)[0, 1] ** 2:8.4f}")""",
            ),
            (
                "md",
                """With fair exchange the money follows the exponential, the dotted line in the first figure. Its Gini coefficient ends at 0.47 in this run, a little low by chance: across twelve other runs the same economy averages 0.497, with a standard deviation of 0.015.

Advantage changes the shape in two ways, and neither is an oligarchy. It drives a share of the agents to exactly zero money: 96 of the 600, or 16 %. And it stretches the top a little: the richest agent holds seven times the average stake instead of five. But the richest 1 % hold only 7 % of all the money, against 5 % with fair exchange, and more time does not change that: over twelve seeds they still hold 7 % after 2,000 rounds, forty times longer. Most of the extra inequality is at the bottom, where the poorest half's share falls from 17 % to 8 %. The Lorenz curve below shows it. It lines people up from poorest to richest and plots the share of all the money held by the poorest 10 %, 20 % and so on, so equal shares give the diagonal. The red line lies flat along the axis for the first sixth of the population.

Nor is the upper tail a power law. For fair exchange an exponential fits better in both windows, as it should: that is the exact law for a large population. With advantage the two fits are too close to settle. In this sample the exponential leads narrowly, 0.9988 against 0.9917 over the richest 1–10 %; in other samples of this size the power law leads instead. What does not change from sample to sample is that the fitted power-law exponent steepens between the two windows: −3.1 to −5.1 for fair exchange and −2.5 to −4.6 with advantage. A distribution that follows a power law keeps the same exponent wherever you look.

The tax undoes most of it. Nobody is left with nothing, because everyone receives the redistributed money, and the Gini falls to 0.33.""",
            ),
            (
                "code",
                """fig, ax = plt.subplots(figsize=(6.2, 5.2))
ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="perfect equality")
for (label, kw), color in zip(regimes, colors):
    eco = AssetExchange(n_agents=600, seed=7)
    eco.run(rounds=50, n_transactions=4000, **kw)
    pop, cum = eco.lorenz_curve()
    ax.plot(pop, cum, lw=2, color=color, label=f"{label} (Gini {gini(eco.money):.2f})")
ax.set_xlabel("cumulative share of population (poorest → richest)")
ax.set_ylabel("cumulative share of wealth")
ax.legend(fontsize=9); ax.set_title("Lorenz curves: how far from equality?");""",
            ),
            (
                "md",
                """### The inequality dial

Drag advantage up (each re-division favors the rich) and watch the Lorenz curve bow; then add tax and watch it straighten.""",
            ),
            (
                "code",
                """from ipywidgets import interact
import ipywidgets as widgets

def wealth_demo(advantage=0.4, tax=0.1):
    eco = AssetExchange(n_agents=500, seed=7)
    hist = eco.run(rounds=40, n_transactions=4000, advantage=advantage, tax_rate=tax)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax1.plot(hist, color="C0")
    ax1.set_ylim(0.25, 1.0)
    ax1.set_xlabel("round"); ax1.set_ylabel("Gini")
    pop, cum = eco.lorenz_curve()
    ax2.plot(pop, cum, lw=2, color="C3")
    ax2.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax2.set_xlabel("population share"); ax2.set_ylabel("wealth share")
    fig.suptitle(f"advantage {advantage:.2f}, tax {tax:.2f} → Gini {gini(eco.money):.2f}, "
                 f"top-1% owns {eco.top_share(0.01):.0%}")
    plt.show()

interact(wealth_demo,
         advantage=widgets.FloatSlider(value=0.4, min=0.0, max=0.9, step=0.05),
         tax=widgets.FloatSlider(value=0.1, min=0.0, max=0.5, step=0.05));""",
            ),
            (
                "md",
                """## 2 · The minority game: markets beating coin flips

101 agents, one bar with 50 seats (buy/sell, attend/stay). The **minority** side wins each round. Each agent owns 2 crude strategies, tables that map the last *m* outcomes to a prediction, and plays its better-scoring one. The agents do not communicate.

Plot attendance volatility σ²/N against memory *m*. The coin-flipping baseline is 1.0: attendance is the number choosing one side minus the number choosing the other, a sum of ±1 choices with variance N.""",
            ),
            (
                "code",
                """ms = [2, 3, 4, 5, 6, 7, 8]
vols, kurts = [], []
for m in ms:
    mg = MinorityGame(101, n_strategies=2, memory=m, seed=11)
    mg.run(3000)
    a = mg.attendance[1500:].astype(float)
    vols.append(a.var() / 101)
    kurts.append(((a - a.mean()) ** 4).mean() / a.var() ** 2 - 3)      # 0 for a Gaussian
vols, kurts = np.array(vols), np.array(kurts)

print("  m | 2^m / N | σ²/N | excess kurtosis")
for m, v, k in zip(ms, vols, kurts):
    print(f"  {m} |   {2 ** m / 101:5.2f}  | {v:4.2f} | {k:+5.2f}")

from matplotlib.ticker import FuncFormatter, NullFormatter

fig, ax = plt.subplots(figsize=(8, 4.4))
ax.plot(ms, vols, "o-", color="C0", label="minority game")
ax.axhline(1.0, color="C3", ls="--", label="coin-flipping baseline (1.0)")
ax.axvspan(4.5, 6.5, color="gold", alpha=0.2, label="coordination window")
ax.set_xlabel("memory m (history bits)")
ax.set_ylabel("attendance volatility σ²/N")
ax.set_yscale("log")
ax.set_yticks([0.1, 0.2, 0.5, 1, 2, 4])
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax.yaxis.set_minor_formatter(NullFormatter())
ax.legend(); ax.set_title("The efficiency curve of the Minority Game");""",
            ),
            (
                "md",
                """Three regimes in one curve, against a baseline of 1.0:

- **short memory** (m = 2, 3, 4): agents crowd onto the same few strategies: the volatility σ²/N is 3.6, 2.9 and 3.0, so attendance swings 1.7 to 1.9 times as far as random (the swing is the square root of the volatility).
- **the window** (m = 5, 6, with 2^m about 0.3 and 0.6 of N): volatility falls to 0.14 and 0.29. Nobody is in charge, yet attendance swings only a half to a third as far as a coin-flip crowd's (1/√0.29 = 1.9, 1/√0.14 = 2.7).
- **long memory** (m = 7, 8): with 2^m larger than N (1.3 and 2.5 times), volatility climbs back toward random (0.44, 0.66).

In this model efficiency is an outcome of adaptation, not an assumption."""
            ),
            (
                "md",
                """With three bits of memory the attendance swings between about −37 and +37 every round or two: the population splits into two crowds that take turns losing. That is herding from self-interest. The spread is nearly twice what random agents produce, about 19 against 10, but it is not fat-tailed. The histogram is flat, with a handful of preferred values and nothing beyond ±40, and its excess kurtosis is −0.74.

Fat tails are often blamed on herding in markets. Here the herding regime has the thinnest tails of all. Near the bottom of the volatility curve and beyond it the kurtosis is slightly positive, +0.1 to +0.5. That is one run of 1,500 rounds for each memory, too few to tell +0.1 from zero.""",
            ),
            (
                "code",
                """mg = MinorityGame(101, 2, memory=3, seed=12)
mg.run(600)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4))
ax1.plot(mg.attendance, lw=0.8, color="C0")
ax1.axhline(0, color="grey", lw=0.8)
ax1.set_xlabel("round"); ax1.set_ylabel("attendance A")
ax1.set_title(f"Short memory (m = 3): herding, σ²/N = {mg.volatility():.1f}")
a = mg.attendance.astype(float)
ax2.hist(a, bins=40, color="C0", alpha=0.8, density=True)
xs = np.linspace(a.min() - 10, a.max() + 10, 200)
ax2.plot(xs, np.exp(-xs ** 2 / (2 * 101)) / np.sqrt(2 * np.pi * 101), "r--", lw=2,
         label="Gaussian, random agents (σ = √101)")
ax2.set_xlabel("attendance"); ax2.legend()
ax2.set_title(f"Attendance, 600 rounds: excess kurtosis {mg.excess_kurtosis():+.2f}");"""
            ),
            (
                "md",
                """## 3 · The arms race: Richardson's two eigenvalues

Lewis Fry Richardson, pacifist and father of numerical weather prediction, first set out this model in *Mathematical Psychology of War* (1919), developed it in *Generalized Foreign Politics* (1939), and published it in full in *Arms and Insecurity* (1960). Two rivals:

$$\\dot{x} = \\underbrace{a y}_{\\text{defense}} - \\underbrace{b x}_{\\text{fatigue}} + \\underbrace{g}_{\\text{grievance}}, \\qquad \\dot{y} = c x - d y + h$$

Each side arms in proportion to the other's arsenal (*defense*), is dragged down by the economic cost of what it already has (*fatigue*), and carries a standing ambition or fear (*grievance*, possibly negative). The outcome depends on the eigenvalues of [[−b, a], [c, −d]]: both negative → the race relaxes to an equilibrium; one positive → runaway escalation. Richardson fitted it to the arms race of 1909–1914 and found the runaway regime. *Arms and Insecurity* appeared after his death, in 1960.""",
            ),
            (
                "code",
                """presets = [
    ("détente (fatigue wins)", dict(a=1.0, b=2.2, c=1.0, d=2.2, g=0.5, h=0.5), (30, 5)),
    ("escalation (defense wins)", dict(a=2.5, b=1.0, c=2.5, d=1.0, g=0.0, h=0.0), (10, 10)),
    ("goodwill (negative grievance)", dict(a=1.0, b=2.0, c=1.0, d=2.0, g=-1.0, h=-1.0), (30, 30)),
]
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
for ax, (label, params, s0) in zip(axes, presets):
    race = ArmsRace(*s0, **params)
    t, traj = race.run(24, dt=0.1)
    ax.plot(t, traj[:, 0], color="C0", label="nation X")
    ax.plot(t, traj[:, 1], color="C3", label="nation Y")
    fp = richardson_fixed_point(**params)
    if fp and max(map(abs, fp)) < 60 and race.is_stable():
        ax.plot(t[-1], fp[0], "k*", ms=12)
    ax.set_title(f"{label}\\n{'stable' if race.is_stable() else 'UNSTABLE'}")
    ax.set_xlabel("time"); ax.set_ylabel("armaments")
    ax.set_ylim(-2, 45)
axes[0].legend(fontsize=9)
fig.tight_layout();""",
            ),
            (
                "md",
                """### The arms-race dials

Drag defense (a = c) against fatigue (b = d) and watch the phase boundary at a·c = b·d appear: below it every trajectory drains to equilibrium; above it, the equilibrium repels and the race runs away from it without end. Which way depends on where it starts: above the equilibrium it escalates, below it armaments fall without bound, below zero, which the equation does not forbid (Richardson read negative armaments as goodwill). Exactly on the boundary the race neither settles nor runs away exponentially: grievance alone drives it up or down in a straight line, and with no grievance it holds still. The small g and h terms shift where the equilibrium sits. On these sliders an unstable race from (20, 12) always starts above it and escalates; the web app's finer sliders reach the other case: defense 1.05 against fatigue 1.00 with grievance −1 puts the equilibrium at 20 each, above the start, and that race collapses.""",
            ),
            (
                "code",
                """def arms_demo(defense=1.0, fatigue=2.2, grievance=0.3):
    params = dict(a=defense, b=fatigue, c=defense, d=fatigue, g=grievance, h=grievance)
    race = ArmsRace(20, 12, **params)
    t, traj = race.run(20, dt=0.1)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(t, traj[:, 0], color="C0", lw=2, label="nation X")
    ax.plot(t, traj[:, 1], color="C3", lw=2, label="nation Y")
    fp = richardson_fixed_point(**params)
    verdict = {"settles": "STABLE RACE" if race.is_stable() else "MARGINAL: holds still",
               "escalates": "RUNAWAY ESCALATION" if defense > fatigue else "STEADY ESCALATION",
               "disarms": "RUNAWAY DISARMAMENT" if defense > fatigue else "STEADY DISARMAMENT"}[
        richardson_outlook(defense, fatigue, defense, fatigue, grievance, grievance, 20, 12)]
    ax.set_title(f"defense {defense:.1f} vs fatigue {fatigue:.1f} → {verdict}")
    ax.set_xlabel("time"); ax.set_ylabel("armaments"); ax.legend()
    ax.set_ylim(-2, 80)
    plt.show()

interact(arms_demo,
         defense=widgets.FloatSlider(value=1.0, min=0.2, max=3.0, step=0.1),
         fatigue=widgets.FloatSlider(value=2.2, min=0.2, max=3.0, step=0.1),
         grievance=widgets.FloatSlider(value=0.3, min=-1.0, max=1.0, step=0.1));""",
            ),
            (
                "md",
                """## 4 · The opinion war: polarization from bounded confidence

Agents hold opinions on [0, 1] and nudge each other **only when they already agree within ε** (bounded confidence).

- Big ε: the population converges to consensus.
- Small ε: opinions crystallize into persistent clusters, with no media involved.
- Add **echo chambers** (two blocs, each exposed only to its own media): hard, durable two-camp division.""",
            ),
            (
                "code",
                """fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
cases = [
    ("ε = 0.9 → consensus", dict(epsilon=0.9)),
    ("ε = 0.25 → fragmentation", dict(epsilon=0.25)),
    ("ε = 0.25 + echo chambers", dict(epsilon=0.25, propaganda=0.02, two_sided=True)),
]
rng_snap = np.random.default_rng(0)
initial = rng_snap.random(400)
for ax, (label, kw) in zip(axes, cases):
    model = DeffuantOpinions(400, mu=0.3, seed=9, **kw)
    model.opinions = initial.copy()
    snaps = model.run(rounds=50, n_pairs=3000, record_every=10)
    for s, snap in enumerate([initial, *snaps]):            # the start, then every tenth round
        ax.scatter(snap, np.full(400, 10 * s), s=1.5, color="C0", alpha=0.35)
    ax.set_title(f"{label}\\nfinal clusters: {model.n_clusters()}, spread {model.spread:.2f}", fontsize=10)
    ax.set_xlabel("opinion"); ax.set_ylabel("round")
    ax.set_ylim(-2, 52)
fig.tight_layout();""",
            ),
            (
                "md",
                """### The tolerance dial & the propaganda dial

A small ε is a **narrow mind**: you listen only to people who already nearly agree with you. Sweep ε from 0.2 (fragmented tribes) to 1.0 (global consensus); then test whether one-sided media can drag a consensus, or whether echo chambers are required to split it.""",
            ),
            (
                "code",
                """def opinion_demo(epsilon=0.4, propaganda=0.0, echo=False):
    # echo chambers: people meet only within their own half of the population, and with
    # propaganda above zero each half's media pulls toward its own pole.
    model = DeffuantOpinions(400, mu=0.3, epsilon=epsilon, propaganda=propaganda,
                             two_sided=echo, seed=9)
    model.opinions = initial.copy()
    snaps = model.run(rounds=50, n_pairs=3000, record_every=10)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for s, snap in enumerate([initial, *snaps]):            # the start, then every tenth round
        ax.scatter(snap, np.full(400, 10 * s), s=2, color="C0", alpha=0.4)
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-2, 52)
    mode = "echo chambers" if echo else ("one-sided media" if propaganda else "free mixing")
    ax.set_title(f"ε = {epsilon:.2f}, {mode} → {model.n_clusters()} cluster(s), spread {model.spread:.2f}")
    ax.set_xlabel("opinion"); ax.set_ylabel("round")
    plt.show()

interact(opinion_demo,
         epsilon=widgets.FloatSlider(value=0.4, min=0.15, max=1.0, step=0.05),
         propaganda=widgets.FloatSlider(value=0.0, min=0.0, max=0.05, step=0.005),
         echo=widgets.Checkbox(False, description="echo chambers (two-sided)"));""",
            ),
            (
                "md",
                """## Takeaways

- **Economics**: the exponential body of the wealth distribution needs no story about talent: random exchange gives it. An edge for the richer side adds inequality by emptying the bottom, not by building an oligarchy, and redistribution is the dial that undoes it.
- **Markets**: efficiency is *emergent*: agents who each own two strategies collectively beat random when their memory has the right length, and herd when it is too short.
- **Geopolitics**: an arms race is a linear ODE system, and the sign of an eigenvalue decides whether it settles or runs away.
- **Opinions**: bounded confidence alone breaks opinion into camps when tolerance is small, and two-sided media with separate audiences splits it at every tolerance tried.

**Next:** `13_tipping_cascades.ipynb`: slow drift, sudden collapse.""",
            ),
        ]
    )
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}})
    path = NOTEBOOKS_DIR / "12_economics_geopolitics.ipynb"
    nbf.write(nb, path)
    print("wrote", path)


def build_13() -> None:
    cells = _cells(
        [
            (
                "md",
                """# 13 · Tipping Points & Cascades: When Systems Fall Over

Two ways a system can fail suddenly:

1. **Tipping points**: the fold bifurcation: a parameter drifts, nothing seems to happen, then everything happens at once (lakes flip murky, climates shift, markets crash). The approach leaves **early-warning signals**: variance and autocorrelation rise as the system slows down (Scheffer et al. 2009).
2. **Cascading failures**: Motter-Lai (2002) load cascades on networks: one substation takes the grid with it, because its load is re-routed through others that then overload.""",
            ),
            (
                "code",
                """%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx

from complexity_lab import viz
from complexity_lab.criticality import (
    early_warning_signals, simulate_drift, stable_equilibrium, tip_time,
)
from complexity_lab.networks import GridCascade, barabasi_albert, erdos_renyi, watts_strogatz""",
            ),
            (
                "md",
                """## 1 · The fold bifurcation

$$\\dot{x} = r + x^2$$

For r < 0 a stable equilibrium sits at x* = −√(−r). Drift r slowly upward: the state tracks the branch, the branch bends toward the saddle… and at r = 0 they collide. Past it no equilibrium exists: the state departs, and from the outside it looks like a sudden, unprovoked collapse.""",
            ),
            (
                "code",
                """sim = simulate_drift(r_start=-1.5, r_end=0.6, T=500, noise=0.05, seed=7)
t_tip = tip_time(sim)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.4))
ax1.plot(sim["t"], sim["x"], lw=0.8, color="C0")
if t_tip is not None:
    ax1.axvline(t_tip, color="C3", ls="--", label=f"tip at t ≈ {t_tip:.0f}")
    ax1.legend()
ax1.set_xlabel("time"); ax1.set_ylabel("state x")
ax1.set_title("Slow drift: calm, calm… collapse")

rs = np.linspace(-1.5, 0.6, 200)
ax2.plot(rs[rs < 0], [stable_equilibrium(r) for r in rs[rs < 0]], lw=2.5, color="C0", label="stable branch")
ax2.plot(rs, -np.sqrt(np.maximum(-rs, 0)), ":", color="grey", lw=1)
ax2.plot(sim["r"][::20], sim["x"][::20], ".", ms=2, color="C0", alpha=0.5)
ax2.plot(0, 0, "*", ms=16, color="C3", label="fold (saddle-node)")
ax2.set_xlabel("parameter r"); ax2.set_ylabel("state x")
ax2.legend(); ax2.set_title("The fold: the branch ends at r = 0");""",
            ),
            (
                "md",
                """## 2 · Early-warning signals

Near the fold the state's return rate → 0 (**critical slowing down**): perturbations recover slowly, so noise accumulates. Two rolling statistics on the pre-tip time series show it: **variance rises** and **lag-1 autocorrelation rises** (the series becomes redder). This is the basis of real-world tipping detection in paleoclimate and ecology.""",
            ),
            (
                "code",
                """branch = sim["x"][sim["t"] < t_tip - 30]
ews = early_warning_signals(branch, window=len(branch) // 6)
idx = ews["t_centre"] / len(branch) * (t_tip - 30)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
ax1.plot(idx, ews["variance"][ews["valid"]], lw=2, color="C3")
ax1.set_ylabel("rolling variance")
ax1.set_title("Early warning: both signals rise as the fold approaches")
ax2.plot(idx, ews["ar1"][ews["valid"]], lw=2, color="C1")
ax2.set_ylabel("lag-1 autocorrelation")
ax2.set_xlabel("time (approaching the tip)")
ax2.set_ylim(-0.2, 1.0);""",
            ),
            (
                "code",
                """# Control: the same analysis on a system NOT approaching a fold (white noise
# plus a stationary drift) — both signals stay flat.
rng = np.random.default_rng(0)
control = np.cumsum(rng.normal(0, 0.02, 4000)) * 0 + rng.normal(0, 1, 4000)
ews_c = early_warning_signals(control, window=500)
i0, i1 = ews_c["t_centre"][0], ews_c["t_centre"][-1]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.2))
ax1.plot(ews_c["variance"][ews_c["valid"]], color="grey"); ax1.set_title("control: variance flat")
ax2.plot(ews_c["ar1"][ews_c["valid"]], color="grey"); ax2.set_title("control: AR(1) flat")
for ax in (ax1, ax2): ax.set_xlabel("time")""",
            ),
            (
                "md",
                """### The drift dial

Drag the final parameter value toward (or past) the fold. The early-warning signals rise only as the fold gets close. This is why short records far from a tip give no warning: the slowing down is local to the fold.""",
            ),
            (
                "code",
                """from ipywidgets import interact
import ipywidgets as widgets

def drift_demo(r_end=-0.1, noise=0.06):
    s = simulate_drift(-1.5, float(r_end), T=600, noise=float(noise), seed=11)
    tt = tip_time(s)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(s["t"], s["x"], lw=0.8, color="C0")
    if tt is not None:
        ax.axvline(tt, color="C3", ls="--")
        ax.set_title(f"TIPPED at t ≈ {tt:.0f}")
    else:
        ax.set_title(f"r → {r_end:.2f}: holding on (no tip)")
    ax.set_xlabel("time"); ax.set_ylabel("state x")
    plt.show()

interact(drift_demo,
         r_end=widgets.FloatSlider(value=-0.1, min=-1.4, max=0.6, step=0.05),
         noise=widgets.FloatSlider(value=0.06, min=0.0, max=0.2, step=0.02));""",
            ),
            (
                "md",
                """## 3 · Cascading failures

Motter and Lai (2002) gave every node of a network a **load** and a **capacity** of (1 + α) times that load, where α is the spare capacity the operator pays for. The load is the amount of shortest-path traffic passing through the node. When a node fails, the traffic is re-routed along the remaining shortest paths, and some surviving nodes now carry more than their capacity. They fail too, the traffic is re-routed again, and a cascade can run away.

Each step recomputes the shortest paths, so this section uses small networks (150 nodes).""",
            ),
            (
                "code",
                """scale_free = barabasi_albert(150, m=2, seed=0)
homogeneous = erdos_renyi(150, mean_degree=4, seed=0)
alphas = np.array([0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2])

results = {}
for name, graph in (("scale-free", scale_free), ("homogeneous", homogeneous)):
    attack, random_failure = [], []
    for a in alphas:
        model = GridCascade(graph, tolerance=float(a))
        attack.append(model.trigger(attack="hub"))
        random_failure.append(model.cascade_sizes(12, attack="random", seed=1).mean())
    n = graph.number_of_nodes()
    results[name] = (np.array(attack) / n, np.array(random_failure) / n)

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), sharey=True)
for ax, (name, graph_label) in zip(axes, (("scale-free", "scale-free network, 150 nodes"),
                                          ("homogeneous", "homogeneous network, 150 nodes"))):
    attack, random_failure = results[name]
    ax.plot(alphas, attack, "s-", color="C3", label="most-loaded node attacked")
    ax.plot(alphas, random_failure, "o-", color="C0", label="random node fails (mean of 12)")
    ax.set_title(graph_label); ax.set_xlabel("spare capacity α"); ax.set_ylim(0, 1)
    ax.legend(loc="upper right")
axes[0].set_ylabel("share of nodes lost")
fig.suptitle("Cascade size against spare capacity", y=1.02); fig.tight_layout()

print(f"{'α':>4} | {'scale-free':^21} | {'homogeneous':^21}")
print(f"{'':>4} | {'attacked':>9} {'random':>9} | {'attacked':>9} {'random':>9}")
for i, a in enumerate(alphas):
    s, h = results["scale-free"], results["homogeneous"]
    print(f"{a:4.1f} | {100 * s[0][i]:8.0f}% {100 * s[1][i]:8.1f}% | {100 * h[0][i]:8.0f}% {100 * h[1][i]:8.1f}%")""",
            ),
            (
                "md",
                """With spare capacity of 20 % or more, a random failure costs little on average on either network: about 3 % of the nodes in these 12 trials, and about 5 % over 200. The average hides a tail: at α = 0.2 about one random failure in ten still takes more than a tenth of either network. Attacking the most-loaded node is another matter. At α = 0.2 it takes 71 % of the scale-free network and 48 % of the homogeneous one; by α = 0.5 the homogeneous network has shrugged it off (4 %) while the scale-free network still loses half its nodes. That is **robust yet fragile**: robust to accidents, fragile to a well-aimed blow. Spare capacity of this kind protects a homogeneous network against both, and a scale-free one only against accidents. With no spare capacity at all the distinction disappears: everything cascades.""",
            ),
            (
                "code",
                """model = GridCascade(scale_free, tolerance=0.2)
sizes = model.cascade_sizes(60, attack="random", seed=9)

# Who causes the damage? Fail every node once, ordered by initial load (busiest first).
order = np.argsort(-model.initial_load)
size_by_rank = np.array([model.trigger(victim=int(n)) for n in order])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 3.9))
ax1.plot(sizes, "o", color="C0")
ax1.axhline(sizes.mean(), color="C3", ls="--", label=f"mean, {sizes.mean():.1f} nodes")
ax1.set_yscale("log"); ax1.set_ylim(0.7, 200)
ax1.set_xlabel("trial (one random failure each)"); ax1.set_ylabel("nodes lost (log scale)")
ax1.set_title("60 random failures"); ax1.legend()
ax2.plot(size_by_rank, "o", ms=4, color="C0")
ax2.set_yscale("log"); ax2.set_ylim(0.7, 200)
ax2.set_xlabel("failed node's rank by initial load (0 = busiest)")
ax2.set_ylabel("nodes lost (log scale)")
ax2.set_title("Every node failed once, same α = 0.2")
fig.suptitle("Scale-free network: which failures cascade?", y=1.02); fig.tight_layout()

print(f"Of 60 random failures, {int((sizes == 1).sum())} cost exactly one node; "
      f"the three largest caused {np.sort(sizes)[-3:].sum() / sizes.sum():.0%} of all the damage.")
print(f"Failing one of the ten busiest nodes costs {int(size_by_rank[:10].min())} to "
      f"{int(size_by_rank[:10].max())} nodes.")
print(f"Failing any of the 100 least busy nodes costs at most {int(size_by_rank[50:].max())}.")
print(f"{int((size_by_rank > 10).sum())} of the 150 nodes cause a cascade of more than 10 nodes when they fail.")""",
            ),
            (
                "md",
                """**Robust** here means "usually", and the right-hand plot shows why. Failing one of the ten busiest nodes costs at least 24 nodes. Failing any of the hundred least busy ones costs at most 7. A random failure picks a busy node only rarely, so most random failures are harmless, and the average is carried by the few that are not. That is the sense in which a hub-dominated network tolerates accidents: not every accident.""",
            ),
            (
                "md",
                """### The tolerance dial

You are the grid operator. Spare capacity costs money, so set α and see what losing the most-loaded node does. Red nodes have failed; grey ones are still working.""",
            ),
            (
                "code",
                """pos = nx.spring_layout(scale_free, seed=3)
_degree = dict(scale_free.degree())

def cascade_demo(tolerance=0.2):
    lost, alive = GridCascade(scale_free, tolerance=float(tolerance)).trigger(
        attack="hub", return_survivors=True)
    dead = [n for n in scale_free.nodes() if n not in alive]
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    nx.draw_networkx_edges(scale_free, pos, ax=ax, edge_color="#2c3448", width=0.4)
    for nodelist, color in ((list(alive), "#9aa5b1"), (dead, "#e63946")):
        nx.draw_networkx_nodes(scale_free, pos, ax=ax, nodelist=nodelist, node_color=color,
                               node_size=[10 + 3 * _degree[n] for n in nodelist], linewidths=0)
    ax.set_title(f"Most-loaded node attacked, α = {tolerance:.2f}: "
                 f"{lost} of {scale_free.number_of_nodes()} nodes lost")
    ax.axis("off")
    plt.show()

interact(cascade_demo, tolerance=widgets.FloatSlider(value=0.2, min=0.0, max=1.5, step=0.05));""",
            ),
            (
                "md",
                """### A toy version with an exact answer

The arithmetic hides in the re-routing, so here is a simpler rule that makes it visible. Let the load of a node be its degree, and let a failed node hand its load out equally to its surviving neighbours. A node of degree k that receives one unit now carries k + 1. That exceeds its capacity (1 + α)k exactly when **α < 1/k**. On a lattice where every node has 4 neighbours, the whole lattice should collapse below α = 0.25 and nothing at all should happen above it.""",
            ),
            (
                "code",
                """ring = watts_strogatz(120, k=4, p=0.0, seed=1)        # every node has exactly 4 neighbours
grid = np.linspace(0.10, 0.40, 31)
lost = [GridCascade(ring, tolerance=float(a), load="degree", redistribution="split").trigger(attack="hub")
        for a in grid]

fig, ax = plt.subplots(figsize=(8.5, 3.8))
ax.step(grid, np.array(lost) / 120, where="mid", color="C0")
ax.axvline(0.25, color="C3", ls="--", label="α = 1/k = 0.25")
ax.set_ylim(-0.05, 1.05)
ax.set_xlabel("spare capacity α"); ax.set_ylabel("share of nodes lost")
ax.set_title("Local rule on a 4-regular lattice: all or nothing"); ax.legend()
for a in (0.24, 0.25):
    n_lost = GridCascade(ring, tolerance=a, load="degree", redistribution="split").trigger(attack="hub")
    print(f"α = {a:.2f}: {n_lost} of 120 nodes lost")""",
            ),
            (
                "md",
                """The collapse comes exactly where the algebra says. This rule is only a toy. On this ring every node looks alike, so a random failure cascades exactly as an attack does, and the asymmetry of the real model is gone. (On an uneven network even this toy shows it: on the scale-free network above at α = 0.4, attacking the hub takes all 150 nodes, while more than half of random failures take only the node itself.) It is included because it shows what decides whether a cascade spreads: how much load arrives, relative to the slack that is left.""",
            ),
            (
                "md",
                """## Takeaways

- **Tipping is fast, but not silent.** The *mean* state drifts smoothly until the jump and looks unremarkable, but critical slowing down raises its variance and autocorrelation as the fold gets close.
- **Robust yet fragile.** Re-routed traffic and finite capacity turn one failure into a cascade. With 20 % spare capacity, a random failure costs about 3 % of the scale-free network and losing its most-loaded node costs 71 %.
- **Related models.** In sandpiles (07), epidemics (04) and arms races (12) the question is also whether a small shock dies out or grows.

**Next:** `14_evolution.ipynb`: selection.""",
            ),
        ]
    )
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}})
    path = NOTEBOOKS_DIR / "13_tipping_cascades.ipynb"
    nbf.write(nb, path)
    print("wrote", path)


def build_14() -> None:
    cells = _cells(
        [
            (
                "md",
                """# 14 · Evolution: Selection, the Third Engine

After interaction (**networks**) and nonlinearity (**chaos**) comes **selection**: entities vary, and some variants reproduce more than others. Three models:

1. **Replicator dynamics**: the well-mixed mathematics of selection: how PD → defection, Hawk-Dove → stable mixed aggression, Stag Hunt → whichever convention is already winning.
2. **NK landscapes**: rugged fitness landscapes (Kauffman & Levin 1987): why "survival of the fittest" often means "stuck on a local hill" once genes interact (epistasis).
3. **A genetic algorithm arena**: Axelrod's (1987) question: can selection rediscover cooperation in the Iterated Prisoner's Dilemma?""",
            ),
            (
                "code",
                """%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt

from complexity_lab import viz
from complexity_lab.evolution import (
    BENCHMARK_POOL, GAMES, GeneticAlgorithm, NKLandscape,
    ReplicatorDynamics, fixed_points, ipd_match, score_against_pool,
)""",
            ),
            (
                "md",
                """## 1 · Replicator dynamics: selection in one line

The share x of cooperators obeys $\\dot{x} = x(1-x)(f_C - f_D)$: grow if your type earns more than average. Flow diagrams on the strategy line for the three canonical games:""",
            ),
            (
                "code",
                """fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
for ax, name in zip(axes, ("prisoners_dilemma", "hawk_dove", "stag_hunt")):
    rd = ReplicatorDynamics(name)
    xs = np.linspace(0.001, 0.999, 21)
    dx = np.array([rd.dx(x) for x in xs])
    ax.quiver(xs, np.zeros_like(xs), dx, np.zeros_like(dx),
              dx, cmap="coolwarm", scale=2.2, width=0.006)
    for x_star, kind in fixed_points(name).items():
        ax.plot(x_star, 0, "o", ms=14,
                color="#2a9d8f" if kind == "stable" else "#e63946")
        ax.text(x_star, 0.35, f"x*={x_star:.2f}\\n{kind}", ha="center", fontsize=8)
    ax.set_title(name.replace("_", " "))
    ax.set_xlabel("share of strategy 0"); ax.set_yticks([-1, 0, 1])
    ax.set_ylim(-1, 1)
fig.suptitle("Selection flows: ● stable, ● unstable", y=1.06);""",
            ),
            (
                "code",
                """fig, ax = plt.subplots(figsize=(8.5, 4))
for name, color in (("prisoners_dilemma", "C3"), ("hawk_dove", "C0"), ("stag_hunt", "C2")):
    for x0, ls in ((0.2, "--"), (0.8, "-")):
        rd = ReplicatorDynamics(name)
        t, x = rd.trajectory(x0, t_max=25)
        ax.plot(t, x, ls, lw=1.8, color=color, alpha=0.8,
                label=f"{name} from {x0}" if ls == "-" else None)
ax.set_xlabel("time"); ax.set_ylabel("share of strategy 0")
ax.legend(fontsize=8, loc="center right")
ax.set_title("Trajectories: absorb, equilibrate, or flip on the basin boundary");""",
            ),
            (
                "md",
                """Three fates from one equation: **dominance** (PD: cooperation dies even though both sides would prefer CC over DD), **stable polymorphism** (Hawk-Dove: the hawk share settles at V/C, the prize over the cost of a fight, here 0.5, because hawks breed until fights get too common), and **bistability** (Stag Hunt: the interior point is a *knife edge*, and the starting share decides).

## 2 · NK landscapes: many peaks from interacting genes

Give each of N genes K interaction partners. K = 0: one smooth peak. Raise K and the landscape breaks up into local optima, and a greedy hill-climber, which tries every single mutation and keeps the best one, gets stranded:""",
            ),
            (
                "code",
                """fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
for ax, K in zip(axes, (0, 3, 11)):
    nk = NKLandscape(N=12, K=K, seed=3)
    # walk from all-zeros flipping one locus at a time
    g = np.zeros(12, np.int8)
    section = [nk.fitness(g)]
    for i in range(12):
        g[i] ^= 1
        section.append(nk.fitness(g))
    ax.plot(section, "o-", ms=4, color="C0")
    ax.set_title(f"K = {K}")
    ax.set_xlabel("genotype (one-bit steps from 000…0)")
    ax.set_ylabel("fitness")
fig.suptitle("Landscape cross-sections: Fuji → foothills → noise", y=1.05);""",
            ),
            (
                "code",
                """Ks = np.arange(0, 15)
acs = [NKLandscape(15, int(K), seed=4).autocorrelation(300) for K in Ks]

# every genotype of a 16-bit landscape can be enumerated
bits = ((np.arange(2 ** 16)[:, None] >> np.arange(16)) & 1).astype(np.int8)

nk = NKLandscape(16, 5, seed=5)
peaks, steps = zip(*[nk.greedy_walk() for _ in range(200)])
fits = [nk.fitness(p) for p in peaks]
all_fits = nk.fitness_population(bits)
global_peak = all_fits.max()
n_distinct = len(set(map(tuple, peaks)))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(Ks, acs, "o-", color="C3")
ax1.set_xlabel("epistasis K"); ax1.set_ylabel("genotype autocorrelation")
ax1.set_title("Ruggedness vs epistasis")

ax2.hist(fits, bins=20, color="C0")
ax2.axvline(global_peak, color="C3", ls="--", label=f"global peak {global_peak:.3f}")
ax2.set_xlabel("fitness of the peak a walk stopped on"); ax2.set_ylabel("walks")
ax2.set_title(f"200 hill-climbs on the K = 5 landscape: {n_distinct} different peaks")
ax2.legend()

print(f"K = 5: 200 walks stop on {n_distinct} different peaks; {sum(np.isclose(fits, global_peak))} of them "
      f"at the global peak ({global_peak:.3f}). The average walk stops at {np.mean(fits):.3f}, which is in the "
      f"top {(all_fits >= np.mean(fits)).mean():.1%} of all genotypes")
print("autocorrelation of neighbouring genotypes, K = 0 to 14:", " ".join(f"{a:.2f}" for a in acs))

print("\\n K | local optima | global peak | mean end of 200 walks | walks that reached the peak")
for K in (0, 2, 4, 8, 15):
    land = NKLandscape(16, K, seed=0)
    best_neighbour = np.full(len(bits), -1.0)
    for b in range(16):
        flipped = bits.copy()
        flipped[:, b] ^= 1
        best_neighbour = np.maximum(best_neighbour, land.fitness_population(flipped))
    own = land.fitness_population(bits)
    n_optima = int((own > best_neighbour).sum())
    ends = np.array([land.fitness(land.greedy_walk()[0]) for _ in range(200)])
    peak = own.max()
    print(f"{K:2d} | {n_optima:12d} |    {peak:.3f}    |         {ends.mean():.3f}          |"
          f" {np.isclose(ends, peak).mean():.0%}")""",
            ),
            (
                "md",
                """Read the table from top to bottom. At K = 0 there is one optimum and every walk finds it. By K = 4 there are 175 local optima and 4 % of the walks reach the global peak. At K = 15 there are 3,884 optima, one genotype in seventeen, and no walk out of 200 reaches the top. The peaks the walks do reach get poorer as K grows: the average stopping place falls from 0.756 at K = 2 to 0.654 at K = 15, while the global peak stays near 0.79. In the right-hand panel (K = 5) the 200 walks stop on 108 different peaks and only 4 of them reach the global peak.

This is Kauffman's (1993) "complexity catastrophe". The more richly the genes interact, the more rugged the landscape, and the more readily hill-climbing settles for a mediocre peak. Note that the walks are still doing well by the standard of the whole landscape: the average stopping place at K = 5 is in the top 0.2 % of all genotypes. It is only the best peak that they miss.""",
            ),
            (
                "md",
                """### The epistasis dial

Drag K and watch the autocorrelation curve collapse: the smoother the landscape, the more predictable evolution; the rougher, the more history (which valley you start in) dominates outcome.""",
            ),
            (
                "code",
                """from ipywidgets import interact
import ipywidgets as widgets

def nk_demo(K=2):
    nk = NKLandscape(14, int(K), seed=3)
    g = np.zeros(14, np.int8)
    section = [nk.fitness(g)]
    for i in range(14):
        g[i] ^= 1
        section.append(nk.fitness(g))
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(section, "o-", ms=4, color="C0")
    ax.set_ylim(0.2, 0.9)
    ax.set_xlabel("one-bit steps from 000…0"); ax.set_ylabel("fitness")
    ac = nk.autocorrelation(200)
    ax.set_title(f"K = {K}: autocorrelation {ac:.2f} "
                 f"({'smooth' if ac > 0.7 else 'rugged' if ac > 0.25 else 'random'})")
    plt.show()

interact(nk_demo, K=widgets.IntSlider(value=2, min=0, max=13));""",
            ),
            (
                "md",
                """## 3 · The arena: evolving IPD strategies

A genetic algorithm breeds 5-bit memory-1 strategies: an opening move and a response to each of the four outcomes of the previous round. Fitness is the score against a **fixed benchmark ecology** of five strategies. First, how those five fare against each other, since everything below follows from this table:""",
            ),
            (
                "code",
                """name = lambda s: "".join("C" if b else "D" for b in s)      # a strategy as text

pool_names = list(BENCHMARK_POOL)
print("points per round for the row strategy against the column strategy")
print(f"{'':16s}" + "".join(f"{n:>16s}" for n in pool_names) + f"{'pool mean':>11s}")
for a in pool_names:
    row = [ipd_match(BENCHMARK_POOL[a], BENCHMARK_POOL[b], rounds=100)[0] / 100 for b in pool_names]
    print(f"{a:16s}" + "".join(f"{v:16.2f}" for v in row) + f"{np.mean(row):11.2f}")

every = ((np.arange(32)[:, None] >> np.arange(4, -1, -1)) & 1).astype(np.int8)   # all 32 memory-1 strategies
pool_scores = np.array([score_against_pool(s) for s in every])
k = int(pool_scores.argmax())
print(f"\\nbest of all 32 strategies against the pool: {name(every[k])}, {pool_scores[k]:.2f} points per round")
print(f"average over all 32: {pool_scores.mean():.2f}")""",
            ),
            (
                "md",
                """Read the table by rows. All-D earns 5 from All-C but about 1 from everyone else, and averages 1.82. Tit-for-Tat earns 3 from All-C, Grudger and itself, 0.99 from All-D, and 2.50 from Suspicious-TFT, with whom it alternates sucker and temptation. That comes to 2.50, the best of the five. The pool is built to pay reciprocators more than exploiters.

Tit-for-Tat is also the best of all 32 memory-1 strategies against this pool. They average 2.01.""",
            ),
            (
                "code",
                """def pool_fitness(pop):
    return np.array([score_against_pool(s) for s in pop])

ga = GeneticAlgorithm(5, pool_fitness, pop_size=30, mutation=0.02, seed=11)
hist = ga.run(60)
champion, fit = ga.best()

rng = np.random.default_rng(0)
baseline = np.mean([score_against_pool(s) for s in (rng.random((200, 5)) < 0.5).astype(np.uint8)])
tft_score = score_against_pool(BENCHMARK_POOL["tit_for_tat"])
print(f"random strategies: {baseline:.2f}   Tit-for-Tat: {tft_score:.2f}")
print(f"generation 1: best {hist[0, 0]:.2f}, mean {hist[0, 1]:.2f}   "
      f"generation 60: best {hist[-1, 0]:.2f}, mean {hist[-1, 1]:.2f}   "
      f"lowest mean on the way: {hist[:, 1].min():.2f}")
print(f"champion {name(champion)} (opening move, then the response to CC, CD, DC, DD); "
      f"{int(np.all(ga.pop == champion, axis=1).sum())} of the 30 genomes are the champion")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.2))
ax1.plot(hist[:, 0], label="best", color="C2")
ax1.plot(hist[:, 1], label="mean", color="C0")
ax1.axhline(baseline, color="grey", ls=":", label=f"random strategies ({baseline:.2f})")
ax1.axhline(tft_score, color="C3", ls="--", label="Tit-for-Tat itself")
ax1.set_xlabel("generation"); ax1.set_ylabel("score against the pool")
ax1.legend(fontsize=8, loc="lower right"); ax1.set_title("Blind selection climbs toward reciprocation")

labels = ["start", "vs CC", "vs CD", "vs DC", "vs DD"]
ax2.imshow(champion.reshape(1, -1), cmap="Greys", vmin=0, vmax=1, aspect=0.4)
ax2.set_xticks(range(5), labels)
ax2.set_yticks([])
for i, bit in enumerate(champion):
    ax2.text(i, 0, "C" if bit else "D", ha="center", va="center",
             color="w" if bit else "k", fontsize=13, fontweight="bold")
ax2.set_title(f"champion strategy (score {fit:.2f})");""",
            ),
            (
                "md",
                """With no notion of what cooperation is, selection finds it at once and then tightens it. The best genome in the first random generation already scores 2.40. The population mean rises from 2.02 to 2.43, not smoothly: it falls back in 29 of the 59 steps, by 0.07 at most, and never below where it started. After sixty generations 27 of the 30 genomes are Tit-for-Tat, the champion of the whole space at 2.50. Random strategies average 1.97.""",
            ),
            (
                "md",
                """### The control: no fixed pool

The same algorithm with fitness taken from a pure round-robin. Each genome is scored only against the other 29, so what pays changes as the population changes, and no reciprocator is guaranteed to be in the room.""",
            ),
            (
                "code",
                """def round_robin_fitness(pop):
    scores = np.zeros(pop.shape[0])
    for i in range(pop.shape[0]):
        for j in range(i + 1, pop.shape[0]):
            s_i, s_j = ipd_match(pop[i], pop[j], rounds=60)
            scores[i] += s_i
            scores[j] += s_j
    return scores

per_round, common = [], []
for seed in range(12):
    ga_rr = GeneticAlgorithm(5, round_robin_fitness, pop_size=30, mutation=0.02, seed=seed)
    hist_rr = ga_rr.run(120)
    per_round.append(hist_rr[:, 1] / 29 / 60)   # mean points per round against one opponent
    genomes = [name(s) for s in ga_rr.pop]
    common.append(max(set(genomes), key=genomes.count))
per_round = np.array(per_round)
down = per_round < 2.0
falls = down.argmax(axis=1)                                      # first generation under 2 points a round
climbs = np.array([-1 if d[f:].all() else f + np.argmin(d[f:]) for f, d in zip(falls, down)])   # first generation back at 2 or more

again = []
for c, d in zip(climbs, down):
    later = np.flatnonzero(np.diff(d[c:].astype(int)) == 1)     # a return to defection after the escape
    again.append(c + int(later[0]) + 1 if later.size else -1)

print("seed | falls at | climbs out | falls again | lowest | generation 120 | at 2.9 or better")
for seed, f, c, a, row in zip(range(12), falls, climbs, again, per_round):
    print(f"{seed:4d} | {f:8d} | {c:10d} | {a:11d} | {row.min():6.2f} | {row[-1]:14.2f} | {int((row >= 2.9).sum()):14d}")
print("most common genome at the end:", ", ".join(f"{seed}: {g}" for seed, g in enumerate(common)))

fig, ax = plt.subplots(figsize=(8.5, 4))
for row in per_round:
    ax.plot(row, color="C0", alpha=0.8)
ax.axhline(2.25, color="grey", ls=":", label="random play against random play (2.25)")
ax.axhline(3.0, color="C2", ls="--", label="mutual cooperation (3.0)")
ax.axhline(1.0, color="k", ls="--", lw=1, label="mutual defection (1.0)")
ax.set_xlabel("generation"); ax.set_ylabel("points per round")
ax.legend(fontsize=8, loc="center right")
ax.set_title("Round-robin, 12 random starting populations: all fall into defection, all climb out");""",
            ),
            (
                "md",
                """Twelve random starting populations, 120 generations each. Every one of them falls into defection at its first or second generation, to between 1.00 and 1.52 points a round. All twelve climb out. Nine are out by generation 36. The three slowest, seeds 5, 10 and 0, take 41, 51 and 61 generations.

Once out, a population mostly holds on to cooperation. Nine of the twelve spend from 70 to 97 of the 120 generations at 2.9 points a round or better, and the three slowest to recover manage 44, 35 and 42. There are two relapses. Seed 5 fell back at generation 51 and recovered. Seed 9 was out by generation 3, fell back at generation 112, and is still down at 120.

Twelve runs are a small sample. Of 400 starting populations, 385 fall into defection within the 120 generations. Of those, 293 are out by generation 36, 22 never get out in time, and 52 get out and relapse. Given 400 generations, those 22 all escape too.

So a pure round-robin seldom stays in defection, and it does not settle straight into cooperation either. Reciprocators have to find each other in a crowd of defectors, and that takes luck and time. In six of the twelve the most common genome at the end is Tit-for-Tat itself. Against the fixed pool the same algorithm never fell below its starting score.""",
            ),
            (
                "md",
                """### The evolution dials

The dial below changes two things about the pool arena: the mutation rate, across a thousandfold range, and the size of the tournaments that pick parents. Both were left at their defaults in the figures above.""",
            ),
            (
                "code",
                """def ga_demo(mutation=0.02, tournament=3):
    ga = GeneticAlgorithm(5, pool_fitness, pop_size=30,
                          mutation=float(mutation), tournament_k=int(tournament), seed=11)
    h = ga.run(50)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.plot(h[:, 0], color="C2", label="best")
    ax.plot(h[:, 1], color="C0", label="mean")
    ax.axhline(tft_score, color="C3", ls="--", lw=1)
    ax.set_ylim(0.8, 3.2)
    ax.set_xlabel("generation"); ax.set_ylabel("score against the pool")
    ax.legend(fontsize=8)
    ax.set_title(f"mutation {mutation:.3f}, tournament k={tournament}")
    plt.show()

interact(ga_demo,
         mutation=widgets.FloatLogSlider(value=0.02, min=-3, max=-0.3, base=10, step=0.1),
         tournament=widgets.IntSlider(value=3, min=2, max=8));""",
            ),
            (
                "md",
                """## Takeaways

- **Selection optimizes *relative* fitness.** In the one-shot Prisoner's Dilemma defection wins because nothing beats it. Repeat the game and give strategies a memory and the ranking changes: reciprocators earn 3 a round among themselves and hold defectors to 1. Blind selection finds that without knowing what cooperation is. Getting there is the hard part. In the round-robin above all twelve populations first fell into defection, and in the well-mixed replicator dynamics cooperators never get out.
- **Landscapes decide adaptability.** With epistasis, hill-climbing finds *a* peak, rarely *the* peak. At K = 4, 4 % of 200 walks reach the global peak; at K = 15 none do, and the peaks they stop on get poorer as K grows. This is Kauffman's (1993) "complexity catastrophe".
- **Three ingredients.** Every model in this lab uses interaction (04, 12), nonlinearity (02, 05), selection (here), or a mixture of them.

**Next:** `15_scaling.ipynb`: power laws, Zipf's law, and how to tell a real one from a curve.""",
            ),
        ]
    )
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}})
    path = NOTEBOOKS_DIR / "14_evolution.ipynb"
    nbf.write(nb, path)
    print("wrote", path)


def build_15() -> None:
    cells = _cells(
        [
            (
                "md",
                """# 15 · Scaling Laws: Power Laws, Zipf's Law, and How Not to Fool Yourself

City sizes, word frequencies, firm sizes, earthquake energies: many quantities studied in complexity science have no typical size. Their distributions follow power laws, and one of them is famous enough to have a name, **Zipf's law**.

This notebook is careful about evidence on purpose. **It bundles no measurements.** An earlier version carried tables of city sizes, metabolic rates and city incomes that had been typed from memory or generated from the very laws they were meant to illustrate. Fitting them showed nothing, so they were removed. What is here instead:

1. **Yule–Simon**, a model with one rule that produces Zipf's law, checked against its own mathematical prediction.
2. **A toolkit for fitting power laws**, with the usual ways a fit misleads demonstrated on data whose answer is known.
3. **What the published literature reports** for Kleiber's law and urban scaling, and how to test such claims on data you supply.""",
            ),
            (
                "code",
                """%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt
from ipywidgets import interact, widgets
from matplotlib.ticker import NullFormatter

from complexity_lab.scaling import (
    ccdf_exponent, load_csv, power_law_fit, yule_simon, yule_tail_exponent, zipf_exponent,
)""",
            ),
            (
                "md",
                """## 1 · Yule–Simon: one rule, and Zipf's law falls out

Simon (1955) proposed a way to grow a set of groups. Start with one member in one group. Each new member either founds a new group, with probability `p_new`, or joins an existing group chosen with probability proportional to its size. That second clause is "rich get richer", the same rule that produces hubs in the Barabási–Albert networks of notebook 04.

The model can be solved. In the tail, the number of groups of size at least *s* falls off as a power of *s*, and the exponent is `1/(1 − p_new)`. Equivalently, group size falls with rank as a power whose exponent tends to `1 − p_new`. (On log–log axes both lines slope down, so the slopes are minus these numbers.) Zipf's law is the case where that exponent is 1, the limit `p_new → 0`: a trickle of new groups on top of overwhelming rich-get-richer.""",
            ),
            (
                "code",
                """def pooled_sizes(p_new, runs=20, n_items=20_000):
    \"\"\"Several Yule-Simon runs pooled, so the tail has enough groups to fit.\"\"\"
    return np.concatenate([yule_simon(n_items, p_new=p_new, seed=s) for s in range(runs)])

print(f"{'p_new':>5} | {'survival exponent':>17} {'predicted':>9} | {'rank-size slope':>15} {'predicted':>9}")
for p_new in (0.05, 0.1, 0.2, 0.5):
    sizes = pooled_sizes(p_new)
    a, r2 = ccdf_exponent(sizes, 10, 300)
    slope, _ = zipf_exponent(sizes)
    print(f"{p_new:5.2f} | {a:17.3f} {yule_tail_exponent(p_new):9.3f} | {slope:15.3f} {1 - p_new:9.2f}")

sizes = yule_simon(20_000, p_new=0.2, seed=0)
ranks = np.arange(1, len(sizes) + 1)
pooled = pooled_sizes(0.2)
xs = np.logspace(0.8, 3.3, 60)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.4))
ax1.loglog(ranks, sizes, ".", ms=3, color="C0", label="one run, p$_{new}$ = 0.2")
ax1.loglog(ranks, sizes[0] * ranks ** -0.8, "--", color="C3", label="slope −(1 − p$_{new}$) = −0.8")
ax1.set_xlabel("rank"); ax1.set_ylabel("group size"); ax1.legend()
ax1.set_title("Rank–size plot")
ax2.loglog(xs, np.array([(pooled >= x).mean() for x in xs]), ".", ms=4, color="C0",
           label="20 runs pooled")
ax2.loglog(xs, (pooled >= 10).mean() * (xs / 10) ** -1.25, "--", color="C3",
           label="slope −1/(1 − p$_{new}$) = −1.25")
ax2.set_xlabel("group size s"); ax2.set_ylabel("share of groups with size ≥ s"); ax2.legend()
ax2.set_title("Survival function")
fig.suptitle("Yule–Simon: simulation against its analytic tail law", y=1.02); fig.tight_layout();""",
            ),
            (
                "md",
                """Two things to read in the table. The survival-function exponent tracks its prediction to within about 10 %; it comes out a little shallow, which is an effect of the size: with 200,000 members a run instead of 20,000 it lands within about 1 % for p_new up to 0.2, and 4 % low at 0.5. The rank–size slope is consistently about 0.1 too steep. That is a property of the naive regression, not of the model, and it is why the lab fits the survival function.""",
            ),
            (
                "code",
                """for p_new in (0.02, 0.05, 0.2):
    shares = [yule_simon(20_000, p_new=p_new, seed=s)[0] / 20_000 for s in range(12)]
    print(f"p_new = {p_new:.2f}: the largest group holds {np.mean(shares):.0%} of the members "
          f"(from {min(shares):.0%} to {max(shares):.0%} over 12 runs)")""",
            ),
            (
                "md",
                """One caution before reading the limit `p_new → 0` as "winner takes all". The group that exists at the start has a head start on everyone, and when few new groups are founded it keeps it: at `p_new = 0.02` it holds about four fifths of all the members. That is a feature of a finite, growing population, and it varies a lot from run to run. It is not what Zipf's law is about, which is the tail of many groups.""",
            ),
            (
                "md",
                """### The innovation dial

`p_new` is the rate at which new groups appear: new words, new firms, new towns. Drag it and watch both slopes follow the predictions `−(1 − p_new)` and `−1/(1 − p_new)`.""",
            ),
            (
                "code",
                """def yule_demo(p_new=0.2):
    sizes = yule_simon(20_000, p_new=p_new, seed=1)
    pooled = pooled_sizes(p_new, runs=10)
    a, _ = ccdf_exponent(pooled, 10, 300)
    ranks = np.arange(1, len(sizes) + 1)
    xs = np.logspace(0.8, 3.3, 50)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.loglog(ranks, sizes, ".", ms=3, color="C0")
    ax1.loglog(ranks, sizes[0] * ranks ** -(1 - p_new), "--", color="C3",
               label=f"slope −(1 − p$_{{new}}$) = −{1 - p_new:.2f}")
    ax1.set_title(f"Rank–size, largest group {sizes[0] / 20_000:.0%} of members"); ax1.legend()
    ax2.loglog(xs, np.array([(pooled >= x).mean() for x in xs]), ".", ms=4, color="C0",
               label=f"measured exponent {a:.2f}")
    ax2.loglog(xs, (pooled >= 10).mean() * (xs / 10) ** -yule_tail_exponent(p_new), "--", color="C3",
               label=f"predicted −{yule_tail_exponent(p_new):.2f}")
    ax2.set_title("Survival function, 10 runs pooled"); ax2.legend()
    fig.suptitle(f"p$_{{new}}$ = {p_new:.2f}", y=1.02); fig.tight_layout()
    plt.show()

interact(yule_demo, p_new=widgets.FloatLogSlider(value=0.2, base=10, min=-2, max=-0.3, step=0.05));""",
            ),
            (
                "md",
                """## 2 · Fitting a power law without fooling yourself

Two tools do the work. `power_law_fit(x, y)` fits `y = A·x^β` to paired data by least squares on log axes. `ccdf_exponent(values, lo, hi)` fits the exponent *a* in P(X ≥ x) ∝ x^(−a) over a window from `lo` to `hi`. The window is not a detail. Below it sit small values that follow their own corrections; above it, the sample runs out and the tail is a handful of points.

Everything below is fitted to data with a known answer: a distribution built to have exponent exactly 1.5, and a lognormal that is not a power law at all.""",
            ),
            (
                "code",
                """rng = np.random.default_rng(0)
power_law = rng.pareto(1.5, 100_000) + 1          # built so that P(X >= x) ~ x^-1.5
small_sample = power_law[:1000]                   # the same distribution, far fewer points
lognormal = np.exp(rng.normal(1.0, 1.0, 100_000))  # a different animal

def local_exponent(sample, centre):
    \"\"\"Exponent fitted in a window running from centre/1.5 to centre*1.5.\"\"\"
    if (sample >= centre * 1.5).sum() < 8:
        return np.nan                      # too few points in the window to fit
    return ccdf_exponent(sample, centre / 1.5, centre * 1.5)[0]

centres = np.logspace(0.5, 3, 40)
fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
for ax, sample, label in zip(axes, (power_law, small_sample, lognormal),
                             ("power law, 100,000 samples", "power law, 1,000 samples",
                              "lognormal, 100,000 samples")):
    ax.semilogx(centres, [local_exponent(sample, c) for c in centres], "o-", ms=3.5, color="C0")
    ax.axhline(1.5, color="C3", ls="--", label="true exponent of the power law: 1.5")
    ax.set_ylim(0, 4); ax.set_title(label)
    ax.set_xticks([2, 5, 10, 20, 50, 100, 200])
    ax.set_xticklabels(["2", "5", "10", "20", "50", "100", "200"])
    ax.xaxis.set_minor_formatter(NullFormatter())      # plain tick labels instead of 3×10⁰
    ax.set_xlabel("centre of the fitting window"); ax.legend(fontsize=8, loc="upper left")
axes[0].set_ylabel("exponent fitted in the window")
fig.suptitle("The same exponent in every window means a power law; a drifting one does not", y=1.03)
fig.tight_layout()

print("true exponent of the power law: 1.5")
print(f"{'window':>11} | {'100,000 samples':>16} | {'1,000 samples':>16} | {'lognormal':>16}")
for lo, hi in ((5, 15), (15, 50), (50, 500)):
    fits = [ccdf_exponent(s, lo, hi) for s in (power_law, small_sample, lognormal)]
    print(f"[{lo:>4g}, {hi:<4g}] | " + " | ".join(f"{a:6.2f}  (r² {r2:.2f})" for a, r2 in fits))""",
            ),
            (
                "md",
                """**A real power law gives the same exponent whatever the window.** On the left the line is flat. Anywhere between x = 2 and x = 300 the window returns a value between 1.3 and 1.7, with no trend, and the three fixed windows in the table agree to within 0.06.

**A short tail tells you nothing.** In the middle, 1,000 samples of the very same distribution. The line stops at x ≈ 16, because beyond that the window holds too few points to fit, and within its range it swings between 1.1 and 1.9. In the table the three windows give 1.81, 0.92 and 0.54, for a distribution whose exponent is 1.5.

**The lognormal is the classic impostor.** On the right the fitted exponent climbs steadily, from about 0.9 to more than 3 as the window moves into the tail. Any one window of it is nearly straight on log-log axes, which is why it is so often mistaken for a power law. So the question is not "does it look like a straight line?" but "does the exponent survive a change of window?" For a serious treatment see Clauset, Shalizi and Newman (2009).""",
            ),
            (
                "md",
                """## 3 · What the literature reports, and testing it yourself

The numbers in this section are quoted from the papers. Nothing in this notebook reproduces them.

**Kleiber's law.** In 1932 Max Kleiber plotted the basal metabolic rate of mammals against body mass and found a straight line on log axes with a slope close to 3/4. A mammal that is 100 times heavier burns only about 32 times more energy, not 100. A handy form of the rule is `70 · M^0.75` kilocalories per day for a mass *M* in kilograms. West, Brown and Enquist (1997) argued that the 3/4 follows from the geometry of the networks that carry nutrients to cells.

**Zipf's law.** George Zipf (1949) described the rank–size rule for word frequencies. Simon's model, simulated above, is the standard explanation of how such a distribution arises.

**Urban scaling.** Bettencourt and colleagues (2007) measured how various quantities grow with the population of cities in the US, Germany, China and the EU. Wealth and invention grow faster than population: total wages with an exponent of 1.12 and new patents with 1.27 (US), GDP with 1.13 in Germany, 1.15 in China and 1.26 in the EU. Infrastructure grows more slowly: 0.77 for petrol stations (US) and 0.83 for road surface (Germany). Bigger cities produce more per resident and need less per resident.""",
            ),
            (
                "code",
                """# To test a scaling law on real measurements, put a CSV next to this notebook
# and read two numeric columns from it:
#
#     x, y = load_csv("mammals.csv", x_col="mass_kg", y_col="bmr_watts")
#     A, beta, r2 = power_law_fit(x, y)
#
# An exponent near 0.75 would agree with Kleiber's law. A high r² on its own
# is not agreement: see the lognormal above.

# Kleiber's rule as a calculator.
for name, mass_kg in (("mouse", 0.02), ("cat", 4), ("human", 70), ("elephant", 4000)):
    kcal_per_day = 70 * mass_kg ** 0.75
    print(f"{name:8s} {mass_kg:8g} kg  →  {kcal_per_day:7.0f} kcal/day = {kcal_per_day * 4184 / 86400:6.1f} W")
print(f"100 times the mass costs only {100 ** 0.75:.1f} times the energy.")""",
            ),
            (
                "md",
                """## Takeaways

- **A power law is a hypothesis, not a finding.** With enough data, the exponent has to stay put when the fitting window moves. If it drifts, you have fitted a curve.
- **Short tails mislead.** An exponent fitted to a handful of large observations can be wrong by half or more.
- **Prefer a model to a curve.** Simon's rule predicts both the shape and the exponent of the distribution, and the simulation matches it.
- **Bring your own data.** This lab ships none on purpose, so that nothing here can be mistaken for a measurement.

**Next:** `16_renormalization.ipynb`, which asks why such exponents are the same in systems that share nothing else.""",
            ),
        ]
    )
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}})
    path = NOTEBOOKS_DIR / "15_scaling.ipynb"
    nbf.write(nb, path)
    print("wrote", path)


def build_16() -> None:
    cells = _cells(
        [
            (
                "md",
                """# 16 · Renormalization: What "the Same at Every Scale" Means

Notebook 06 measured Feigenbaum's constant in the logistic map and the cluster-size exponent of percolation. Each is a number that belongs to a whole class of systems rather than to the one that produced it. The idea that accounts for such universality is the **renormalization group** (Kadanoff 1966; Wilson 1971): look at a system from farther away, by averaging over blocks, and ask whether it still looks like itself.

- Far from a critical point, zooming out makes a system look trivial: perfectly ordered, or perfectly disordered.
- At a critical point it keeps its structure at every magnification.

This notebook studies the cleanest example, the two-dimensional Ising magnet, and keeps to claims that can be checked against exact mathematics. Two cautions run through it. Block averaging by majority vote is only a cartoon of real renormalization. And near the critical point a simulation needs far longer to settle than anywhere else.""",
            ),
            (
                "code",
                """%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt
from ipywidgets import interact, widgets
from matplotlib.ticker import NullFormatter

from complexity_lab.renormalization import (
    IsingModel, T_c, coarsen, exact_finite_lattice, finite_size_magnetization,
    magnetization_correlation_time, onsager_magnetization, rg_flow,
)

print(f"T_c = 2 / ln(1 + sqrt(2)) = {T_c:.4f}   (in units of J / k_B)")""",
            ),
            (
                "md",
                """## 1 · The Ising model, against exact results

Spins of ±1 sit on a square lattice. Neighbouring spins lower the energy when they agree, and temperature jiggles them. The rule used here is single-spin Metropolis (Metropolis et al. 1953): flip a spin if that lowers the energy, otherwise with probability e^(−ΔE/T).

This model is solved. Onsager (1944) found the critical temperature, T_c = 2/ln(1 + √2) ≈ 2.269, and the spontaneous magnetization is also known exactly (Yang 1952):

$$m(T) = \\left[1 - \\sinh^{-4}(2/T)\\right]^{1/8} \\quad\\text{for } T < T_c$$

and zero above it. So the simulation can be checked against it.""",
            ),
            (
                "code",
                """def equilibrated(T, L=128, sweeps=1500, seed=0):
    \"\"\"A lattice in equilibrium at temperature T (ordered start below T_c).\"\"\"
    model = IsingModel(L, T=T, seed=seed, init="up" if T < T_c else "random")
    model.run(sweeps)
    return model

fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8))
for ax, T, label in zip(axes, (1.5, T_c, 4.0), ("cold: T = 1.5", "critical: T = T$_c$", "hot: T = 4.0")):
    model = equilibrated(T)
    ax.imshow(model.spins, cmap="gray", vmin=-1, vmax=1, interpolation="nearest")
    ax.set_title(f"{label}\\n|m| = {abs(model.magnetization()):.2f}")
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("Snapshots of a 128 × 128 lattice", y=1.02); fig.tight_layout()""",
            ),
            (
                "code",
                """temperatures = np.round(np.arange(1.2, 2.21, 0.2), 2)      # all below T_c
measured = [equilibrated(float(T), L=96).time_averaged_magnetization(20, 20) for T in temperatures]

Ts = np.linspace(1.0, T_c, 200)
fig, ax = plt.subplots(figsize=(8, 4.4))
ax.plot(Ts, [onsager_magnetization(T) for T in Ts], color="C3", lw=2, label="exact (Onsager 1944, Yang 1952)")
ax.plot(temperatures, measured, "o", ms=8, color="C0", label="simulation, 96 × 96 lattice")
ax.axvline(T_c, color="grey", ls=":", lw=1)
ax.set_xlabel("temperature T"); ax.set_ylabel("magnetization |m|"); ax.set_ylim(0, 1.05)
ax.legend(); ax.set_title("Spontaneous magnetization")

print("   T   simulation   exact   difference")
for T, m in zip(temperatures, measured):
    exact = onsager_magnetization(float(T))
    print(f" {T:4.1f}   {m:9.3f}  {exact:6.3f}   {m - exact:+.3f}")""",
            ),
            (
                "md",
                """**A check at the critical point itself.** Right at T_c there is no simple formula for a finite lattice, but on a 4 × 4 lattice the true answer can be computed by adding up all 65,536 spin configurations. That tests the simulation exactly where equilibration is hardest.""",
            ),
            (
                "code",
                """L = 4
exact = exact_finite_lattice(L, T_c)
model = IsingModel(L, T_c, seed=1)
model.run(20_000)
simulated = model.time_averaged_magnetization(400, 50)

print(f"exact, summing all {2 ** (L * L):,} configurations:  <|m|> = {exact['m']:.4f}")
print(f"simulation, 40,000 sweeps:                  <|m|> = {simulated:.4f}")
print(f"difference: {100 * abs(simulated - exact['m']) / exact['m']:.1f} %")""",
            ),
            (
                "md",
                """They agree to within 0.003 at every temperature tried, the last of which lies within 0.1 of T_c. On the 4 × 4 lattice at T_c the simulation lands within 1 % of the exact answer. So the sampling rule is right, including at the critical point. The difficulty there is only in averaging long enough, and that is the subject of the next section.""",
            ),
            (
                "md",
                """## 2 · Critical slowing down

Why stop at small lattices? Because at T_c the simulation takes longer and longer to forget where it started as the lattice grows. The measure is the **autocorrelation time** of the magnetization: roughly, how many sweeps pass before |m| has lost memory of its value. Away from T_c it stays small at every size. At T_c it climbs steeply.""",
            ),
            (
                "code",
                """sizes = (4, 8, 16, 32)
correlation = {}
for T, label in ((T_c, "at Tc"), (3.0, "T = 3.0"), (1.5, "T = 1.5")):
    correlation[label] = [magnetization_correlation_time(L, T, sweeps=50_000) for L in sizes]

fig, ax = plt.subplots(figsize=(7.5, 4.6))
for (label, taus), color in zip(correlation.items(), ("C3", "C0", "C2")):
    ax.loglog(sizes, taus, "o-", color=color, label=label)
ax.set_xticks(sizes); ax.set_xticklabels(sizes)
ax.xaxis.set_minor_formatter(NullFormatter())      # plain tick labels instead of 3×10¹
ax.set_xlabel("lattice size L"); ax.set_ylabel("sweeps until |m| forgets its value")
ax.legend(); ax.set_title("Autocorrelation time of the magnetization")

labels = list(correlation)
print(f"{'L':>3} | " + " | ".join(f"{label:>10}" for label in labels))
for i, L in enumerate(sizes):
    print(f"{L:3d} | " + " | ".join(f"{correlation[label][i]:10.1f}" for label in labels))
growth = correlation[labels[0]][-1] / correlation[labels[0]][-2]
print(f"\\nAt Tc the time grows {growth:.1f}× from L = 16 to L = 32, "
      f"as a power L^z with z ≈ {np.log2(growth):.1f}.")""",
            ),
            (
                "md",
                """Extrapolate that growth and a 256 × 256 lattice needs thousands of sweeps per independent sample. This is why the lab measures at T_c only on small lattices, and why researchers use cluster algorithms for the Ising model.

## 3 · Scale invariance, measured

At T_c the magnetization of an infinite lattice is exactly 0: the formula above falls to zero there, steeply, as (T_c − T)^(1/8). A finite lattice at T_c is never quite at zero, and that is useful: how its magnetization shrinks with its size is a power law. At a critical point quantities follow power laws of the length. For the magnetization the prediction is

$$m(L) \\propto L^{-1/8}$$

with an exponent, 1/8, that is exact. Below T_c there is no such power: the magnetization settles at a value that does not depend on the size (the run below checks T = 2.0). Above T_c it shrinks toward the infinite lattice's 0 as the lattice grows.

How long is long enough? The test used below is to run each lattice twice, once from aligned spins and once from random spins. If the two averages agree, the lattice has forgotten how it started. If they differ by more than single runs from the same start do, the run was too short.""",
            ),
            (
                "code",
                """sizes = (16, 32, 64)
# discarded sweeps and number of seeds per lattice size
runs = {16: (10_000, 3), 32: (30_000, 3), 64: (30_000, 2)}

def single_runs(L, init):
    sweeps, seeds = runs[L]
    out = []
    for seed in range(seeds):
        model = IsingModel(L, T_c, seed=seed, init=init)
        model.run(sweeps)                                 # discarded
        out.append(model.time_averaged_magnetization(100, every=30))
    return out

aligned_runs = [single_runs(L, "up") for L in sizes]      # start fully aligned
random_runs = [single_runs(L, "random") for L in sizes]   # start from random spins
ordered = [np.mean(r) for r in aligned_runs]
random_start = [np.mean(r) for r in random_runs]
away = [finite_size_magnetization(L, 2.0, sweeps=600, seeds=2, n_samples=10, every=20) for L in sizes]

fig, ax = plt.subplots(figsize=(7.5, 4.8))
L = np.array(sizes)
ax.loglog(L, L ** -0.125, "--", color="C3", label="power law, exponent 1/8")
ax.loglog(L, ordered, "o-", color="C0", label="at T$_c$, aligned start")
ax.loglog(L, random_start, "o--", color="C1", label="at T$_c$, random start")
ax.loglog(L, away, "s-", color="C2", label="at T = 2.0")
ax.set_xticks(sizes); ax.set_xticklabels(sizes)
ax.xaxis.set_minor_formatter(NullFormatter())      # plain tick labels instead of 3×10¹
ax.set_xlabel("lattice size L"); ax.set_ylabel("time- and seed-averaged <|m|>")
ax.legend(); ax.set_title("Magnetization against lattice size")

print("  L | at T_c: aligned   random | power law | at T = 2.0 | the two starts differ by")
for size, a, b, off in zip(sizes, ordered, random_start, away):
    print(f" {size:3d} |       {a:.3f}    {b:.3f} |    {size ** -0.125:.3f} |     {off:.3f} | {100 * abs(a - b) / a:4.0f} %")
print("\\nThe single runs at L = 64:  aligned", *(f"{m:.3f}" for m in aligned_runs[-1]),
      "  random", *(f"{m:.3f}" for m in random_runs[-1]))""",
            ),
            (
                "md",
                """At L = 16 and L = 32 the two starts land within a few percent of each other and within about 2 % of the prediction. At L = 64 they differ by 8 %, which looks like a run that is too short. It is not. The last line shows why: the single runs from a random start are 0.541 and 0.658, further apart than the two averages. Two seeds are too few to compare anything. With 24 seeds of each start (a slow test repeats them) the averages are 0.591 ± 0.010 aligned and 0.584 ± 0.015 random (one standard error), which agree with each other and with the prediction, 0.595. The 30,000 discarded sweeps were plenty: the magnetization at this size forgets its value in about 160.

So this supports the finite-size power law in its magnitudes and in its trend. It does **not** measure the exponent 1/8. With scatter of that size on three points, anything between roughly 0.05 and 0.15 would fit about as well. A real measurement needs cluster algorithms, which cut the autocorrelation time drastically. Away from T_c there is no such difficulty: the magnetization at T = 2.0 is the same at every size, within about 0.01 of the exact value 0.911.""",
            ),
            (
                "md",
                """## 4 · Coarse-graining, as a picture

Take each 2 × 2 block of spins and replace it by one spin: whichever way the majority points. Ties give zero. In the pictures white is spin up, black is spin down and grey is a tie, so the cold lattice, which is almost entirely spin up, comes out nearly blank. Do it again and again. The three regimes look different as the blocks grow: order stays order, noise stays noise, and the critical lattice keeps patches for longer than either.""",
            ),
            (
                "code",
                """fig, axes = plt.subplots(3, 4, figsize=(13, 9.5))
print("      |m| after 0, 1, 2, 3 blockings")
for row, T in enumerate((1.5, T_c, 4.0)):
    lattice = equilibrated(T).spins
    flow = np.abs(rg_flow(lattice, steps=3))
    print(f"T = {T:.2f}:  " + "   ".join(f"{v:.2f}" for v in flow))
    g = lattice
    for col in range(4):
        ax = axes[row, col]
        ax.imshow(g, cmap="gray", vmin=-1, vmax=1, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        if row == 0:
            ax.set_title(("original, 128 × 128", "64 × 64", "32 × 32", "16 × 16")[col])
        if col == 0:
            ax.set_ylabel(f"T = {T:.2f}", fontsize=11)
        if col < 3:
            g = coarsen(g, 2)
fig.suptitle("Majority-rule coarse-graining", y=0.995); fig.tight_layout()""",
            ),
            (
                "md",
                """**Where the picture misleads.** Look at the printed numbers rather than trusting the images. Under blocking the magnetization *rises in all three rows*, the critical one included. Two things cause that, and neither is physics.

- A small block of random spins has a magnetization of about N^(−1/2) by pure chance: about 0.06 for a 16 × 16 lattice. The hot row's numbers climb toward that floor.
- A majority vote of four spins is biased toward agreement, so a lattice usually looks more ordered after blocking than before.

So this rule does not locate the critical point, and the notebook does not use it to.

**What the real renormalization group says.** A proper coarse-graining step maps a system's couplings to new couplings, and the critical point is a fixed point of that map. Systems whose couplings flow to the same fixed point share critical exponents, however little they resemble each other. The liquid–gas critical point and the Ising magnet are the classic pair. Percolation (notebook 07) is in a different class: its exponents differ, for example 5/36 against 1/8 for the magnetization exponent β.

What the simulation does show, in sections 1 to 3, is the consequence: exact power laws at the critical point, with numbers that do not depend on the details of the algorithm.""",
            ),
            (
                "md",
                """### The temperature dial

Drag the temperature. The dot is a simulated lattice; the red curve is the exact result. Above T_c the exact curve is zero, and the dot shows small fluctuations about zero. Close to T_c the dot moves noticeably from run to run: that is critical slowing down at work.""",
            ),
            (
                "code",
                """def magnetization_demo(T=2.0):
    model = IsingModel(64, T=float(T), seed=0, init="up" if T < T_c else "random")
    model.run(1500)
    value = model.time_averaged_magnetization(30, 20)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax1.imshow(model.spins, cmap="gray", vmin=-1, vmax=1, interpolation="nearest")
    ax1.axis("off"); ax1.set_title(f"T = {T:.2f}: a 64 × 64 lattice")
    Ts = np.linspace(1.0, 3.6, 300)
    ax2.plot(Ts, [onsager_magnetization(T) for T in Ts], color="C3", label="exact")
    ax2.plot([T], [value], "o", ms=10, color="C0", label=f"simulation: {value:.3f}")
    ax2.axvline(T_c, color="grey", ls=":", lw=1)
    ax2.set_xlabel("temperature T"); ax2.set_ylabel("|m|"); ax2.set_ylim(0, 1.05)
    ax2.legend()
    plt.show()

interact(magnetization_demo, T=widgets.FloatSlider(value=2.0, min=1.0, max=3.6, step=0.02));""",
            ),
            (
                "md",
                """## Takeaways

- **Check against something exact when you can.** The simulation reproduces Onsager's magnetization, and the brute-force answer on a small lattice at T_c.
- **Critical slowing down makes criticality expensive to study.** The autocorrelation time grows as a power of the lattice size at T_c and barely moves elsewhere.
- **A finite critical lattice shrinks with size as the power law L^(−1/8) predicts** at L = 16 and 32, to within a few percent. At L = 64 two seeds scatter too much to say; 24 seeds agree with it. The notebook does not measure the exponent. Below T_c, at T = 2.0, the magnetization does not depend on size.
- **Cartoons can mislead.** Majority-rule blocking makes every lattice look more ordered. The renormalization group is a precise statement about couplings, not a picture.

**Next:** `17_exercises.ipynb`. Sixteen problems, with answers.""",
            ),
        ]
    )
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}})
    path = NOTEBOOKS_DIR / "16_renormalization.ipynb"
    nbf.write(nb, path)
    print("wrote", path)


def build_17() -> None:
    cells = _cells(
        [
            (
                "md",
                """# 17 · Exercises: Your Turn

Sixteen problems across the whole lab. Try each one before opening its answer.

Every number quoted in an answer is produced by the library and is pinned by a test in `tests/test_exercise_answers.py` named for that question. If the library changes and an answer goes stale, the test fails.

Difficulty: 🟢 easy · 🟡 medium · 🔴 hard.""",
            ),
            (
                "code",
                """# workbench: everything the problems need
import numpy as np
import matplotlib.pyplot as plt

from complexity_lab.cellular_automata import ElementaryCA, GameOfLife
from complexity_lab.chaos.logistic_map import feigenbaum_delta, lyapunov_exponent, superstable_r
from complexity_lab.criticality import early_warning_signals, simulate_drift, tip_time
from complexity_lab.evolution import NKLandscape
from complexity_lab.games import SpatialPrisonersDilemma
from complexity_lab.networks import GridCascade, barabasi_albert, erdos_renyi
from complexity_lab.networks.epidemics import final_size_curve, vaccination_experiment
from complexity_lab.relativity import deflection_angle, timelike_orbit, weak_field_precession_constant
from complexity_lab.renormalization import T_c, magnetization_correlation_time
from complexity_lab.scaling import yule_simon

print("ready")""",
            ),
            (
                "md",
                """## Cellular automata

### Q1 🟢 A vertical blinker occupies the cells (5,4), (6,4) and (7,4). Which cells are alive after one step of B3/S23?

<details><summary>Answer</summary>

The row (6,3), (6,4), (6,5). The two end cells each have one live neighbour and die. The middle cell has two and survives. The dead cells on either side of it have three and are born.

```python
life = GameOfLife(shape=(11, 11))
life.add_pattern([(0, 0), (1, 0), (2, 0)], (5, 4))
life.step()
np.argwhere(life.grid)        # [[6, 3], [6, 4], [6, 5]]
```

</details>

### Q2 🟡 Elementary rule 4 (binary `00000100`) starts from a random row. What happens to it, and into which of Wolfram's classes does it fall?

<details><summary>Answer</summary>

Rule 4 outputs a 1 only for the neighbourhood `010`. A cell is alive on the next step if and only if it is alive now and both its neighbours are dead. So any live cell that touches another live cell dies, and every isolated live cell stays forever.

The row settles in a single step into a set of dots that never move. From a random 15-cell row with five live cells, two isolated dots remain and nothing changes afterwards. That is **class II**: simple structures that are stable in time. From a single seed the result is one dot that never moves.

</details>

## Chaos

### Q3 🟢 Compute the Lyapunov exponent of the logistic map at r = 3.2 and at r = 3.9. Which orbit can be predicted, and for how many iterations at r = 3.9 if the starting point is known only to within 10⁻⁶?

<details><summary>Answer</summary>

About −0.92 at r = 3.2 and +0.50 at r = 3.9. The first orbit is periodic and can be predicted indefinitely. The second is chaotic: an error grows as e^(0.50·n), so it reaches order one after

ln(10⁶) / 0.50 ≈ 28 iterations.

```python
lyapunov_exponent(3.2, n=50_000, transient=2_000)
```

</details>

### Q4 🟡 `superstable_r(n)` gives the parameter at which x = 0.5 lies on a superstable cycle of period 2ⁿ⁻¹. Tabulate it for n = 1 … 6, form the ratios of successive gaps, and say what they approach.

<details><summary>Answer</summary>

| n | period | rₙ |
|---|---|---|
| 1 | 1 | 2.0000000 |
| 2 | 2 | 3.2360680 |
| 3 | 4 | 3.4985617 |
| 4 | 8 | 3.5546409 |
| 5 | 16 | 3.5666674 |
| 6 | 32 | 3.5692435 |

The ratios of successive gaps are 4.7089, 4.6808, 4.6630 and 4.6684. They approach Feigenbaum's constant, 4.6692.

```python
feigenbaum_delta(6)           # the four ratios above
```

</details>

## Networks and epidemics

### Q5 🟡 With γ = 0.1 and mean degree 6, predict the epidemic threshold on an Erdős–Rényi network. Then measure the final size on a 300-node network at β = 0.014, 0.020, 0.030 and 0.040. Where does the epidemic take off?

<details><summary>Answer</summary>

Mean-field theory puts the threshold where R₀ = β⟨k⟩/γ = 1, that is β = γ/⟨k⟩ = 0.017. The network estimate (Newman 2002) is a little higher: a newly infected node cannot pass the disease back along the edge it caught it through, so the threshold is where T⟨k⟩ = 1 with T ≈ β/(β + γ), the chance of passing it along an edge before recovering. That gives β ≈ γ/(⟨k⟩ − 1) = 0.020.

Measured shares of the network infected:

| β | 0.014 | 0.020 | 0.030 | 0.040 |
|---|---|---|---|---|
| final size | 4 % | 12 % | 46 % | 71 % |

The final size is already 12 % at β = 0.020 and climbs fast after it, so the take-off is close to both estimates; a 300-node network is too small to tell them apart. One caution: close to the threshold the mean moves a great deal between sets of trials. Two sets of 40 trials at β = 0.025 gave means of 0.19 and 0.31. The table uses 100 trials per point.

```python
g = erdos_renyi(300, mean_degree=6, seed=1)
final_size_curve(g, np.array([0.014, 0.020, 0.030, 0.040]), gamma=0.1, n_seeds=3, n_trials=100)
```

</details>

### Q6 🟡 On a Barabási–Albert network of 200 nodes (m = 3), with β = 0.2 and γ = 0.1, compare five policies: no vaccination, 15 % chosen at random, 1 % of the best-connected nodes, 15 % of the best-connected nodes, and 30 % of them. What do the numbers say?

<details><summary>Answer</summary>

| policy | none | 15 % random | 1 % best-connected | 15 % best-connected | 30 % best-connected |
|---|---|---|---|---|---|
| share infected | 99 % | 82 % | 96 % | 48 % | 7 % |

Two hubs out of 200 are not enough. The epidemic still reaches 96 % of the network, which is worse than 15 % chosen at random. Targeting pays once there are enough doses: at 15 % it leaves 48 % infected against 82 % for the random lottery, and at 30 % the outbreak is nearly over before it starts.

This pathogen is hard to stop: β⟨k⟩/γ = 12. What stops it at 30 % is that the network falls apart. The 140 people left without a dose split into 65 separate pieces, the largest of only 17, and an outbreak cannot leave the pieces its five first cases sit in. At 15 % the largest piece still holds 143 of the 170, and the epidemic runs through it.

A sanity check worth keeping: the share infected must be able to fall below the share vaccinated. A result in which vaccinating 30 % always "infects" at least 30 % is counting doses as cases.

```python
g = barabasi_albert(200, m=3, seed=0)
vaccination_experiment(g, "targeted", 0.15, beta=0.2, gamma=0.1, n_trials=20, seed=1)   # 0.475
```

</details>

## Black holes

### Q7 🟢 Einstein's weak-field formula gives a light deflection of 4M/b. Compute the exact deflection for b = 10M and compare.

<details><summary>Answer</summary>

The exact value is 0.589 radians, against 0.400 from the weak-field formula: 47 % larger. The formula is the first term of an expansion in M/b, and b = 10M is not a weak enough field for one term to do.

```python
deflection_angle(10.0)
```

</details>

### Q8 🔴 A test particle orbits with p = 30M and e = 0.3. Measure its precession per orbit and compare it with 6πM/p. Why do they disagree, and how would you check your explanation?

<details><summary>Answer</summary>

The measured advance is 0.742 radians per orbit against 0.628 from the formula, 18 % more. The reason is that M/p = 1/30 is not a small number, and 6πM/p is the leading term of an expansion in M/p. (The exact answer is an elliptic integral, 4√(p/(p − 6 + 2e))·K(4e/(p − 6 + 2e)) − 2π (Cutler, Kennefick & Poisson 1994), and it gives 0.742 too.)

The check is to widen the orbit and watch the gap close. Multiply the precession by p and compare the product with 6π. On Mercury-like orbits (e = 0.2056) the excess is 2.31 % at p = 200M and halves each time p doubles: 1.14 %, 0.57 %, 0.28 %, 0.14 %, 0.07 %. That is the signature of a correction proportional to 1/p.

```python
timelike_orbit(30, 0.3, n_orbits=4).precession_per_orbit
weak_field_precession_constant([200, 400, 800, 1600, 3200, 6400], e=0.2056)
```

</details>

## Criticality

### Q9 🟡 Run `simulate_drift(-1.5, 0.5, T=800, noise=0.06)` for a few seeds. By roughly what factor does the rolling variance grow between the start and just before the tip? What happens to the lag-1 autocorrelation? And what would you see for white noise?

<details><summary>Answer</summary>

Over ten seeds the variance grows by a factor between 4.7 and 9.0, typically about 6. The lag-1 autocorrelation rises from about 0.88 to about 0.98. For white noise the variance is flat and the autocorrelation is close to zero. Those are the early-warning signals: critical slowing down lets fluctuations pile up.

```python
sim = simulate_drift(-1.5, 0.5, T=800, noise=0.06, seed=0)
t_tip = tip_time(sim)
branch = sim["x"][sim["t"] < t_tip - 30]
ews = early_warning_signals(branch, window=len(branch) // 6)
```

</details>

### Q10 🟡 In the Motter–Lai model on a Barabási–Albert network of 150 nodes (m = 2), what share of the network is lost when its most-loaded node fails, at spare capacities α = 0, 0.2, 0.5, 0.8 and 1.2? What is the mean loss from a single random failure at α = 0.1 and at 0.2? At what α does the attack stop taking the majority of the network, and at what α do accidents become rare?

<details><summary>Answer</summary>

| α | 0 | 0.2 | 0.5 | 0.8 | 1.2 |
|---|---|---|---|---|---|
| most-loaded node attacked | 79 % | 71 % | 50 % | 37 % | 22 % |

A random failure costs 6.9 % of the network at α = 0.1 and 3.1 % at α = 0.2.

The attack first falls below half of the network somewhere between α = 0.5 and α = 0.8. At α = 0.1 a random failure already costs only 7 % on average, though one in five still takes more than a tenth of the network (200 trials). Spare capacity makes accidents cheap on average about an order of magnitude sooner than it makes attacks cheap.

```python
g = barabasi_albert(150, m=2, seed=0)
GridCascade(g, tolerance=0.5).trigger(attack="hub") / 150
```

</details>

## Evolution

### Q11 🟡 In the replicator dynamics, cooperation cannot survive the well-mixed Prisoner's Dilemma. Yet in the spatial Prisoner's Dilemma with b = 1.85, started from a single defector in a world of cooperators, cooperation is still going after 40 generations. Why, and how much of it survives?

<details><summary>Answer</summary>

Space. A cooperator surrounded by cooperators earns 1 from each of its eight neighbours, 8 in all. The lone defector does better at first: 8b = 14.8, so it takes all eight neighbours at once. Now it has defectors around it, which pay nothing. A defector on the side of the block touches three cooperators and earns 3b = 5.55, less than 8, so the sides stop. One at a corner touches five and earns 5b = 9.25, so the invasion goes on from the corners, more slowly. It ends when no defector has more than four cooperating neighbours, for 4b = 7.4 is less than 8. In a well-mixed population there is no interior to hide in.

After 40 generations 87 % of the cells cooperate, and the pattern has stopped changing. (Avoid b = 1.6 for this question: there a defector with five cooperating neighbours earns exactly what a cooperator with eight does, so the outcome is a knife-edge.)

```python
game = SpatialPrisonersDilemma(64, b=1.85, seed=3)
game.seed_single_defector()
game.run(40)[-1].mean()        # the last generation
```

</details>

### Q12 🟡 On an NK landscape with N = 16, how many local optima are there at K = 0, and roughly how many at K = 15?

<details><summary>Answer</summary>

Exactly 1 at K = 0: with no epistasis the landscape has a single peak. At K = 15 there are 3,884, which is 5.9 % of the 65,536 genotypes. That matches the result of Kauffman and Levin (1987) that a random landscape has a fraction 1/(N + 1) of its genotypes as local optima: 1/17 is 5.9 %. It is not true that every genotype is a local optimum. At the intermediate K = 4 there are 175.

</details>

## Scaling

### Q13 🟢 Kleiber's rule of thumb is a basal metabolic rate of 70 · M^0.75 kilocalories per day for a mammal of mass M kilograms. How many times more energy does a 4,000 kg elephant burn than a 20 g mouse? How does that compare with the ratio of their masses?

<details><summary>Answer</summary>

The elephant burns about 35,200 kcal/day and the mouse 3.7: a factor of about 9,470. Their masses differ by a factor of 200,000. A hundredfold increase in mass costs only 31.6 times the energy.

</details>

### Q14 🟡 Grow two Yule–Simon populations of 20,000 members, one with p_new = 0.02 and one with p_new = 0.2. What share of the members does the largest group hold in each? What rank–size slope does the model predict for each?

<details><summary>Answer</summary>

The largest group holds 79 % of the members at p_new = 0.02 (from 43 % to 91 % over twelve seeds) and 15 % at p_new = 0.2 (from 11 % to 24 %). The predicted rank–size slopes are 1 − p_new: 0.98 and 0.80.

The huge share at small p_new is not what Zipf's law describes. The group that exists at the start has a head start, and when few new groups form it keeps it. That is an effect of a finite, growing population, and it varies a lot from run to run.

```python
np.mean([yule_simon(20_000, p_new=0.02, seed=s)[0] / 20_000 for s in range(12)])
```

</details>

## Critical points

### Q15 🟡 At T_c, how many sweeps does the magnetization of a 16 × 16 Ising lattice need to forget its value? And a 32 × 32 lattice? What about at T = 3.0? What does that imply for 128 × 128?

<details><summary>Answer</summary>

At T_c the autocorrelation time is about 10 sweeps for L = 16 and about 38 for L = 32. At T = 3.0 it is 1.7 and 1.8: it barely changes with size. The time at T_c grows by a factor of about 3.8 each time L doubles, which puts it near 140 sweeps at L = 64 and 550 at L = 128. Averages there need runs of many thousands of sweeps. This is critical slowing down.

```python
magnetization_correlation_time(32, T_c, sweeps=50_000)
```

</details>

### Q16 🔴 At T_c on a 64 × 64 lattice, 30,000 sweeps are discarded and |m| is then averaged over 3,000 more, for two seeds. It comes out at 0.649 from an aligned start and 0.599 from a random start. The finite-size power law L^(−1/8) predicts 0.595. What do you conclude, and what would you do next?

<details><summary>Answer</summary>

Very little yet. It is tempting to say that the lattice has not forgotten how it began. But the magnetization forgets its value in about 160 sweeps at this size (Q15's growth puts it near 140), so 30,000 sweeps are far more than enough. Look at the single runs instead: 0.630 and 0.668 from the aligned start, 0.541 and 0.658 from the random one. Two runs from the same start can differ by more than the two averages do. The 8 % gap is scatter, and the random-start value landing on the prediction is luck.

Next step: more seeds, with the spread between them reported. With 24 seeds of each start the averages are 0.591 ± 0.010 and 0.584 ± 0.015: they agree with each other and with 0.595. To measure the exponent itself you would need more sizes and smaller errors, which is the time to switch to a cluster algorithm, which cuts the autocorrelation time at T_c by orders of magnitude. What the data do support is weaker: the magnetization is in the right range and falls as L grows. Notebook 16 says so.

</details>

---

## One habit to keep

Before trusting a simulation, check it against something independent, such as an exact result or a brute-force sum.""",
            ),
        ]
    )
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}})
    path = NOTEBOOKS_DIR / "17_exercises.ipynb"
    nbf.write(nb, path)
    print("wrote", path)


BUILDERS = {"00": build_00, "01": build_01, "02": build_02, "03": build_03, "04": build_04, "05": build_05, "06": build_06, "07": build_07, "08": build_08, "09": build_09, "10": build_10, "11": build_playground, "12": build_12, "13": build_13, "14": build_14, "15": build_15, "16": build_16, "17": build_17}


def main(argv: list[str]) -> None:
    """Usage: make_notebooks.py [id ...]   (no ids, or "all", rebuilds every notebook)."""
    targets = list(BUILDERS) if not argv or argv == ["all"] else argv
    unknown = [key for key in targets if key not in BUILDERS]
    if unknown:
        raise SystemExit(f"unknown notebook id(s) {unknown}; choose from {sorted(BUILDERS)}")
    for key in targets:
        BUILDERS[key]()


if __name__ == "__main__":
    main(sys.argv[1:])
