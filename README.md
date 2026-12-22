# Complexity lab

Simple rules, repeated, add up to flocks, avalanches, epidemics and unequal wealth. This project lets you change the rules and watch what follows: a web app with twelve live simulations, eighteen notebooks that explain the science, and the Python package behind them. You need no background to start with the web app.

**Try it at [parchamazad.com/complexity](https://parchamazad.com/complexity/).**

[![The web app on its Physarum tab: a glowing mesh of slime-mould trails fills the picture, with the decay and deposit sliders beside it and the other simulations listed above](docs/screenshot.png)](https://parchamazad.com/complexity/)

## Why I made this

I'm a curious researcher, not a physicist or a mathematician. I wanted an easier way to really understand complex systems, so I built this for myself, with the help of several AI models and a lot of auditing. The numbers in the text are calculated by the code or taken from a named source, and 555 tests check them.

I'm sharing it for anyone with the same interest.

No specialist in these fields has reviewed it yet. What has been checked, and what has not, is [listed below](#what-is-verified-and-what-is-not). If you find a mistake, please [open an issue](https://github.com/parchamazad/complexity-lab/issues) or write to contact@parchamazad.com.

## Start here

- **Two minutes, nothing to install:** open [parchamazad.com/complexity](https://parchamazad.com/complexity/) and press **Tour**. It also works offline: `web/index.html` is the whole app in one file.
- **The notebooks:** follow [Setup](#setup), then open `00_demo`.
- **The pictures only:** see the [gallery](GALLERY.md).

## The notebooks

| Notebook | Topic | Models | What you see |
|---|---|---|---|
| `00_demo` | Lightning demo | one figure for each of five topics | a one-minute overview |
| `01_cellular_automata` | Emergence from local rules | Game of Life, elementary CA (Rules 30/90/110), Langton's ant | rule explorer, paintable Life canvas, glider gun, ant highway |
| `02_chaos_fractals` | Deterministic unpredictability | Logistic map, Lorenz attractor, Mandelbrot/Julia sets | cobwebs, bifurcation + Lyapunov, Lorenz twins parting at t ≈ 22, fractal zoom |
| `03_agent_based_models` | Collectives of autonomous agents | Boids flocking, Lotka-Volterra & Wa-Tor, Schelling segregation | a boid's-eye decision view, predator-prey waves, segregating city |
| `04_networks_epidemics` | Topology shapes dynamics | Watts-Strogatz, Barabási-Albert, SIR, vaccination strategies | rewiring animation, outbreaks below the threshold, epidemic dial, vaccination strategies on two networks |
| `05_black_holes` | Gravity as nonlinear dynamics | Schwarzschild geodesics, photon capture, accretion-disk ray tracer, **Mercury's 43″/century** | Interstellar-style render, capture/escape dial, orbit dial |
| `06_phase_diagrams` | Behaviour across whole ranges of settings | parameter sweeps, Feigenbaum δ, a percolation exponent | order-parameter heatmaps with their values printed; two exponents checked against exact results |
| `07_criticality_percolation` | Criticality with and without a knob | Abelian sandpile, forest fire, site percolation | avalanche sizes (broad, not a straight line), the abelian-identity diamond, p_c switch-on |
| `08_synchronization_games` | Rhythm & strategy | Kuramoto on networks, spatial Prisoner's Dilemma | coherence as a ramp, a frozen cross of defectors, survival curves for two starting states |
| `09_natural_patterns` | How patterns form in nature | Physarum, ant trails, Gray-Scott Turing patterns, DLA | a slime mould in two models: a mesh of trails that the food pulls through the food sites, and tubes that close in on the short routes, a steady ant trail, isolated spots / parallel stripes / labyrinth / holes, fractal frost |
| `10_chaos_gallery` | Two more chaotic systems | double pendulum, Newton fractal | energy drift below 2 × 10⁻⁷, twins separating at 10 s, basins of attraction |
| `11_playground` | Five interactive toys | hawk-hunted boids, Turing paint, critical sand garden, live black-hole camera, vaccine mini-game | simulations that respond to the mouse |
| `12_economics_geopolitics` | Wealth, markets, arms races and opinions | asset-exchange wealth, minority game, Richardson arms race, Deffuant opinions + echo chambers | Lorenz curves, the efficiency curve, arms-race dials, polarization |
| `13_tipping_cascades` | Sudden failure | fold bifurcation + early-warning signals, Motter–Lai cascades | variance/AR(1) rising before the tip, cascade size against spare capacity |
| `14_evolution` | Selection | replicator dynamics, NK landscapes, GA-evolved IPD strategies | where hill-climbs stop, a pool arena that finds Tit-for-Tat, a round-robin that falls and recovers |
| `15_scaling` | Power laws and how to fit them | Yule–Simon rich-get-richer and its analytic tail law | Zipf emerging live; exponents that hold or drift when the fitting window moves |
| `16_renormalization` | Why different systems share the same exponents | 2-D Ising against Onsager's exact solution, critical slowing down, finite-size scaling | magnetization curve, autocorrelation time, coarse-graining shown as a cartoon |
| `17_exercises` | Your turn | 16 problems across every topic | collapsed answers, each number pinned by a test |

Animated GIFs are written to `outputs/` as each notebook runs.

## A note on what the numbers mean

The prose in each notebook is written from what its cells print, and those printed numbers are pinned by tests (`tests/test_notebook_claims.py`, `tests/test_exercise_answers.py`). A claim that no cell could support was removed. A few places where the honest answer is "not shown here":

- the sandpile's avalanche sizes are broadly distributed, but on a 51 × 51 lattice the histogram is not a straight line on log-log axes, so no critical exponent is claimed;
- the forest-fire notebook counts trees burned per step, which is not the size of individual fires, and makes no power-law claim;
- the wealth model with an edge for the richer side raises inequality by emptying the bottom. It does not build a Pareto oligarchy;
- at L = 64 the notebook's two Ising runs from each start scatter too much to measure the magnetization exponent, and it says so (24 runs of each agree with the predicted size of the magnetization);
- Jones's (2010) slime-mould agents weave a mesh, not a food-shaped network. With food sources that never fade, every pair of five food sites is joined by a connected trail in 20 of 20 seeds at t = 1,000, 3,000 and 6,000. A control says what that is worth. Grown with no food at all, the same agents weave the same mesh: 21% of the box is trail either way at t = 1,000, and five trail cells picked at random are joined 96 to 100% of the time. The food pulls that mesh through five fixed places (10% of pairs joined there without food at t = 1,000, 4% at t = 6,000, against 100% with it) and does no more: the trail is 2.8 times the shortest tree at t = 6,000 with food and 2.6 without, and no food pair is joined by a busy trail. Jones's "tightening" step, run as he describes it, does not tighten it. The efficient network is the work of the tube model of Tero, Kobayashi and Nakagaki (2007), added as `physarum_flow`: on a lattice it keeps 0.35% of the tubes and settles at 1.22 to 1.30 times the minimum spanning tree (five seeds), and with no food it closes every tube. The lab's first rules, which join no food site in any seed, are kept as `rules="trail"`.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # or: pip install -e ".[dev]"
```

## Run

```bash
jupyter lab            # open notebooks/ and start the tour
pytest                 # 522 tests, about 6 minutes: every model, the numbers quoted above, and the web app against the library
                        # (39 more wait for COMPLEXITY_LAB_SLOW=1 — 561 in all: they move every dial to its
                        #  extremes and grow 195 slime-mould colonies for 6,000-12,000 steps, eight runs of the tube model and 600 grid failures)
```

**Quick-start routes** (also in `00_demo`):

- **5 minutes**: open `00_demo.ipynb`, hit ▶▶ Run All
- **1 hour**: the core five in order: `01` automata → `02` chaos → `03` agents → `04` networks → `05` black holes
- **Everything else**: `06` phase diagrams, then `07` criticality, `08` sync & games, `09` natural patterns, `10` chaos gallery, `12` econ & geopolitics, `13` tipping, `14` evolution, `15` scaling, `16` renormalization
- **Exercises**: `17_exercises`
- **Just play**: `11_playground` (mouse-driven toys) or the web app below

**Dashboard (no notebook cells, just controls):**

```bash
voila dashboards/complexity_dashboard.ipynb
```

**Browser front end (no Python needed):**

```bash
cd web && python3 -m http.server 8123   # then open http://localhost:8123
```

A single-file web app with twelve live tabs: paintable Game of Life, boids that flee your pointer, Langton's ant, a pourable sandpile, forest fires, **Physarum** foraging, paintable **Turing patterns**, a live **wealth-inequality** machine, the **central-bank game**, the Richardson **arms race** (first set out in 1919, developed in 1939 and published in full in 1960), the **vaccine challenge**, and a black hole ray-traced **by a WebGL shader**. Press **Tour** for a guided narration and **Pause** to hold any tab still; if your system asks for reduced motion, the page starts paused. No tab needs a mouse: where the picture takes clicks, Tab to it and use the arrow keys and Enter. The web app has its own JavaScript implementations; `python tools/check_web_app.py --quick` runs them in Node next to the Python library on the same inputs and the same random numbers (31 comparisons, all matching).

## Rebuilding the notebooks

Notebooks are generated code. Edit `tools/make_notebooks.py` and rebuild:

```bash
python tools/make_notebooks.py all            # every notebook; or name a few: 04 12 14
python tools/execute_notebooks.py             # run them in place; non-zero exit on any failed cell
python tools/check_notebooks.py               # are they executed, and free of error output?
python tools/make_dashboard.py                # dashboard
python tools/make_gallery.py                  # GALLERY.md from outputs/
python tools/check_web_app.py --quick        # the web app's JavaScript models against the library
COMPLEXITY_LAB_SLOW=1 pytest tests/test_dials.py   # every dial's callback at its extremes (about five minutes)
COMPLEXITY_LAB_SLOW=1 pytest tests/test_physarum.py # 195 slime-mould colonies grown for 6,000-12,000 steps, and six runs of the tube model (about 10 minutes)
```

Do not use `jupyter nbconvert --execute` to verify a build. A cell can raise, the run carries on, and the exit status is still 0.

## Layout

```
src/complexity_lab/        # the simulation library
├── cellular_automata/     # GameOfLife, ElementaryCA, LangtonsAnt
├── chaos/                 # logistic map, Lorenz, Mandelbrot/Julia, pendulum, Newton fractal
├── agents/                # Boids, Wator, Lotka-Volterra, Schelling
├── networks/              # graph families + SIR epidemics + vaccination strategies
├── economics/             # asset exchange, minority game, coupled market-wealth
├── geopolitics/           # Richardson arms races, opinion dynamics
├── criticality/           # sandpile, forest fire, percolation, tipping points
├── evolution/             # replicator dynamics, NK landscapes, GA + IPD
├── scaling/               # power laws, Yule-Simon, fitting windows
├── renormalization/       # Ising with exact checks, block-spin coarse-graining
├── synchronization/       # Kuramoto oscillators
├── games/                 # spatial Prisoner's Dilemma
├── patterns/              # Physarum (Jones's agents, Tero's tubes), Gray-Scott, ant trails, DLA
├── relativity/            # Schwarzschild orbits, light bending, disk render
├── sweeps.py              # parameter sweeps → phase diagrams
└── viz.py                 # shared plotting + GIF + heatmap helpers
notebooks/                 # the guided tour (00–17)
dashboards/                # Voilà app: complexity_dashboard.ipynb
tests/                     # the pytest suite
outputs/                   # generated pictures shown in GALLERY.md
tools/                     # generators, the notebook runner and checker, web-app and dial cross-checks
```

`.github/workflows/ci.yml` runs the fast tests on Python 3.11 to 3.14 at every push; the [Actions page](https://github.com/parchamazad/complexity-lab/actions) shows the latest result. Everything below was verified on one Linux machine with Python 3.14; the fast tests also pass there on 3.11 and 3.12, each from a fresh clone, and passed on GitHub's machines on all four versions, 3.13 included, on 2026-12-22.

## What is verified, and what is not

Verified on that machine:

- `pytest`: 522 tests pass and 39 more are skipped unless `COMPLEXITY_LAB_SLOW=1` is set (those 39 then pass too: 561 in all), including exact checks against Onsager's magnetization, Feigenbaum's δ, the percolation exponent 187/91, Mercury's 43″ per century and a brute-force sum over a 4 × 4 Ising lattice;
- all 18 notebooks execute from top to bottom with no failed cell (`tools/execute_notebooks.py`);
- the interactive parts in a real JupyterLab session, driven through the browser: the 22 dials across 14 notebooks, each control moved to both ends, and the six canvas toys in `01` and `11`. Every figure the browser showed was compared pixel for pixel with the same callback run headlessly (`tools/dial_reference.py`); all matched. `tests/test_dials.py` keeps calling every callback at its extremes, and runs each toy cell on its own;
- the web app's JavaScript models against the Python library (`tools/check_web_app.py`, `tests/test_web_app.py`): 31 comparisons on identical inputs, with the app's random numbers replayed where a model draws any. They cover life, ant, sandpile, Gray–Scott, arms race, wealth, bank, fire, the Barabási–Albert growth, Physarum (four variants), SIR, boids (also magnified 3×, as the tab draws them on a big canvas, and the tab's own spacing), and the arms race's verdict, which way a race goes, against `richardson_outlook`. Each Physarum trail map is compared cell for cell over 400 steps with 540 agents while the library replays the app's own random numbers: the tab's rules, the divide-and-die rule, and Jones's random removal on a torus;
- the web app's controls in headless Chrome, with real key presses (`tools/web_page_checks.js`, `tests/test_web_accessibility.py`): every moving tab stops on pause and resumes, every tab opens while paused, reduced motion starts the page paused, the vaccine game can be played to its verdict from the keyboard alone, the arrow keys and Enter do what a click does on the painting tabs, pictures follow the window's size down to a phone's, a fast screen does not speed the models up, and a black hole that cannot be drawn says why.

Some of the models are chaotic, the boids and the double pendulum among them. The last digit of a sine can differ between processors, and a chaotic run grows that into a different ending, so your copy can print slightly different numbers from the ones saved here. For those models the tests check ranges that hold over many seeds or slightly moved starts, not one run's digits.

The errors found on the way, and how each was fixed, are listed in [HISTORY.md](HISTORY.md).

Not verified:

- the web app's black-hole shader itself: `tools/check_web_app.py` cannot run it (it needs a GPU). Its ray maths is checked through a Python port (`tests/test_black_hole_shader.py`, which also checks that the lines it ports are still in `web/index.html`) against an independent Cartesian integration of the same geodesics: over 15 test pixels the sky direction agrees to a median of 0.07° (at most 0.8°), the frequency shift of the disk's gas to 0.06 % at worst, and light is captured below the critical impact parameter 3√3 M to within 0.05 %. The GLSL itself is still only seen rendering. One limit the port shows: the camera takes each pixel's direction as if space were flat there, so it draws everything about 5 % larger than an observer at rest at 22M would see it (Synge 1966);
- the web app's Gray–Scott from its own start: the app clips both chemicals to [0, 1] after each step and the library does not. `tools/check_web_app.py` compares them only on inputs that never reach the clip; the tab's seeded discs do reach it, so from that start the two are not the same model;
- the web app's Physarum tab with its decay and deposit sliders moved, or with food added by clicking, measured over time: its rules are checked against the library, and its behaviour was measured on 20 seeds at the default settings, with food (every pair of food sites joined at t = 1,000 to 6,000) and without (the same mesh; the five places joined 10.5% at t = 1,000 and 5.5% at t = 6,000), not at other settings;
- the order of the two stages in Jones's (2010) slime mould. The library and the app move every agent and then let every agent smell; the 2010 paper could not be opened to check that, and his 2011 paper on the same model (*Natural Computing* 10, 1345–1369) describes smelling first. Grown both ways on 20 seeds at the tab's settings, the mesh is the same within its scatter: 7.6 and 7.7 times the minimum tree at t = 1,000, 4.0 and 3.9 at t = 6,000. Every pair of food sites was joined in 20 of 20 seeds moving first and in 19 of 20 smelling first (one seed missed one site);
- the web app with an actual screen reader, its keyboard controls in any browser but Chrome, or painting with a finger on a real phone (Chrome's touch emulation only): the checks read the names and announcements the page sets, not what a screen reader says;
- the playground toys on a screen other than one Linux machine's browser: they were driven by scripted mouse events, not by hand;
- the Windows and macOS launchers in `QUICKSTART.md`;
- the slow tests and the notebooks on any Python version but 3.14.

## Using the library directly

```python
from complexity_lab.cellular_automata import GameOfLife
from complexity_lab.chaos.logistic_map import bifurcation_samples, lyapunov_exponent
from complexity_lab.agents import Boids, Wator, Schelling
from complexity_lab.networks import barabasi_albert
from complexity_lab.networks.epidemics import SIRNetwork

life = GameOfLife(shape=(80, 80), birth=(3,), survive=(2, 3), wrap=True)
life.randomize(density=0.3, seed=1)
life.run(200)
print(life.population)
```

Every model has tests; start with the docstrings or the matching notebook.

## Licence

Free for personal, educational, research and other noncommercial use. You can read, copy, change and share it, with credit to Mahdi Parcham Azad. Commercial use is not allowed: no selling it, and no bundling it into a paid product or service.

- **Code** (`src/`, `tests/`, `tools/`, the web app's script and styling, and the code cells of the notebooks): [PolyForm Noncommercial 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0). See `LICENSE`.
- **Teaching content** (the text of the notebooks and the web app, the documentation, the poster and the pictures): [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See `LICENSE-CONTENT`.

Because commercial use is excluded, this is source available rather than "open source" in the [Open Source Initiative's sense](https://opensource.org/osd). For commercial use, please ask first.
