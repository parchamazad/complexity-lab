"""Build the Voilà dashboard app.

Usage:  .venv/bin/python tools/make_dashboard.py
Serve:  .venv/bin/voila dashboards/complexity_dashboard.ipynb

A dashboard is a notebook stripped of everything but controls and figures:
no code, no cells visible — Voilà renders only the widgets. Open it in
Voilà for a clean 'app' experience (notebooks stay the guided tour).
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dashboards"
OUT.mkdir(exist_ok=True)


def build() -> None:
    cells = []
    md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
    code = lambda s: cells.append(nbf.v4.new_code_cell(s))

    md("""# Complexity Lab · Live Console

Six sections: **cellular automata**, the **Game of Life**, **chaos**, **cities**, **epidemics** and a **black hole**. Every control re-runs its model.
*Rendered best with:* `voila dashboards/complexity_dashboard.ipynb`""")

    code("""%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt
from ipywidgets import interact, widgets

from complexity_lab.cellular_automata import ElementaryCA, GameOfLife
from complexity_lab.chaos.logistic_map import iterate
from complexity_lab.agents.schelling import Schelling
from complexity_lab.networks import barabasi_albert, erdos_renyi
from complexity_lab.networks.epidemics import SIRNetwork
from complexity_lab.relativity import render_disk""")

    md("## 1 · Elementary rule explorer")
    code("""def rule_explorer(rule=30, steps=60):
    ca = ElementaryCA(rule=rule, width=151)
    ca.single_seed()
    plt.figure(figsize=(8, 4.5))
    plt.imshow(ca.evolve(steps=steps), cmap="Greys", interpolation="nearest")
    plt.title(f"Rule {rule}")
    plt.xticks([]); plt.yticks([]); plt.show()

interact(rule_explorer,
         rule=widgets.IntSlider(value=30, min=0, max=255),
         steps=widgets.IntSlider(value=60, min=10, max=150));""")

    md("## 2 · Life soup")
    code("""def life_demo(density=0.3, seed=42, generations=150):
    life = GameOfLife(shape=(70, 70), wrap=True)
    life.randomize(density=float(density), seed=int(seed))
    life.run(int(generations))
    plt.figure(figsize=(6, 6))
    plt.imshow(life.grid, cmap="Greys", interpolation="nearest")
    plt.title(f"after {generations} steps — population {life.population}")
    plt.xticks([]); plt.yticks([]); plt.show()

interact(life_demo,
         density=widgets.FloatSlider(value=0.3, min=0.05, max=0.6, step=0.05),
         seed=widgets.IntSlider(value=42, min=0, max=99),
         generations=widgets.IntSlider(value=150, min=10, max=400, step=10));""")

    md("## 3 · Logistic map r-dial")
    code("""def logistic_demo(r=3.55):
    orbit = iterate(0.2, float(r), 120, transient=200)
    plt.figure(figsize=(8, 3.4))
    plt.plot(orbit, color="C0")
    plt.ylim(0, 1)
    plt.title(f"x(t) at r = {r:.2f}")
    plt.xlabel("t"); plt.show()

interact(logistic_demo, r=widgets.FloatSlider(value=3.55, min=2.0, max=4.0, step=0.005));""")

    md("## 4 · Schelling city")
    code("""def schelling_demo(threshold=0.35, rounds=40):
    city = Schelling(shape=(44, 44), empty_fraction=0.15, threshold=float(threshold), seed=11)
    moves = city.run(int(rounds))
    plt.figure(figsize=(5.8, 5.8))
    plt.imshow(city.grid, cmap="coolwarm", vmin=0, vmax=2, interpolation="nearest")
    plt.title(f"threshold {threshold:.2f} → segregation {city.segregation_index():.2f}")
    plt.xticks([]); plt.yticks([]); plt.show()

interact(schelling_demo,
         threshold=widgets.FloatSlider(value=0.35, min=0.0, max=0.9, step=0.05),
         rounds=widgets.IntSlider(value=40, min=5, max=60));""")

    md("## 5 · Epidemic dials")
    code("""_net_er = erdos_renyi(250, mean_degree=6, seed=10)
_net_ba = barabasi_albert(250, m=3, seed=10)

def sir_demo(beta=0.10, topology="homogeneous (ER)"):
    g = _net_er if topology.startswith("homogeneous") else _net_ba
    model = SIRNetwork(g, beta=float(beta), gamma=0.1, seed=7)
    model.seed_infection(5)
    hist = model.run(150)
    plt.figure(figsize=(8, 3.6))
    plt.stackplot(np.arange(len(hist)), hist[:, 0], hist[:, 1], hist[:, 2],
                  labels=("S", "I", "R"), colors=("#9aa5b1", "#e63946", "#2a9d8f"))
    plt.legend(loc="center right")
    plt.title(f"{topology}, β={beta:.2f} → final size {model.final_size:.0%}")
    plt.show()

interact(sir_demo,
         beta=widgets.FloatSlider(value=0.10, min=0.005, max=0.5, step=0.005),
         topology=widgets.Dropdown(options=["homogeneous (ER)", "hub network (BA)"]));""")

    md("## 6 · Black-hole camera")
    code("""def bh_view(inclination=80.0, azimuth=0.0, doppler=True):
    img = render_disk(width=120, height=88, camera_r=24.0,
                      inclination_deg=float(inclination),
                      azimuth_deg=float(azimuth), doppler=bool(doppler))
    plt.figure(figsize=(6.5, 5))
    plt.imshow(img, interpolation="bilinear")
    plt.axis("off")
    plt.title(f"incl {inclination:.0f}\\u00b0 · az {azimuth:.0f}\\u00b0")
    plt.show()

interact(bh_view,
         inclination=widgets.FloatSlider(80.0, min=55.0, max=89.5, step=0.5, continuous_update=False),
         azimuth=widgets.FloatSlider(0.0, min=0.0, max=360.0, step=15.0, continuous_update=False),
         doppler=widgets.Checkbox(True, description="Doppler beaming"));""")

    nb = nbf.v4.new_notebook(
        cells=cells,
        metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}},
    )
    path = OUT / "complexity_dashboard.ipynb"
    nbf.write(nb, path)
    print("wrote", path)


if __name__ == "__main__":
    build()
