"""Check the web app's JavaScript models against the Python library on the same inputs.

    python tools/check_web_app.py            (about 1 minute; needs node)

``tools/web_app_models.js`` runs the app's own functions in Node on fixed inputs and hands
back their results together with every random number they drew. Each model is then run
again here:

* deterministic models (Life, the ant, the sandpile, Gray–Scott, the arms race) must give
  the same answer to floating point;
* stochastic models (wealth, the central bank, the forest fire) are driven with exactly the
  random numbers the app drew, so they must agree too;
* the Vaccines tab's network is grown again from the app's own random numbers, link by
  link, and the degree sequences of the two generators are also compared as distributions;
* Physarum is replayed draw by draw (the tab's rules, and variants with agents dividing
  and dying and with a torus), and the trail maps compared cell for cell;
* the epidemic game is stochastic in a way that cannot be replayed draw by draw, so its
  final sizes are compared as averages over many runs on the app's own graph;
* the boids are compared on one shared starting state and on whether the tab's defaults
  produce a flock.

The shader-based black hole is not covered: it needs a GPU.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import numpy as np

from complexity_lab.agents.boids import Boids
from complexity_lab.cellular_automata import GameOfLife, LangtonsAnt
from complexity_lab.criticality import AbelianSandpile, ForestFire
from complexity_lab.economics import AssetExchange, gini
from complexity_lab.geopolitics import ArmsRace, richardson_fixed_point, richardson_outlook
from complexity_lab.networks import barabasi_albert, preferential_attachment
from complexity_lab.networks.epidemics import SIRNetwork
from complexity_lab.patterns import GrayScott, Physarum

ROOT = Path(__file__).resolve().parents[1]
NODE_SCRIPT = ROOT / "tools" / "web_app_models.js"


class Row:
    def __init__(self, model, what, ok, detail):
        self.model, self.what, self.ok, self.detail = model, what, ok, detail

    def __str__(self):
        return f"{self.model:16s} {self.what:52s} {'MATCH    ' if self.ok else 'DIFFERENT'} {self.detail}"


def run_node(out_file, sections=None, sir_trials=None):
    """Run the app's model functions in Node; returns the parsed results."""
    node = shutil.which("node")
    if node is None:
        raise RuntimeError("node was not found; the web app check needs it")
    args = [node, str(NODE_SCRIPT), str(out_file)]
    if sections or sir_trials:
        args.append(",".join(sections or []))
    if sir_trials:
        args.append(str(sir_trials))
    subprocess.run(args, check=True, capture_output=True, text=True, cwd=ROOT)
    return json.loads(Path(out_file).read_text())


class ReplayRng:
    """Hands the library, call by call, the random numbers the JavaScript drew."""

    def __init__(self, pairs, units):
        self.pairs, self.units = np.array(pairs).ravel(), np.array(units)
        self.pair_at = self.unit_at = 0

    def integers(self, low, high, size):
        count = int(np.prod(size))
        chunk = self.pairs[self.pair_at:self.pair_at + count].reshape(*size)
        self.pair_at += count
        return chunk

    def random(self, size=None):
        if size is None:
            self.unit_at += 1
            return float(self.units[self.unit_at - 1])
        chunk = self.units[self.unit_at:self.unit_at + size]
        self.unit_at += size
        return chunk


def parse_trades(draws, n, trades):
    """Each trade drew i, j and (unless i == j, when it was skipped) a unit for the split."""
    pairs, units, k = [], [], 0
    while len(pairs) < trades:
        i, j = int(draws[k] * n), int(draws[k + 1] * n)
        k += 2
        if i != j:
            units.append(draws[k]); k += 1
        else:
            units.append(0.5)
        pairs.append((i, j))
    return np.array(pairs), np.array(units)


def comparisons(js):
    rows = []

    def record(model, what, ok, detail):
        rows.append(Row(model, what, bool(ok), detail))

    # ------------------------------------------------------------ Life
    if "life" in js:
        js_ = js["life"]
        life = GameOfLife(shape=(40, 40))
        life.grid = np.array(js_["initial"], dtype=np.uint8).reshape(40, 40)
        life.run(60)
        differ = int((life.grid != np.array(js_["final"]).reshape(40, 40)).sum())
        record("Life", "random 40x40 torus, 60 steps, B3/S23", differ == 0, f"{differ} cells differ of 1600")

    # ------------------------------------------------------------- Ant
    if "ant" in js:
        js_ = js["ant"]
        ant = LangtonsAnt(shape=(61, 61))
        ant.run(3000)
        differ = int((ant.grid != np.array(js_["grid"]).reshape(61, 61)).sum())
        same_place = ant.pos == (js_["y"], js_["x"]) and ant.direction == js_["dir"] and ant.steps_taken == js_["steps"]
        record("Ant", "empty 61x61 torus, centre, 3000 steps", differ == 0 and same_place,
               f"{differ} cells differ; ant at {ant.pos} heading {ant.direction} in both")

    # -------------------------------------------------------- Sandpile
    if "sand" in js:
        js_ = js["sand"]
        pile = AbelianSandpile(48)
        for _ in range(js_["centreDrops"]):
            pile.drop((24, 24))
        for x, y in js_["randomDrops"]:
            pile.drop((y, x))
        differ = int((pile.grid != np.array(js_["final"]).reshape(48, 48)).sum())
        record("Sandpile", "1500 centre drops + 200 given drops, open edges", differ == 0,
               f"{differ} cells differ of 2304; {int(pile.grid.sum())} grains in both")
        if "preDrive" in js_:
            centre = AbelianSandpile(48)
            for _ in range(1500):
                centre.drop((24, 24))
            differ = int((centre.grid != np.array(js_["preDrive"]).reshape(48, 48)).sum())
            record("Sandpile", "the tab's fast load-time pour, 1500 centre grains", differ == 0,
                   f"{differ} cells differ of 2304")
            tab = js_["tab"]
            record("Sandpile", "the tab opens critical: 40,000 grains, mean height near 2.2", 2.1 < tab["meanHeight"] < 2.3,
                   f"mean height {tab['meanHeight']:.3f}, poured in {tab['ms']} ms")

    # ------------------------------------------------------ Gray-Scott
    if "grayScott" in js:
        js_ = js["grayScott"]
        w, h = js_["w"], js_["h"]
        lib = GrayScott((8, 8))
        same_constants = (lib.Du, lib.Dv, lib.f, lib.k) == (js_["dA"], js_["dB"], js_["f"], js_["k"])
        record("Gray-Scott", "default constants equal the app's", same_constants,
               f"library Du, Dv, f, k = {lib.Du}, {lib.Dv}, {lib.f}, {lib.k}; app {js_['dA']}, {js_['dB']}, {js_['f']}, {js_['k']}")
        gs = GrayScott((h, w), f=js_["f"], k=js_["k"], Du=js_["dA"], Dv=js_["dB"])
        gs.U = np.array(js_["initial"]["A"], dtype=np.float32).reshape(h, w).astype(float)
        gs.V = np.array(js_["initial"]["B"], dtype=np.float32).reshape(h, w).astype(float)

        def gap(which):
            return max(np.abs(gs.U - np.array(which["A"]).reshape(h, w)).max(), np.abs(gs.V - np.array(which["B"]).reshape(h, w)).max())

        gs.step()
        one = gap(js_["one"])
        for _ in range(200):
            gs.step()
        many = gap(js_["after201"])
        record("Gray-Scott", "one step from the same state", one < 1e-6, f"largest difference {one:.1e}")
        record("Gray-Scott", "201 steps from the same state", many < 1e-5, f"largest difference {many:.1e} (the app stores float32)")

    # ------------------------------------------------------- Arms race
    for js_ in js.get("arms", []):
        race = ArmsRace(20, 12, a=js_["a"], b=js_["b"], c=js_["a"], d=js_["b"], g=js_["g"], h=js_["g"])
        t, traj = race.run(min(24, js_["traj"][-1][0] + 1e-9), dt=0.05)
        worst = 0.0
        for tt, x, y in js_["traj"]:
            if tt <= t[-1] and np.isfinite([x, y]).all():
                i = int(np.argmin(np.abs(t - tt)))
                worst = max(worst, abs(traj[i, 0] - x), abs(traj[i, 1] - y))
        fp = richardson_fixed_point(js_["a"], js_["b"], js_["a"], js_["b"], js_["g"], js_["g"])
        fp_same = (fp is None and js_["fp"] is None) or (fp is not None and js_["fp"] is not None and np.allclose(fp, js_["fp"], atol=1e-9))
        outlook = richardson_outlook(js_["a"], js_["b"], js_["a"], js_["b"], js_["g"], js_["g"], 20, 12)
        record("Arms race", f"RK4 from (20, 12), a=c={js_['a']}, b=d={js_['b']}, g=h={js_['g']}",
               worst < 1e-9 and race.is_stable() == js_["stable"] and fp_same and outlook == js_["outlook"],
               f"largest trajectory difference {worst:.1e}; stable {race.is_stable()} in both; fixed point "
               f"{None if fp is None else np.round(fp, 4)}; {outlook} in the library, {js_['outlook']} in the app")

    # ------------------------------------------- Wealth and central bank
    if "wealth" in js:
        js_ = js["wealth"]
        eco = AssetExchange(js_["n"], seed=0)
        eco.rng = ReplayRng(*parse_trades(js_["draws"], js_["n"], js_["trades"] * js_["rounds"]))
        for _ in range(js_["rounds"]):
            eco.step(js_["trades"], advantage=js_["adv"], tax_rate=js_["tax"])
        diff = np.abs(eco.money - np.array(js_["final"])).max()
        record("Wealth", f"{js_['rounds']} x {js_['trades']} trades replayed, advantage {js_['adv']}, tax {js_['tax']}",
               diff < 1e-7 and abs(gini(eco.money) - js_["stats"]["gini"]) < 1e-5 and abs(eco.top_share(0.01) - js_["stats"]["top1"]) < 1e-9,
               f"largest difference in money {diff:.1e}; Gini {gini(eco.money):.6f} against {js_['stats']['gini']:.6f}; "
               f"top-1 % share {eco.top_share(0.01):.6f} against {js_['stats']['top1']:.6f}")

    if "bank" in js:
        js_ = js["bank"]
        eco = AssetExchange(js_["n"], seed=0)
        eco.rng = ReplayRng(*parse_trades(js_["draws"], js_["n"], js_["trades"]))
        eco.step(js_["trades"], advantage=0.5, tax_rate=0.15)
        diff = np.abs(np.array(js_["final"]) / js_["growth"] - eco.money).max()
        record("Bank", "one round replayed, advantage 0.5, tax 0.15",
               diff < 1e-7 and abs(gini(eco.money) - js_["gini"]) < 1e-5,
               f"largest difference {diff:.1e} before the growth factor; Gini {gini(eco.money):.6f} against {js_['gini']:.6f}")

    # ------------------------------------------------------ Forest fire
    if "fire" in js:
        js_ = js["fire"]
        n = js_["n"]
        fire = ForestFire((n, n), p_growth=js_["p"], f_ignite=js_["f"], seed=0)
        fire.grid = np.array(js_["initial"], dtype=np.uint8).reshape(n, n)
        fields = []

        def next_field(shape):
            return fields.pop(0)

        fire.rng = SimpleNamespace(random=next_field)
        for draws in js_["steps"]:
            flat = fire.grid.ravel()
            ign = np.full(n * n, 0.5)
            reg = np.full(n * n, 0.5)
            k = 0
            # the app draws once per empty cell (growth) and once per tree with no burning
            # neighbour (lightning); a tree next to a fire catches without a draw
            next_to_fire = (fire._fire_neighbours() > 0).ravel()
            for i in range(n * n):
                if flat[i] == 1 and not next_to_fire[i]:
                    ign[i] = draws[k]; k += 1
                elif flat[i] == 0:
                    reg[i] = draws[k]; k += 1
            assert k == len(draws), (k, len(draws))
            fields.extend([ign.reshape(n, n), reg.reshape(n, n)])
            fire.step()
        differ = int((fire.grid != np.array(js_["final"]).reshape(n, n)).sum())
        record("Fire", "64x64, 60 steps replayed, p=0.02, f=0.0003", differ == 0, f"{differ} cells differ of 4096")

    # ------------------------------------------------- Barabási–Albert
    if "network" in js:
        js_ = js["network"]
        n, m = js_["n"], js_["m"]
        # (a) the app's own numbers, through the growth rule one link at a time
        rng = ReplayRng(None, js_["draws"])
        edges = preferential_attachment(n, m, rng=rng)
        app_edges = [tuple(edge) for edge in js_["edges"]]
        app_degrees = np.bincount(np.array(app_edges).ravel(), minlength=n)
        record("Barabási-Albert", f"same triangle, {n} nodes, m={m}: {len(js_['draws'])} numbers replayed",
               edges == app_edges and rng.unit_at == len(js_["draws"]),
               f"edge lists {'identical' if edges == app_edges else 'DIFFERENT'}; largest degree {app_degrees.max()}, "
               f"mean {app_degrees.mean():.2f}, in both")
        # (b) the generator the notebooks use, against the app, as two distributions: the
        #     mean degrees of the biggest hubs, the next ranks and the rest
        count = len(js_["degreeProfiles"])
        start = nx.complete_graph(m + 1)
        library = np.array([np.sort([d for _, d in barabasi_albert(n, m, seed=s, initial_graph=start).degree()])[::-1] for s in range(count)])
        app = np.array(js_["degreeProfiles"])
        gaps = []
        for a, b in ((0, 5), (5, 20), (20, 60), (60, n)):
            lib, ap = library[:, a:b].mean(axis=1), app[:, a:b].mean(axis=1)
            gaps.append(abs(lib.mean() - ap.mean()) / np.sqrt(lib.var(ddof=1) / count + ap.var(ddof=1) / count))
        record("Barabási-Albert", f"networkx against the app: {count} networks each, degree profile",
               max(gaps) < 4, f"mean degrees of the 5 largest, next 15, next 40 and remaining {n - 60} nodes "
               f"at most {max(gaps):.2f} standard errors apart; largest hub {library[:, 0].mean():.1f} (networkx), {app[:, 0].mean():.1f} (app)")

    # ------------------------------------------------------------ Physarum
    # Jones's (2010) scheduler, as the app's tab runs it: one agent per cell, motor stage in a
    # random order, then the sensory stage, then the trail map. Replayed draw by draw.
    for key, what in (("physarum", "the tab's rules"),
                      ("physarum_adapt", "agents dividing and dying"),
                      ("physarum_torus_adapt", "agents dividing and dying on a torus"),
                      ("physarum_torus", "a torus with random removal")):
        if key not in js:
            continue
        js_ = js[key]
        set_ = js_["settings"]
        slime = Physarum(n_agents=js_["agents"], shape=(js_["h"], js_["w"]), food_sites=js_["food"],
                         sensor_angle=set_["sensor_angle"], rotation_angle=set_["rotation_angle"],
                         sensor_dist=set_["sensor_dist"], step_size=set_["step_size"], deposit=set_["deposit"],
                         decay=set_["decay"], diffuse=set_["diffuse"], food_release=set_["food_release"],
                         food_radius=set_["food_radius"], boundary="torus" if set_["torus"] else "wall",
                         population=set_["population"], divide_rate=set_["divide_rate"], die_rate=set_["die_rate"],
                         rich=set_["rich"], sparse=set_["sparse"], max_agents=max(set_["max_agents"], js_["agents"]))   # the app keeps 0 where the cap is not used
        slime.rng = ReplayRng(None, js_["draws"])
        slime.scatter()
        slime.run(js_["steps"])
        app = np.array(js_["final"], dtype=np.float32).reshape(js_["h"], js_["w"])
        trail = slime.field >= set_["deposit"]
        differ = int((trail != (app >= set_["deposit"])).sum())
        record("Physarum", f"{js_['agents']} agents, {js_['steps']} steps, {what}",
               differ == 0 and slime.rng.unit_at == len(js_["draws"]) and slime.n_agents == js_["agents_left"],
               f"{differ} trail cells differ of {int(trail.sum())}; largest field difference "
               f"{np.abs(slime.field - app).max():.1e}; {slime.n_agents} agents left (app {js_['agents_left']}); "
               f"all {len(js_['draws'])} random numbers used")

    # ------------------------------------------------------------- SIR
    if "sir" in js:
        js_ = js["sir"]
        graph = nx.Graph()
        graph.add_nodes_from(range(js_["n"]))
        graph.add_edges_from(map(tuple, js_["edges"]))

        def mean_size(vax, count):
            sizes = []
            for k in range(count):
                model = SIRNetwork(graph, beta=js_["beta"], gamma=js_["gamma"], seed=10_000 + k)
                model.state[list(vax)] = 2
                model.seed_infection(5)
                model.run(400)
                sizes.append(model.final_size)
            return float(np.mean(sizes)), float(np.std(sizes))

        for label, vax, js_stat in (("no doses", [], js_["none"]), ("15 best-connected", js_["targeted"], js_["targetedResult"]),
                                    ("15 at random", js_["random"], js_["randomResult"])):
            mean, sd = mean_size(vax, js_stat["count"])
            se = np.sqrt(sd ** 2 / js_stat["count"] + js_stat["sd"] ** 2 / js_stat["count"])
            gap_se = (mean - js_stat["mean"]) / se
            record("Epidemic", f"mean final size, {label}, {js_stat['count']} runs each", abs(gap_se) < 4,
                   f"library {mean:.4f} (sd {sd:.3f}) against app {js_stat['mean']:.4f} (sd {js_stat['sd']:.3f}): {gap_se:+.2f} standard errors")

    # ----------------------------------------------------------- Boids
    if "boids" in js:
        same = js["boids"]["sameInput"]
        flock = Boids(n_boids=same["n"], size=same["box"], seed=0)
        flock.positions = np.column_stack([same["initial"]["px"], same["initial"]["py"]])
        flock.velocities = np.column_stack([same["initial"]["vx"], same["initial"]["vy"]])
        flock.step()
        one = max(np.abs(flock.positions - np.column_stack([same["one"]["px"], same["one"]["py"]])).max(),
                  np.abs(flock.velocities - np.column_stack([same["one"]["vx"], same["one"]["vy"]])).max())
        record("Boids", "one step from the same 80 boids, same constants", one < 1e-3, f"largest difference {one:.1e} (the app stores float32)")
        big = same["magnified"]
        k = big["k"]
        mag = max(np.abs(flock.positions - np.column_stack([big["px"], big["py"]]) / k).max(),
                  np.abs(flock.velocities - np.column_stack([big["vx"], big["vy"]]) / k).max())
        record("Boids", f"the same step magnified {k}x, as on a big canvas", mag < 1e-3,
               f"largest difference {mag:.1e} in model units (separation used to fade as 1/scale^2)")
        defaults = js["boids"]["defaults"]
        record("Boids", "the tab's defaults: order parameter after 900 frames", defaults["orderAfter900"] > 0.85,
               f"{defaults['orderStart']:.2f} -> {defaults['orderAfter900']:.3f} for {defaults['n']} boids on a "
               f"{defaults['box'][0]}x{defaults['box'][1]} canvas (1.0 is one flock)")
        record("Boids", "the tab's defaults keep their spacing", defaults["spacing2250"] > 1.0,
               f"mean nearest-neighbour distance {defaults['spacing2250']:.2f} model units after 2,250 frames "
               f"at scale {defaults['scale']:.2f} (the library's flock settles at 1.62; 0.25 before 2026-12-21)")
    return rows


def check(quick=False):
    """Run everything and return the rows. `quick` shortens the stochastic comparison."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "web_models.json"
        js = run_node(out, sir_trials=60 if quick else None)
    return comparisons(js)


def main(argv):
    rows = check(quick="--quick" in argv)
    for row in rows:
        print(row)
    failed = [row for row in rows if not row.ok]
    print(f"\n{len(rows)} comparisons: {len(rows) - len(failed)} match, {len(failed)} differ")
    print("Not covered: the black-hole shader (it needs a GPU).")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
