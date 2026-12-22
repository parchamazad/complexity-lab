"""Sweep Jones's (2010) parameters and record what joins the food sites.

    python tools/physarum_sweep.py                    (243 settings x 5 seeds, 6,000 steps: about 25 minutes on 18 cores)
    python tools/physarum_sweep.py --workers 8
    python tools/physarum_sweep.py --from results.jsonl   (collect a finished run instead of growing the colonies again)

Every setting of ``complexity_lab.patterns.physarum_sweep.settings()`` (sensor angle,
rotation angle, sensor offset, deposit and decay, three values of each: the first four
across the ranges Jones publishes, the deposit at half, once and twice his usual value,
for which he gives no range) is grown on five seeds for 6,000 steps in the box notebook 09
measures, with everything else at the colony's defaults. For each setting and each of
t = 1,000, 3,000 and 6,000 this records the share of food-site pairs joined by a
connected trail, the number of seeds with every pair joined, and the trail's median length
against the minimum spanning tree of the sites.
The result is written to src/complexity_lab/patterns/physarum_sweep.json, which
notebook 09 reads back.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from complexity_lab.patterns.physarum import trail_history  # noqa: E402
from complexity_lab.patterns import physarum_sweep  # noqa: E402

OUT = ROOT / "src" / "complexity_lab" / "patterns" / "physarum_sweep.json"


def grow(job):
    setting, colony, seed = job
    history, _ = trail_history(seed, steps=max(physarum_sweep.TIMES), every=1000, **colony)
    return setting, seed, history


def collect(runs):
    """``(setting, seed, history)`` triples, however they were grown, into the sweep's record."""
    by_setting = {}
    for setting, seed, history in runs:
        by_setting.setdefault(setting, []).append({row["t"]: row for row in history})
    results = {}
    for setting, levels, _ in physarum_sweep.settings():
        seeds = by_setting.get(setting, [])
        row = {"levels": levels, "seeds": len(seeds)}
        for key in ("linked", "whole", "ratio"):
            row[key] = []
        for t in physarum_sweep.TIMES:
            at = [seed[t] for seed in seeds if t in seed]
            if at:
                row["linked"].append(round(float(np.mean([r["linked"] for r in at])), 4))
                row["whole"].append(int(sum(r["joined"] == r["pairs"] for r in at)))
                row["ratio"].append(round(float(np.median([r["ratio"] for r in at])), 3))
            else:
                for key in ("linked", "whole", "ratio"):
                    row[key].append(None)
        results[setting] = row
    return {"levels": physarum_sweep.LEVELS, "times": list(physarum_sweep.TIMES), "seeds": physarum_sweep.SEEDS,
            "book": physarum_sweep.BOOK, "typical": physarum_sweep.TYPICAL, "results": results}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--workers", type=int, default=18)
    parser.add_argument("--from", dest="source", type=Path, help="a .jsonl file of [setting, seed, history] lines to collect")
    args = parser.parse_args(argv)
    started = time.time()
    if args.source:
        runs = [tuple(json.loads(line)) for line in args.source.read_text().splitlines() if line.strip()]
    else:
        jobs = [(setting, dict(physarum_sweep.BOOK, **colony), seed)
                for setting, _, colony in physarum_sweep.settings() for seed in range(physarum_sweep.SEEDS)]
        with Pool(args.workers) as pool:
            runs = pool.map(grow, jobs, chunksize=1)
    sweep = collect(runs)
    OUT.write_text(json.dumps(sweep, indent=1) + "\n")
    print(f"{len(sweep['results'])} settings x {physarum_sweep.SEEDS} seeds in {time.time() - started:.0f} s -> {OUT}")


if __name__ == "__main__":
    main()
