"""Build GALLERY.md, an index of every animation and still.

Usage:  .venv/bin/python tools/make_gallery.py

Scans outputs/ and writes a markdown gallery with captions. The pictures
it shows are tracked in git, and running the notebooks rewrites them: rerun
this afterwards.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
GALLERY = ROOT / "GALLERY.md"

CAPTIONS: dict[str, str] = {
    "game_of_life_gun.gif": "Conway's Game of Life: the Gosper glider gun, 36 cells that emit a glider every 30 generations.",
    "langtons_ant.gif": "Langton's ant: about 10,000 disordered steps, then a repeating diagonal highway.",
    "lorenz_attractor.gif": "The Lorenz attractor rotating in 3D.",
    "mandelbrot_zoom.gif": "Mandelbrot zoom into seahorse valley.",
    "boids.gif": "Boids flocking under three local rules, with no leader.",
    "wator.gif": "Wa-Tor predators and prey: sharks (red) and fish (teal).",
    "schelling.gif": "Schelling segregation: a mild individual preference produces strongly separated groups.",
    "sir_network.gif": "An SIR epidemic on a scale-free network, with infected nodes in red.",
    "small_world_rewiring.gif": "Watts-Strogatz rewiring: a few random edges shorten the ring's distances.",
    "forest_fire.gif": "Forest-fire model: trees grow (teal), lightning strikes and fire spreads (red).",
    "black_hole_80.png": "Schwarzschild black hole with accretion disk at 80°: lensed far side, photon ring, Doppler beaming.",
    "black_hole_orbit.gif": "Camera orbiting the black hole at a fixed inclination.",
    "physarum.gif": "Physarum, Jones's (2010) agents: a connected mesh of trails, food or no food. The five food sources (rings) pull the mesh through them and stay on it to the last frame (t = 5,460), but the network is not shaped by the food. The efficient networks of Tero et al. (2010) come from the tube model (`complexity_lab.patterns.physarum_flow`), which has no animation here.",
}

SECTION_ORDER = [
    ("Cellular automata", ["game_of_life_gun.gif", "langtons_ant.gif"]),
    ("Chaos & fractals", ["lorenz_attractor.gif", "mandelbrot_zoom.gif"]),
    ("Agent-based models", ["boids.gif", "wator.gif", "schelling.gif"]),
    ("Networks & epidemics", ["sir_network.gif", "small_world_rewiring.gif"]),
    ("Criticality", ["forest_fire.gif"]),
    ("Patterns", ["physarum.gif"]),
    ("Black holes", ["black_hole_80.png", "black_hole_orbit.gif"]),
]


def main() -> None:
    files = sorted(p.name for p in OUT.glob("*") if p.suffix in (".gif", ".png"))
    known = {name for _, names in SECTION_ORDER for name in names if name in files}
    extra = [f for f in files if f not in known]

    lines = [
        "# Gallery",
        "",
        "Every animation and still the notebooks produce. The files are in `outputs/`;",
        "regenerate them by running the notebooks (`python tools/execute_notebooks.py`)",
        "and rebuild this index with `python tools/make_gallery.py`.",
        "",
    ]
    for section, names in SECTION_ORDER:
        present = [n for n in names if n in files]
        if not present:
            continue
        lines += [f"## {section}", ""]
        for name in present:
            caption = CAPTIONS.get(name, "")
            lines += [f"![{name}](outputs/{name})", ""]
            if caption:
                lines += [f"*{caption}*", ""]
    if extra:
        lines += ["## More", ""]
        for name in extra:
            lines += [f"![{name}](outputs/{name})", "", f"*{CAPTIONS.get(name, name)}*", ""]
    GALLERY.write_text("\n".join(lines))
    print(f"wrote {GALLERY} with {len(files)} files")


if __name__ == "__main__":
    main()
