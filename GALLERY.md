# Gallery

Every animation and still the notebooks produce. The files are in `outputs/`;
regenerate them by running the notebooks (`python tools/execute_notebooks.py`)
and rebuild this index with `python tools/make_gallery.py`.

## Cellular automata

![game_of_life_gun.gif](outputs/game_of_life_gun.gif)

*Conway's Game of Life: the Gosper glider gun, 36 cells that emit a glider every 30 generations.*

![langtons_ant.gif](outputs/langtons_ant.gif)

*Langton's ant: about 10,000 disordered steps, then a repeating diagonal highway.*

## Chaos & fractals

![lorenz_attractor.gif](outputs/lorenz_attractor.gif)

*The Lorenz attractor rotating in 3D.*

![mandelbrot_zoom.gif](outputs/mandelbrot_zoom.gif)

*Mandelbrot zoom into seahorse valley.*

## Agent-based models

![boids.gif](outputs/boids.gif)

*Boids flocking under three local rules, with no leader.*

![wator.gif](outputs/wator.gif)

*Wa-Tor predators and prey: sharks (red) and fish (teal).*

![schelling.gif](outputs/schelling.gif)

*Schelling segregation: a mild individual preference produces strongly separated groups.*

## Networks & epidemics

![sir_network.gif](outputs/sir_network.gif)

*An SIR epidemic on a scale-free network, with infected nodes in red.*

![small_world_rewiring.gif](outputs/small_world_rewiring.gif)

*Watts-Strogatz rewiring: a few random edges shorten the ring's distances.*

## Criticality

![forest_fire.gif](outputs/forest_fire.gif)

*Forest-fire model: trees grow (teal), lightning strikes and fire spreads (red).*

## Patterns

![physarum.gif](outputs/physarum.gif)

*Physarum, Jones's (2010) agents: a connected mesh of trails, food or no food. The five food sources (rings) pull the mesh through them and stay on it to the last frame (t = 5,460), but the network is not shaped by the food. The efficient networks of Tero et al. (2010) come from the tube model (`complexity_lab.patterns.physarum_flow`), which has no animation here.*

## Black holes

![black_hole_80.png](outputs/black_hole_80.png)

*Schwarzschild black hole with accretion disk at 80°: lensed far side, photon ring, Doppler beaming.*

![black_hole_orbit.gif](outputs/black_hole_orbit.gif)

*Camera orbiting the black hole at a fixed inclination.*
