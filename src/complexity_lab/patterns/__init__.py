"""Pattern formation: nature's self-drawing artists.

physarum
    Slime-mold trails — Jones's (2010) agents depositing and following a
    pheromone field weave a connected mesh whether there is food or not;
    constant food sources pull the mesh through them. The lab's first rules,
    which thinned to a few straight trails and never reached the food, are
    kept as ``rules="trail"``.
physarum_flow
    Tero, Kobayashi and Nakagaki's (2007) tubes — flux keeps a tube open,
    idleness closes it, and the network thins to short routes between
    the food. Which routes survive at μ > 1 can depend on the starting
    conductivities, so they are short, not always the shortest.
reaction_diffusion
    Gray-Scott reaction-diffusion (Gray & Scott 1983): spots and
    stripes grow from seeded drops (Pearson 1993), Turing's 1952 idea
    in spirit.
ant_trails
    Ant pheromone trails — stigmergy (Grassé 1959): the trail *is* the algorithm.
dla
    Diffusion-limited aggregation (Witten & Sander 1981) — a branching
    fractal grown by random walkers that stick where they touch.
"""

from complexity_lab.patterns.ant_trails import AntTrails
from complexity_lab.patterns.dla import DLA
from complexity_lab.patterns.physarum import Physarum, trail_history
from complexity_lab.patterns.physarum_flow import physarum_flow
from complexity_lab.patterns.reaction_diffusion import GrayScott

__all__ = ["AntTrails", "DLA", "Physarum", "trail_history", "physarum_flow", "GrayScott"]
