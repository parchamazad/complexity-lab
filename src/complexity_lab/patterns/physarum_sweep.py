"""The parameter sweep behind notebook 09's account of what joins the food sites.

Jones (2010) publishes ranges for most of his parameters: the sensor angle and
the rotation angle were each swept from 0 to 180 degrees in 22.5-degree steps
(his typical values are 22.5 or 45 and 45), the sensor offset runs from 3 to 25
in his figures (9 typical), and the trail decay from 0.0001 to 0.5 in his
Figure 12 (0.1 typical). For the deposit he gives only the typical value, 5.
``settings()`` crosses three values of each of the five: the first four inside
those ranges, the deposit at half, once and twice his value.

``tools/physarum_sweep.py`` grows five seeds of every setting for 6,000 steps
and writes what it found next to this file; ``load()`` reads it back.
"""

from __future__ import annotations

import json
from importlib import resources
from itertools import product
from math import pi

DEGREE = pi / 180

FACTORS = ("sensor_angle", "rotation_angle", "sensor_dist", "deposit", "decay")
LEVELS = {
    "sensor_angle": ("22.5°", "45°", "67.5°"),
    "rotation_angle": ("22.5°", "45°", "67.5°"),
    "sensor_dist": ("5", "9", "15"),
    "deposit": ("2.5", "5", "10"),
    "decay": ("0.05", "0.1", "0.2"),
}
VALUES = {
    "sensor_angle": (22.5 * DEGREE, 45 * DEGREE, 67.5 * DEGREE),
    "rotation_angle": (22.5 * DEGREE, 45 * DEGREE, 67.5 * DEGREE),
    "sensor_dist": (5.0, 9.0, 15.0),
    "deposit": (2.5, 5.0, 10.0),
    "decay": (0.05, 0.1, 0.2),
}
TIMES = (1000, 3000, 6000)
SEEDS = 5
BOOK = {"shape": (200, 200), "n_agents": 2000}     # the box notebook 09 measures; one agent in twenty cells
TYPICAL = {"sensor_angle": "45°", "rotation_angle": "45°", "sensor_dist": "9", "deposit": "5", "decay": "0.1"}


def name(levels: dict) -> str:
    """A setting's name from its levels, one per factor in ``FACTORS`` order."""
    return "_".join(f"{factor}={levels[factor]}" for factor in FACTORS)


def settings():
    """Every combination of the levels: ``(name, levels, colony settings)``, 243 in all."""
    for values in product(*VALUES.values()):
        levels = {factor: LEVELS[factor][VALUES[factor].index(value)] for factor, value in zip(FACTORS, values)}
        yield name(levels), levels, dict(zip(FACTORS, values))


def load() -> dict:
    """What the last sweep found: the levels, the times, and for every setting the share of
    food pairs joined at each time, how many seeds had every pair joined, and the trail's
    median length against the minimum spanning tree of the sites."""
    with resources.files(__package__).joinpath("physarum_sweep.json").open() as handle:
        return json.load(handle)
