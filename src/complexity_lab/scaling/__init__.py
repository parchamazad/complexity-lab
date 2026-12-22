"""Scaling laws — the empirical fingerprints of complex systems.

power_laws
    Log-log fitting utilities: power-law fits, rank–size (Zipf) slopes
    and survival-function exponents, with their pitfalls.
yule_simon
    The rich-get-richer generative process: how scale-free group-size
    distributions (Zipf's law) emerge from preferential attachment in
    language, cities and firms.
datasets
    A loader for real measurements. No "real-world" tables are bundled.
"""

from complexity_lab.scaling.datasets import load_csv
from complexity_lab.scaling.power_laws import ccdf_exponent, power_law_fit, zipf_exponent
from complexity_lab.scaling.yule_simon import yule_simon, yule_tail_exponent

__all__ = [
    "ccdf_exponent",
    "load_csv",
    "power_law_fit",
    "yule_simon",
    "yule_tail_exponent",
    "zipf_exponent",
]
