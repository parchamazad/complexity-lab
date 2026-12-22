"""The Yule-Simon process — rich get richer, and Zipf's law appears.

Words, cities, firms, web links: their size distributions are close to
Zipf's law (size ∝ rank⁻¹). Simon (1955) showed one mechanism suffices:
growth by addition, where each new arrival joins an existing group chosen
proportionally to its size with probability 1−p, or founds a new group
with probability p.

What comes out (for n items, in the tail):

- the number of groups of size ≥ s falls off as s^(−1/(1−p));
- equivalently, the rank–size slope tends to 1 − p.

So Zipf's law — rank–size slope 1 — is the limit p → 0, a trickle of
innovation on top of overwhelming rich-get-richer. At fixed n and very
small p the first group absorbs almost everything (winner-take-all),
which is a finite-sample effect, not part of the law.

This is the same preferential attachment as the Barabási-Albert network
(notebook 04) — seen in quantities instead of edges.
"""

from __future__ import annotations

import numpy as np


def yule_rank_slope(p_new: float) -> float:
    """Asymptotic rank–size slope of the Yule-Simon process, 1 − p_new."""
    if not 0.0 <= p_new <= 1.0:
        raise ValueError("p_new must be in [0, 1]")
    return 1.0 - p_new


def yule_tail_exponent(p_new: float) -> float:
    """Asymptotic exponent a in P(group size ≥ s) ∝ s^(−a): 1/(1 − p_new)."""
    if not 0.0 <= p_new < 1.0:
        raise ValueError("p_new must be in [0, 1)")
    return 1.0 / (1.0 - p_new)


def yule_simon(n_items: int = 20000, p_new: float = 0.05, seed: int | None = None) -> np.ndarray:
    """Grow n_items copies under rich-get-richer selection.

    Returns the group-size array (one entry per distinct group), sorted
    descending. ``p_new`` is the probability each arrival founds a new
    group; otherwise it joins a group chosen ∝ current size.
    """
    if not 0.0 < p_new <= 1.0:
        raise ValueError("p_new must be in (0, 1]")
    if n_items < 1:
        raise ValueError("n_items must be at least 1")
    rng = np.random.default_rng(seed)
    # Urn trick: the urn holds one entry per existing copy; picking a
    # uniform entry samples groups ∝ size in O(1).
    urn = [0]
    next_id = 1
    for _ in range(n_items - 1):
        if rng.random() < p_new:
            urn.append(next_id)
            next_id += 1
        else:
            urn.append(urn[rng.integers(0, len(urn))])
    return np.sort(np.bincount(np.array(urn)))[::-1]
