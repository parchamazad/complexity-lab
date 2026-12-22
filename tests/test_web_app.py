"""The web app's JavaScript models agree with the Python library on the same inputs.

Runs ``tools/check_web_app.py``: the app's own functions are executed in Node and their
results are recomputed here (stochastic models with the very random numbers the app drew).
About 70 seconds; needs ``node``.
"""

import shutil

import pytest

from tools.check_web_app import check

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


def test_every_model_in_the_web_app_matches_the_library():
    # Regression: before 2026-11-30 the library's Gray-Scott used different diffusion
    # constants from the app's, the app's boids never flocked (order parameter 0.08), the
    # library's "separation" pulled boids together, and the app's top-1 % share left one
    # of the richest out of the group.
    failing = [str(row) for row in check(quick=True) if not row.ok]
    assert not failing, "\n".join(failing)
