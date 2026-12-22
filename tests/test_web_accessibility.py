"""The web app works from the keyboard, can be paused, and respects reduced motion.

Runs ``tools/web_page_checks.js``: the real page in headless Chrome, with real key presses.
About 15 seconds; needs ``node`` (22 or later) and Chrome or Chromium.
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHROME = os.environ.get("CHROME") or next(
    filter(None, map(shutil.which, ("google-chrome", "chromium", "chromium-browser"))), None
)

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None or CHROME is None, reason="node or Chrome is not installed"
)


def test_the_page_can_be_paused_and_used_without_a_mouse():
    # Regression: before 2026-12-21 every canvas needed a mouse, only two tabs could be paused,
    # and the page ignored prefers-reduced-motion.
    run = subprocess.run(
        ["node", str(ROOT / "tools" / "web_page_checks.js")],
        capture_output=True, text=True, timeout=300, env={**os.environ, "CHROME": CHROME},
    )
    assert run.returncode == 0, run.stderr
    results = json.loads(run.stdout)
    assert len(results) == 26
    failing = [f"{name}: {why}" for name, why in results.items() if why is not True]
    assert not failing, "\n".join(failing)
