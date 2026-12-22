"""The committed notebooks themselves are part of the deliverable: check them.

A cell can raise while its figure is displayed; execution continues,
nbconvert exits 0, and the saved notebook carries a traceback. Exactly
that hid a broken heatmap in notebook 06 through several releases that
were reported as "all notebooks executed".
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:          # `pytest` does not add the project root itself
    sys.path.insert(0, str(ROOT))

from tools.check_notebooks import problems  # noqa: E402

NOTEBOOKS = ROOT / "notebooks"


def test_every_notebook_is_present_and_clean():
    paths = sorted(NOTEBOOKS.glob("*.ipynb"))
    assert len(paths) == 18, [p.name for p in paths]
    bad = {p.name: issues for p in paths if (issues := problems(p))}
    assert not bad, json.dumps(bad, indent=2)


def test_checker_catches_errors_warnings_and_unexecuted_cells(tmp_path):
    def notebook(cell):
        return {"cells": [{"cell_type": "markdown", "metadata": {}, "source": "# hi"}, cell]}

    good = {"cell_type": "code", "metadata": {}, "source": "1", "execution_count": 1,
            "outputs": [{"output_type": "execute_result", "execution_count": 1,
                         "data": {"text/plain": ["1"]}, "metadata": {}}]}
    err = {"cell_type": "code", "metadata": {}, "source": "1", "execution_count": 2,
           "outputs": [{"output_type": "error", "ename": "ValueError", "evalue": "bad", "traceback": []}]}
    warn = {"cell_type": "code", "metadata": {}, "source": "1", "execution_count": 3,
            "outputs": [{"output_type": "stream", "name": "stderr", "text": ['SyntaxWarning: "\\p"']}]}
    unexecuted = {"cell_type": "code", "metadata": {}, "source": "1", "execution_count": None, "outputs": []}

    def write(name, cell):
        path = tmp_path / name
        path.write_text(json.dumps(notebook(cell)))
        return path

    assert problems(write("good.ipynb", good)) == []
    assert len(problems(write("err.ipynb", err))) == 1
    assert "SyntaxWarning" in problems(write("warn.ipynb", warn))[0]
    assert "never executed" in problems(write("unexecuted.ipynb", unexecuted))[0]
