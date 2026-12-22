"""Check executed notebooks for problems that `nbconvert --execute` does not report.

Usage:  python tools/check_notebooks.py [path/to/notebook.ipynb ...]
        (no arguments: every notebook in notebooks/)

A cell can fail while its figure is being displayed. Execution then
continues, nbconvert exits 0 and prints "Writing ...", and the saved
notebook carries a traceback. That is how a broken heatmap survived every
"all notebooks executed" check in this project. This script fails on:

- any error output in any cell,
- any SyntaxWarning printed by a cell,
- any code cell that was never executed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

NOTEBOOKS_DIR = Path(__file__).resolve().parents[1] / "notebooks"


def problems(path: str | Path) -> list[str]:
    """Human-readable problems found in one executed notebook (empty if clean)."""
    nb = json.loads(Path(path).read_text(encoding="utf-8"))
    found: list[str] = []
    for i, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") != "code":
            continue
        for out in cell.get("outputs", []):
            if out.get("output_type") == "error":
                message = str(out.get("evalue", "")).replace("\n", " ")[:90]
                found.append(f"cell {i}: {out.get('ename')}: {message}")
            if out.get("output_type") == "stream" and "SyntaxWarning" in "".join(out.get("text", "")):
                found.append(f"cell {i}: SyntaxWarning (probably LaTeX in a non-raw string)")
        if cell.get("execution_count") is None:
            found.append(f"cell {i}: code cell was never executed")
    return found


def main(argv: list[str]) -> int:
    paths = [Path(a) for a in argv] or sorted(NOTEBOOKS_DIR.glob("*.ipynb"))
    total = 0
    for path in paths:
        issues = problems(path)
        total += len(issues)
        print(f"{'FAIL' if issues else 'ok  '}  {path.name}")
        for issue in issues:
            print(f"       {issue}")
    print(f"{len(paths)} notebooks checked, {total} problems")
    return 1 if total else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
