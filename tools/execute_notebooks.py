"""Execute notebooks in place and verify the result.

Usage:  python tools/execute_notebooks.py                    (every notebook)
        python tools/execute_notebooks.py notebooks/05_black_holes.ipynb [more ...]
        python tools/execute_notebooks.py --timeout 90 notebooks/13_tipping_cascades.ipynb

Same engine as `jupyter nbconvert --execute --inplace` (nbclient), but
built for builds that have to be trustworthy:

- every code cell's running time is reported, so slow cells are visible
  instead of hidden behind one wall-clock number
- the notebook is written only if every cell ran without raising
- the checks from check_notebooks.py run afterwards, and the script
  exits non-zero on any error output, SyntaxWarning or unexecuted cell

Exit status is non-zero if any notebook fails, so it can gate a commit.

Known quirk: a cell that shows an ipywidgets `interact` control sometimes
waits out the whole per-cell timeout when run headlessly, then carries on
normally. `--timeout` bounds that wait; 90 to 150 s is usually enough
for every real cell.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.check_notebooks import NOTEBOOKS_DIR, problems  # noqa: E402

SLOW_CELL = 3.0   # seconds; slower cells are listed


def _seconds(cell) -> float | None:
    """Running time nbclient recorded for one executed cell."""
    timing = cell.get("metadata", {}).get("execution", {})
    start, end = timing.get("iopub.execute_input"), timing.get("iopub.status.idle")
    if not start or not end:
        return None
    parse = lambda stamp: datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    return (parse(end) - parse(start)).total_seconds()


def first_line(cell) -> str:
    return next((line for line in cell.source.splitlines() if line.strip()), "")


def execute(path: Path, timeout: int) -> bool:
    """Run one notebook in place. Returns True if every cell ran."""
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(
        notebook, timeout=timeout, kernel_name="python3",
        resources={"metadata": {"path": str(path.parent)}},
    )
    tick = time.time()
    try:
        client.execute()
    except Exception as error:      # CellExecutionError, DeadKernelError, ...
        print(f"FAIL  {path.name}: {type(error).__name__}: {str(error).strip()[:300]}")
        return False
    nbformat.write(notebook, path)
    print(f"ok    {path.name}  ({time.time() - tick:.1f} s)")
    for index, cell in enumerate(notebook.cells):
        seconds = _seconds(cell)
        if cell.cell_type == "code" and seconds is not None and seconds >= SLOW_CELL:
            print(f"        {seconds:6.1f} s  cell {index}: {first_line(cell)[:60]}")
    return True


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("notebooks", nargs="*", help="notebook files (default: all of them)")
    parser.add_argument("--timeout", type=int, default=150,
                        help="seconds allowed per cell (default 150)")
    args = parser.parse_args(argv)

    paths = [Path(p) for p in args.notebooks] or sorted(NOTEBOOKS_DIR.glob("*.ipynb"))
    failed: list[str] = []
    tick = time.time()
    for path in paths:
        if not execute(path, args.timeout):
            failed.append(path.name)
    for path in paths:
        if path.name in failed:
            continue
        for issue in problems(path):
            print(f"FAIL  {path.name}: {issue}")
            failed.append(path.name)
            break
    print(f"{len(paths) - len(failed)} of {len(paths)} notebooks executed and verified "
          f"in {time.time() - tick:.0f} s")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
