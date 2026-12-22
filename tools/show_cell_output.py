"""Print the text output of executed notebook cells, without opening Jupyter.

Usage:  python tools/show_cell_output.py notebooks/06_phase_diagrams.ipynb feigenbaum cluster

Shows every code cell whose source contains any of the keywords, with its
text output (and any error). A quick way to read what a notebook actually
printed — the numbers that its prose is supposed to describe.

Options:
  --figures DIR   also save each matching cell's figures as PNG files in DIR
"""

from __future__ import annotations

import argparse
import base64
import json
import re
from pathlib import Path

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def matching_cells(path: str | Path, keywords: list[str]):
    notebook = json.loads(Path(path).read_text(encoding="utf-8"))
    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        if not keywords or any(keyword in source for keyword in keywords):
            yield index, source, cell.get("outputs", [])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("notebook")
    parser.add_argument("keyword", nargs="*", help="only cells whose source contains this")
    parser.add_argument("--figures", metavar="DIR", help="save matching cells' figures as PNGs here")
    args = parser.parse_args()

    first_line = lambda source: next((line for line in source.splitlines() if line.strip()), "")
    for index, source, outputs in matching_cells(args.notebook, args.keyword):
        print(f"--- cell {index}: {first_line(source)[:80]}")
        texts, figures, errors = [], 0, []
        for out in outputs:
            if out.get("output_type") == "stream":
                texts.append("".join(out.get("text", "")))
            elif out.get("output_type") == "error":
                errors.append(f"{out.get('ename')}: {out.get('evalue')}")
            elif "image/png" in out.get("data", {}) and args.figures:
                target = Path(args.figures) / f"{Path(args.notebook).stem}_cell{index}_{figures}.png"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(base64.b64decode(out["data"]["image/png"]))
                figures += 1
                texts.append(f"[figure saved to {target}]\n")
        body = "".join(texts).strip()
        print(ANSI.sub("", body) if body else "(no printed output)")
        for error in errors:
            print(f"ERROR {error}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
