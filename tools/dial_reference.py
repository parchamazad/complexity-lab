"""Run a notebook dial's callback headlessly and capture the figure it draws.

A dial (an ipywidgets ``interact`` cell) swallows any exception raised by its callback
and prints the traceback inside the widget, so executing a notebook says nothing about
whether the dial works. This module runs the callback directly.

    python tools/dial_reference.py 07 9 "avalanche_demo(n_grains=4000)" out.png

``preamble(notebook)`` starts a kernel, executes the notebook's code cells up to its last
dial with the ``interact(...)`` calls removed (plus any later ``%matplotlib widget``, which
switches the backend) and returns the kernel with a description of every dial.
``call(kernel, "name(arg=value)")`` runs one callback and returns the figure.
"""
from __future__ import annotations

import base64
import json
import re
import sys
import time
from pathlib import Path

from jupyter_client.manager import start_new_kernel

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"

CAPTURE = """
import base64, io, json, matplotlib, matplotlib.pyplot as plt
fig = plt.gcf()
buf = io.BytesIO()
fig.savefig(buf, format="png", dpi=fig.dpi, facecolor=fig.get_facecolor())
print("__CAPTURE__" + json.dumps({"backend": matplotlib.get_backend(), "png": base64.b64encode(buf.getvalue()).decode()}))
plt.close("all")
"""


class Kernel:
    """A kernel with a blocking client; ``run`` returns what a cell displayed."""

    def __init__(self):
        self.manager, self.client = start_new_kernel(kernel_name="python3")

    def run(self, code, timeout=900):
        message_id = self.client.execute(code, allow_stdin=False)
        pngs, text, errors = [], [], []
        while True:
            message = self.client.get_iopub_msg(timeout=timeout)
            if message["parent_header"].get("msg_id") != message_id:
                continue
            kind, content = message["msg_type"], message["content"]
            if kind == "stream":
                text.append(content["text"])
            elif kind in ("display_data", "execute_result") and "image/png" in content.get("data", {}):
                pngs.append(content["data"]["image/png"])
            elif kind == "error":
                errors.append("".join(content["traceback"]))
            elif kind == "status" and content["execution_state"] == "idle":
                break
        return pngs, "".join(text), errors

    def stop(self):
        self.client.stop_channels()
        self.manager.shutdown_kernel(now=True)


def has_interact(source):
    return re.search(r"^interact\(", source, re.M) is not None


def without_interact(source):
    """The cell's code with the interact(...) call removed."""
    kept, skipping = [], False
    for line in source.split("\n"):
        if not skipping and line.startswith("interact("):
            skipping = not line.rstrip().endswith(");")
            continue
        if skipping:
            skipping = not line.rstrip().endswith(");")
            continue
        kept.append(line)
    return "\n".join(kept)


def dial_controls(source):
    """(callback name, [(kwarg, widget kind, options)]) from a dial cell.

    The options are the widget's keyword arguments as numbers (``value``, ``min``,
    ``max``, ``step``, ``base``); a SelectionSlider also gets its ``options`` list.
    """
    match = re.search(r"^interact\(\s*(\w+)\s*,(.*)\);\s*$", source, re.S | re.M)
    name, body = match.group(1), match.group(2)
    controls = []
    for kw in re.finditer(r"(\w+)\s*=\s*widgets\.(\w+)\(", body):
        label, kind = kw.group(1), kw.group(2)
        depth, i = 1, kw.end()
        while depth:                                    # find the widget's own closing bracket
            depth += {"(": 1, ")": -1}.get(body[i], 0)
            i += 1
        args = body[kw.end():i - 1]
        opts = {a.group(1): float(a.group(2)) for a in re.finditer(r"(\w+)\s*=\s*(-?[0-9.]+(?:e-?[0-9]+)?)", args)}
        if kind == "SelectionSlider":
            opts["options"] = [int(v) for v in re.search(r"options\s*=\s*\[([^\]]*)\]", args).group(1).split(",")]
        controls.append((label, kind, opts))
    return name, controls


def dial_cells(notebook):
    """{cell index: (callback, controls)} for every dial in the notebook."""
    cells = json.loads((NOTEBOOKS / f"{notebook}.ipynb").read_text(encoding="utf-8"))["cells"]
    return {i: dial_controls(source) for i, cell in enumerate(cells)
            if cell["cell_type"] == "code" and has_interact(source := "".join(cell["source"]))}


def preamble(notebook):
    """A kernel with everything the notebook's dials need already executed."""
    cells = json.loads((NOTEBOOKS / f"{notebook}.ipynb").read_text(encoding="utf-8"))["cells"]
    code = [(i, "".join(c["source"])) for i, c in enumerate(cells) if c["cell_type"] == "code"]
    last_dial = max(i for i, source in code if has_interact(source))
    kernel = Kernel()
    for i, source in code:
        if i > last_dial:
            break
        source = without_interact(source) if has_interact(source) else source
        if source.strip():
            kernel.run(source)
    if any("%matplotlib widget" in source for i, source in code if i > last_dial):
        kernel.run("%matplotlib widget")
    return kernel


def call(kernel, call_string):
    """Run one callback; returns {'png': bytes | None, 'errors': [str]}."""
    pngs, text, errors = kernel.run(call_string + "\n" + CAPTURE)
    found = re.search(r"__CAPTURE__(\{.*\})", text)
    if errors:
        return {"png": None, "errors": errors}
    if pngs:
        # the inline backend shows exactly these bytes
        return {"png": base64.b64decode(pngs[-1]), "errors": []}
    if found:                                        # an interactive (ipympl) figure: its canvas
        return {"png": base64.b64decode(json.loads(found.group(1))["png"]), "errors": []}
    return {"png": None, "errors": []}


def all_dials():
    """[(notebook stem, cell index, callback, controls)] for every dial in every notebook."""
    found = []
    for path in sorted(NOTEBOOKS.glob("*.ipynb")):
        for index, (callback, controls) in dial_cells(path.stem).items():
            found.append((path.stem, index, callback, controls))
    return found


if __name__ == "__main__":
    notebook, index, call_string, out = sys.argv[1:5]
    started = time.time()
    kernel = preamble(notebook)
    result = call(kernel, call_string)
    kernel.stop()
    if result["errors"]:
        print(result["errors"][-1])
        raise SystemExit(1)
    Path(out).write_bytes(result["png"])
    print(f"wrote {out} ({time.time() - started:.0f} s including the notebook's preamble)")
