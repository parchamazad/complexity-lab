"""Every dial's callback runs without error and changes its figure.

A dial (an ipywidgets ``interact`` cell) swallows exceptions raised by its callback and
prints the traceback inside the widget, so an executed notebook can hide a dial that has
never worked. (Notebook 07's avalanche dial was one: ``avalanche_sizes`` is a list and the
callback indexed it as an array.)

Each dial test starts a kernel, runs the notebook's preamble and calls the callback at its
defaults, then with each control at its minimum and maximum. The call must not raise, must
draw a figure, and at least one setting must draw something different from the default.

The preambles are the notebooks' own cells, so the dial tests take about six minutes and
wait for an environment variable:

    COMPLEXITY_LAB_SLOW=1 pytest tests/test_dials.py

The toy tests (every cell that switches to the widget backend) take a few seconds and run
with the rest of the suite.
"""

import json
import os

import pytest

from tools.dial_reference import NOTEBOOKS, Kernel, all_dials, call, preamble

slow = pytest.mark.skipif(not os.environ.get("COMPLEXITY_LAB_SLOW"),
                          reason="slow: runs every notebook's preamble in a kernel (set COMPLEXITY_LAB_SLOW=1)")

DIALS = all_dials()
KERNELS = {}


def kernel_for(notebook):
    if notebook not in KERNELS:
        KERNELS[notebook] = preamble(notebook)
    return KERNELS[notebook]


def pytest_sessionfinish(session, exitstatus):
    for kernel in KERNELS.values():
        kernel.stop()


def settings(callback, controls):
    """[(description, call)]: the defaults, then each control at its minimum and maximum."""
    yield "defaults", f"{callback}()"
    for label, kind, opts in controls:
        if kind == "Checkbox":
            yield f"{label}=True", f"{callback}({label}=True)"
        elif kind == "SelectionSlider":
            for value in sorted({opts["options"][0], opts["options"][-1]}):
                yield f"{label}={value}", f"{callback}({label}={value!r})"
        elif kind == "FloatLogSlider":           # min and max are exponents
            for which in ("min", "max"):
                yield f"{label} at {which}", f"{callback}({label}={opts['base'] ** opts[which]!r})"
        elif kind == "IntSlider":               # an integer slider supplies whole numbers
            for which in ("min", "max"):
                yield f"{label} at {which}", f"{callback}({label}={int(opts[which])!r})"
        else:
            for which in ("min", "max"):
                yield f"{label} at {which}", f"{callback}({label}={opts[which]!r})"


@slow
@pytest.mark.parametrize("notebook, index, callback, controls", DIALS, ids=[f"{nb[:2]}-{cb}" for nb, _, cb, _ in DIALS])
def test_dial_runs_and_responds(notebook, index, callback, controls):
    kernel = kernel_for(notebook)
    default = call(kernel, f"{callback}()")
    assert not default["errors"], default["errors"]
    assert default["png"], "the default setting drew no figure"
    assert len(default["png"]) > 500, "the figure is suspiciously small"
    changed = False
    for description, call_string in settings(callback, controls):
        result = call(kernel, call_string)
        assert not result["errors"], f"{description}: {result['errors']}"
        assert result["png"], f"{description}: no figure"
        changed |= result["png"] != default["png"]
    assert changed, "no control changed the figure"


def toy_cells():
    """[(notebook stem, cell index)]: every cell that switches to the widget backend,
    i.e. the five playground toys and notebook 01's paintable Life canvas."""
    found = []
    for path in sorted(NOTEBOOKS.glob("*.ipynb")):
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        found += [(path.stem, i) for i, cell in enumerate(cells) if cell["cell_type"] == "code"
                  and "".join(cell["source"]).lstrip().startswith("%matplotlib widget")]
    return found


@pytest.mark.parametrize("notebook, index", toy_cells(), ids=[f"{nb[:2]}-{i}" for nb, i in toy_cells()])
def test_toy_cell_runs_alone(notebook, index):
    """The playground promises "each toy is self-contained, so run whichever you like".

    Regression: four of the five toys took ``plt`` and ``np`` from the hawk cell, and the
    paint cell its ``FuncAnimation``, so run on their own they raised NameError.
    """
    cells = json.loads((NOTEBOOKS / f"{notebook}.ipynb").read_text(encoding="utf-8"))["cells"]
    kernel = Kernel()
    try:
        _, text, errors = kernel.run("".join(cells[index]["source"]), timeout=180)
    finally:
        kernel.stop()
    assert not errors, errors[-1][-500:]
    assert "Traceback" not in text and "Warning" not in text, text[-500:]


LIFE_CELLS = [(nb, i) for nb, i in toy_cells() if nb.startswith("01_")]


@pytest.mark.parametrize("notebook, index", LIFE_CELLS, ids=[f"{nb[:2]}-{i}" for nb, i in LIFE_CELLS])
def test_life_play_button_starts_and_stops_its_animation(notebook, index):
    """Regression for notebook 01's paintable Life canvas. matplotlib starts an animation
    at the figure's next draw, and the Play handler created one without that draw: Play
    did nothing visible, and the animation woke at a later redraw (say Clear's) with
    nothing left to stop it, quietly erasing every painted cell ever after.
    """
    cells = json.loads((NOTEBOOKS / f"{notebook}.ipynb").read_text(encoding="utf-8"))["cells"]
    kernel = Kernel()
    try:
        _, text, errors = kernel.run("".join(cells[index]["source"]) + "\n" + '''
import json
def running(anim):
    return anim.event_source._timer is not None        # ipympl's TimerTornado holds a PeriodicCallback while running
def started(anim):                                    # matplotlib starts an animation at the figure's first draw
    return anim._start not in [ref() for ref in fig_canvas.canvas.callbacks.callbacks.get("draw_event", {}).values()]
btn_play.value = True
after_play = dict(running=running(_timer), started=started(_timer), label=btn_play.description)
btn_play.value = False
after_pause = dict(running=running(_timer), label=btn_play.description)
fig_canvas.canvas.draw()                              # a later redraw must not wake it
after_redraw = dict(running=running(_timer))
btn_play.value = True
on_clear(None)                                        # Clear while playing
after_clear = dict(running=running(_timer), label=btn_play.description, alive=int(canvas_life.grid.sum()))
print(json.dumps(dict(play=after_play, pause=after_pause, redraw=after_redraw, clear=after_clear)))
''', timeout=180)
    finally:
        kernel.stop()
    assert not errors, errors[-1][-500:]
    state = json.loads(text.strip().splitlines()[-1])
    assert state["play"] == dict(running=True, started=True, label="⏸ Pause"), state
    assert state["pause"]["running"] is False and state["pause"]["label"] == "Play ▶", state
    assert state["redraw"]["running"] is False, state
    assert state["clear"] == dict(running=False, label="Play ▶", alive=0), state
