"""Tests for the shared visualization helpers."""

import matplotlib

matplotlib.use("Agg")  # noqa: E402 — must be set before pyplot import

import matplotlib.pyplot as plt
import numpy as np

from complexity_lab import viz
from complexity_lab.cellular_automata import LangtonsAnt


def test_grid_imshow_from_empty_grid_renders_later_data():
    """Regression: imshow from an all-zero grid must not bake a degenerate norm.

    Before the fix, set_data on such an image rendered every state as white
    (vmin==vmax==0), silently producing blank animations.
    """
    ant = LangtonsAnt(shape=(31, 31), wrap=True)
    for _ in range(2_000):
        ant.step()
    assert ant.black_cells > 50  # plenty of black cells by now

    fig, ax = plt.subplots()
    img = viz.grid_imshow(ax, np.zeros((31, 31), dtype=np.uint8))
    img.set_data(ant.grid)
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    # A fully-white render means the update was silently ignored.
    assert (rgba[..., :3].mean(axis=2) < 200).sum() > 200, (
        "grid_imshow rendered blank after set_data — degenerate norm regression"
    )
    plt.close(fig)


def test_save_gif_writes_frames_that_change(tmp_path):
    """A GIF whose update mutates the grid must actually show movement."""
    ant = LangtonsAnt(shape=(31, 31), wrap=True)
    fig, ax = plt.subplots(figsize=(3, 3))
    img = viz.grid_imshow(ax, ant.grid, title="ant")

    def update(i):
        for _ in range(120):
            ant.step()
        img.set_data(ant.grid)
        return (img,)

    path = viz.save_gif(update, tmp_path / "ant.gif", n_frames=20, fps=5, fig=fig)
    assert path.exists() and path.stat().st_size > 0

    from PIL import Image

    im = Image.open(path)
    assert im.n_frames == 20
    im.seek(0)
    first = np.asarray(im.convert("L"))
    im.seek(19)
    last = np.asarray(im.convert("L"))
    assert abs(int((first < 128).sum()) - int((last < 128).sum())) > 10


def test_heatmap_refuses_a_transposed_matrix():
    """Regression (audit 2026-12-21). Four phase diagrams in notebook 06 passed a sweep's
    M[x, y] where heatmap draws rows on the y-axis, so the picture sat transposed under
    correct tick labels. A matrix whose shape does not match (len(yvals), len(xvals)) is
    now an error."""
    import pytest

    fig, ax = plt.subplots()
    xs, ys = [1, 2, 3], [10, 20]
    viz.heatmap(ax, np.zeros((2, 3)), xs, ys)
    with pytest.raises(ValueError):
        viz.heatmap(ax, np.zeros((3, 2)), xs, ys)
    plt.close(fig)
