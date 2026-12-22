"""Shared plotting and animation helpers used across all topics.

Everything here is deliberately small: matplotlib defaults plus one
function that turns a frame-generator into an animated GIF.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterator, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

import numpy as np

# A calm, consistent palette for every notebook.
mpl.rcParams.update(
    {
        "figure.figsize": (7, 5),
        "figure.dpi": 110,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "image.cmap": "magma",
    }
)

OUTPUTS_DIR = Path(__file__).resolve().parents[2] / "outputs"
OUTPUTS_DIR.mkdir(exist_ok=True)


def save_gif(
    frames: Callable[[int], object] | Iterator[object] | Sequence[object],
    path: str | Path,
    *,
    n_frames: int | None = None,
    fps: int = 10,
    fig: plt.Figure | None = None,
    init_func: Callable[[], None] | None = None,
) -> Path:
    """Save an animation as a GIF using PillowWriter.

    Parameters
    ----------
    frames:
        Either a sequence of artist-updates (one per frame, each the return
        value of ``FuncAnimation``'s frame function), or a callable
        ``frames(i)`` returning artists for frame ``i``.
    path:
        Output filename; relative names are placed inside ``outputs/``.
    n_frames:
        Number of frames (required when ``frames`` is a generator).
    fps:
        Frames per second of the exported GIF.
    fig, init_func:
        Optional figure and init function passed to ``FuncAnimation``.
    """
    path = Path(path)
    if not path.is_absolute():
        path = OUTPUTS_DIR / path
    path.parent.mkdir(parents=True, exist_ok=True)

    fig_obj = fig if fig is not None else plt.gcf()
    anim = FuncAnimation(
        fig_obj,
        frames,
        frames=n_frames,
        init_func=init_func,
        cache_frame_data=False,
        blit=False,
    )
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig_obj)
    return path


def heatmap(
    ax: plt.Axes,
    matrix,
    xvals: Sequence[float],
    yvals: Sequence[float],
    *,
    xlabel: str = "",
    ylabel: str = "",
    title: str = "",
    cmap: str = "viridis",
    colorbar: bool = True,
):
    """Order-parameter heatmap over a (yvals × xvals) parameter plane.

    ``matrix[i, j]`` is the value at (xvals[j], yvals[i]): rows run along y.
    A sweep that returns M[x_index, y_index] has to be passed as M.T.
    """
    data = np.asarray(matrix, dtype=float)
    if data.shape != (len(yvals), len(xvals)):
        raise ValueError(f"matrix shape {data.shape} does not match (len(yvals), len(xvals)) = "
                         f"({len(yvals)}, {len(xvals)}); pass the transpose?")
    x0, x1 = float(min(xvals)), float(max(xvals))
    y0, y1 = float(min(yvals)), float(max(yvals))
    dx = (x1 - x0) / max(len(xvals) - 1, 1) / 2 if len(xvals) > 1 else 0.5
    dy = (y1 - y0) / max(len(yvals) - 1, 1) / 2 if len(yvals) > 1 else 0.5
    img = ax.imshow(data, cmap=cmap, origin="lower", aspect="auto",
                    extent=(x0 - dx, x1 + dx, y0 - dy, y1 + dy))
    if colorbar:
        plt.colorbar(img, ax=ax)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(False)
    return img


def grid_imshow(ax: plt.Axes, grid, title: str = "", vmax: float | None = None):
    """Draw a 2D state grid as a square-tiled image; returns the image artist.

    The colour limits are pinned explicitly: an imshow created from an
    all-zero grid would autoscale to a degenerate vmin==vmax==0, and any
    data set later via ``set_data`` would silently render blank.
    """
    if vmax is None:
        vmax = float(max(1, int(np.asarray(grid).max())))
    img = ax.imshow(grid, cmap="Greys", interpolation="nearest", vmin=0, vmax=vmax)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title)
    return img
