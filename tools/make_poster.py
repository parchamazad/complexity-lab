"""Build poster.html for the complexity-lab one-page visual summary.

One frame is pulled from each GIF in outputs/ (so the notebooks must have
been run first), embedded as a base64 data URI, and the page is written to
poster.html. To get the PDF, print it with headless Chrome as a single page 720 px wide:

    node tools/render_poster.js            (needs Node 22+ and a Chrome or Chromium binary)

Usage:  .venv/bin/python tools/make_poster.py
"""

from __future__ import annotations

import base64
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRAMES = Path(tempfile.gettempdir()) / "complexity_lab_poster_frames"
OUT = ROOT / "poster.html"

# panel name -> (GIF in outputs/, which frame)
FRAMES_TO_EXTRACT = {
    "glider_gun": ("game_of_life_gun.gif", "last"),
    "ant_highway": ("langtons_ant.gif", "last"),
    "lorenz": ("lorenz_attractor.gif", "last"),
    "schelling": ("schelling.gif", "last"),
    "physarum": ("physarum.gif", "last"),     # t = 5,460: trails joining five food sources that never fade
    "sir": ("sir_network.gif", "most red"),
    "fire": ("forest_fire.gif", "most red"),
    "boids": ("boids.gif", "last"),
}


def extract_frames() -> None:
    """Pull one frame from each GIF in outputs/ into FRAMES as a PNG.

    "most red" takes the frame with the most strongly red pixels: the moment
    an epidemic or a fire is at its height. By the last frame of those two
    animations almost nothing is burning or infected. An integer is a frame
    index; "last" is the final frame.
    """
    import numpy as np
    from PIL import Image, ImageSequence

    FRAMES.mkdir(parents=True, exist_ok=True)

    def redness(frame):
        a = np.asarray(frame)
        return int(((a[:, :, 0] > 150) & (a[:, :, 1] < 90) & (a[:, :, 2] < 90)).sum())

    for name, (gif, which) in FRAMES_TO_EXTRACT.items():
        frames = [f.convert("RGB") for f in ImageSequence.Iterator(Image.open(ROOT / "outputs" / gif))]
        if which == "most red":
            frame = max(frames, key=redness)
        elif isinstance(which, int):
            frame = frames[which]
        else:
            frame = frames[-1]
        frame.save(FRAMES / f"{name}.png")
        (FRAMES / f"{name}.jpg").unlink(missing_ok=True)      # rebuilt from the new frame


def b64(path: Path) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode()


def jpg(name: str, aspect: float = 201 / 176) -> Path:
    """Convert a frame to JPEG, content-aware-cropped to the cell aspect.

    The grid cells use object-fit: cover, whose centre crop can land on an
    empty region (it turned the Physarum panel black). Slide the crop
    window along the long axis to the brightest band instead.
    """
    out = FRAMES / (name + ".jpg")
    if not out.exists():
        import numpy as np
        from PIL import Image

        im = Image.open(FRAMES / (name + ".png")).convert("RGB")
        w, h = im.size
        if w / h > aspect:  # too wide -> slide horizontally
            cw = int(h * aspect)
            a = np.asarray(im.convert("L")).astype(float).mean(axis=0)
            sums = np.convolve(a, np.ones(cw), mode="valid")
            x0 = int(np.argmax(sums))
            im = im.crop((x0, 0, x0 + cw, h))
        else:               # too tall -> slide vertically
            ch = int(w / aspect)
            a = np.asarray(im.convert("L")).astype(float).mean(axis=1)
            sums = np.convolve(a, np.ones(ch), mode="valid")
            y0 = int(np.argmax(sums))
            im = im.crop((0, y0, w, y0 + ch))
        im.save(out, quality=82)
    return out


def _png_to_jpg(path: Path, max_width: int = 720) -> bytes:
    from PIL import Image
    import io

    im = Image.open(path).convert("RGB")
    if im.width > max_width:
        im = im.resize((max_width, im.height * max_width // im.width))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


extract_frames()
img = {n: b64(jpg(n)) for n in
       ("glider_gun", "ant_highway", "lorenz", "schelling", "physarum", "sir", "fire", "boids")}
img["black_hole"] = "data:image/jpeg;base64," + base64.b64encode(
    _png_to_jpg(ROOT / "outputs" / "black_hole_80.png")
).decode()


html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;700;900&family=JetBrains+Mono:wght@400;700&display=swap" rel="stylesheet">
<style>
  :root {{
    --bg: #0b0e14; --panel: #131824; --text: #dbe2f0; --dim: #7a86a0;
    --accent: #f2a33c; --cyan: #4cc9f0; --line: rgba(242,163,60,0.25);
  }}
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  html, body {{ background: var(--bg); }}
  .poster {{
    width: 720px; position: relative; background: var(--bg);
    font-family: 'Inter', 'Segoe UI', sans-serif; color: var(--text);
    padding: 44px 48px 40px;
    background-image:
      radial-gradient(circle at 85% 12%, rgba(76,201,240,0.08), transparent 42%),
      radial-gradient(circle at 8% 55%, rgba(242,163,60,0.07), transparent 38%);
  }}
  .kicker {{
    font-family: 'JetBrains Mono', monospace; font-size: 16px; font-weight: 700;
    letter-spacing: 4px; color: var(--accent); text-transform: uppercase;
  }}
  h1 {{
    font-size: 66px; font-weight: 900; line-height: 1.05; margin-top: 10px;
    letter-spacing: -1px;
  }}
  h1 .thin {{ font-weight: 300; color: var(--cyan); }}
  .thesis {{
    font-size: 24px; line-height: 1.45; color: var(--text); margin-top: 14px;
    max-width: 600px; text-align: left;
  }}
  .thesis b {{ color: var(--accent); }}
  .stats {{ display: flex; gap: 44px; margin: 26px 0 8px; }}
  .stat .n {{ font-size: 48px; font-weight: 900; color: var(--cyan); font-variant-numeric: tabular-nums; }}
  .stat .l {{ font-size: 14px; letter-spacing: 2px; color: var(--dim); text-transform: uppercase; margin-top: 2px; }}
  .rule {{ height: 1px; background: var(--line); margin: 22px 0; }}
  .hero-img {{ width: 100%; border-radius: 12px; display: block; }}
  .hero-cap {{ font-family: 'JetBrains Mono', monospace; font-size: 14px; color: var(--dim); margin-top: 8px; }}
  .hero-cap b {{ color: var(--accent); }}
  .grid {{ display: flex; flex-wrap: wrap; gap: 10px; margin-top: 10px; }}
  .cell {{ width: calc(33.333% - 7px); }}
  .cell img {{ width: 100%; height: 176px; object-fit: cover; border-radius: 8px; display: block; }}
  .cell .c {{ font-size: 14px; color: var(--dim); margin-top: 5px; line-height: 1.3; }}
  .cell .c b {{ color: var(--text); font-weight: 700; }}
  .tour {{ margin-top: 26px; }}
  .tour h2, .engines h2 {{
    font-size: 16px; letter-spacing: 3px; text-transform: uppercase;
    color: var(--accent); font-weight: 700; margin-bottom: 12px;
    font-family: 'JetBrains Mono', monospace;
  }}
  .route {{ display: flex; gap: 16px; padding: 9px 0; border-bottom: 1px solid rgba(122,134,160,0.15); align-items: baseline; }}
  .route:last-child {{ border-bottom: none; }}
  .route .tag {{
    font-family: 'JetBrains Mono', monospace; font-size: 14px; color: var(--cyan);
    min-width: 92px; font-weight: 700;
  }}
  .route .desc {{ font-size: 16px; color: var(--text); line-height: 1.4; }}
  .route .desc span {{ color: var(--dim); }}
  .engines {{ margin-top: 26px; }}
  .engine-row {{ display: flex; gap: 12px; }}
  .engine {{ flex: 1; padding: 14px 16px; background: rgba(19,24,36,0.85); border-radius: 10px; border: 1px solid rgba(122,134,160,0.18); }}
  .engine .e {{ font-size: 20px; font-weight: 900; color: var(--accent); }}
  .engine .d {{ font-size: 14px; color: var(--dim); line-height: 1.35; margin-top: 4px; }}
  .footer {{
    margin-top: 26px; font-family: 'JetBrains Mono', monospace;
    font-size: 14px; color: var(--dim); line-height: 1.6;
  }}
  .footer b {{ color: var(--text); }}
</style>
</head>
<body>
<div class="poster">
  <div class="kicker">complexity science · computable</div>
  <h1>complexity<span class="thin">·lab</span></h1>
  <p class="thesis"><b>Simple local rules</b>, plus interaction structure and feedback,
  generate gliders, markets, magnetism and black-hole shadows. This lab makes
  all of it <b>runnable</b>, and every model is a short Python module.</p>

  <div class="stats">
    <div class="stat"><div class="n">18</div><div class="l">notebooks</div></div>
    <div class="stat"><div class="n">555</div><div class="l">tests</div></div>
    <div class="stat"><div class="n">12</div><div class="l">live web tabs</div></div>
    <div class="stat"><div class="n">16</div><div class="l">exercises</div></div>
  </div>

  <div class="rule"></div>

  <img class="hero-img" src="{img['black_hole']}" alt="black hole">
  <div class="hero-cap"><b>general relativity, ray-traced</b>: every pixel is a photon's geodesic
  through curved spacetime (lensed far side, photon ring, Doppler beaming)</div>

  <div class="grid">
    <div class="cell"><img src="{img['glider_gun']}" alt=""><div class="c"><b>Glider gun</b>: 36 cells, one glider every 30 steps</div></div>
    <div class="cell"><img src="{img['ant_highway']}" alt=""><div class="c"><b>Langton's ant</b>: a chaotic start, then a highway</div></div>
    <div class="cell"><img src="{img['lorenz']}" alt=""><div class="c"><b>Lorenz attractor</b>: bounded, never repeating</div></div>
    <div class="cell"><img src="{img['physarum']}" alt=""><div class="c"><b>Physarum</b>: a mesh of trails, food or no food; the food pulls it through</div></div>
    <div class="cell"><img src="{img['schelling']}" alt=""><div class="c"><b>Schelling city</b>: mild preference, strong segregation</div></div>
    <div class="cell"><img src="{img['sir']}" alt=""><div class="c"><b>Epidemic on hubs</b>: outbreaks below the classic threshold</div></div>
  </div>

  <div class="tour">
    <h2>the tour</h2>
    <div class="route"><div class="tag">00–05</div><div class="desc">The basics <span>automata, chaos, agents, networks, black holes, each with interactive dials</span></div></div>
    <div class="route"><div class="tag">06–07</div><div class="desc">Critical points <span>phase diagrams, Feigenbaum δ, sandpile criticality, percolation</span></div></div>
    <div class="route"><div class="tag">08–16</div><div class="desc">More topics <span>sync, games, natural patterns, econ & geopolitics, tipping points, scaling, renormalization</span></div></div>
    <div class="route"><div class="tag">11+web</div><div class="desc">Play <span>paintable Life, cursor-hawked boids, vaccine game, real-time GPU black hole</span></div></div>
  </div>

  <div class="engines">
    <h2>three engines, every model</h2>
    <div class="engine-row">
      <div class="engine"><div class="e">interaction</div><div class="d">networks, space, markets: who meets whom</div></div>
      <div class="engine"><div class="e">nonlinearity</div><div class="d">feedback, chaos, tipping: small causes, large effects</div></div>
      <div class="engine"><div class="e">selection</div><div class="d">variation + differential success</div></div>
    </div>
  </div>

  <div class="footer">
    <b>complexity-lab</b> · python package + jupyter tour + browser app ·
    checked against exact results where they exist · <b>runs on your own computer</b><br>
    jupyter lab → notebooks/00_demo · web app → web/index.html · library → src/complexity_lab
  </div>
</div>
</body>
</html>
"""

OUT.write_text(html)
print(f"wrote {OUT} ({OUT.stat().st_size/1e6:.1f} MB)")
