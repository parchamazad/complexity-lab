# Quickstart — Windows & macOS

The whole lab is plain Python + Jupyter + one static web app. No
compilers, no system dependencies — `pip` handles everything.

## 0 · Get the project onto the machine

Download the project as a ZIP and unpack it, clone it with `git`, or copy the
folder from another machine. In a copied folder **you can skip `.venv/`**, which is
machine-specific and will be rebuilt automatically. The commands below assume
the folder is called `complexity`.

## 1 · The one-click way

- **Windows**: double-click **`run_windows.bat`**
  (first run: creates `.venv`, installs everything, ~2–3 minutes;
  then Jupyter Lab opens in your browser).
- **macOS**: double-click **`run_mac.command`**
  (same behaviour; first run may take a couple of minutes).

Need Python? Install it from [python.org](https://www.python.org/downloads/)
(version **3.11 to 3.14**) and tick *"Add python.exe to PATH"* on Windows.
On macOS, if `python3` is missing, run `xcode-select --install` once, or
install from python.org.

## 2 · The manual way (any OS)

```bash
cd complexity
python3 -m venv .venv                     # Windows: py -3 -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
jupyter lab                               # opens the notebook tour
```

Then open `notebooks/00_demo.ipynb` and press ▶▶ Run All.

## 3 · Just the web app (no Python at all)

Open **`web/index.html`** in any modern browser (double-click works).
It has 12 live simulations, including a real-time black hole, and needs no
installation. If your browser is strict about local files, serve it
instead: `python3 -m http.server -d web 8123` → http://localhost:8123.

## 4 · The other goodies

- **Poster**: open `poster.pdf` in any PDF viewer.
- **Dashboard** (controls only, no notebook cells):

  ```bash
  voila dashboards/complexity_dashboard.ipynb
  ```
- **Tests**: `pytest` inside the activated venv (517 should pass, 38 slow tests skipped; about 5 minutes). The skipped ones move every dial in the notebooks to its extremes (`COMPLEXITY_LAB_SLOW=1 pytest tests/test_dials.py`, about five minutes) and grow 195 slime-mould colonies for 6,000-12,000 steps and six runs of the tube model (`COMPLEXITY_LAB_SLOW=1 pytest tests/test_physarum.py`, about 10 minutes more).

## Troubleshooting

| Symptom | Fix |
|---|---|
| `python`/`py` not found (Windows) | Reinstall Python from python.org with *"Add to PATH"* ticked |
| `python3` not found (macOS) | `xcode-select --install`, or install from python.org |
| Install fails on old Python | Use 3.11 to 3.14 |
| Jupyter opens but `import complexity_lab` fails | Run `pip install -e .` inside the activated venv |
| Web app black-hole tab blank | Browser lacks WebGL; any current Chrome/Edge/Firefox/Safari is fine |

## What has and has not been tried

Everything was built and checked on one Linux machine with Python 3.14:
the tests pass and all 18 notebooks run from top to bottom. The interactive
parts were driven through a real JupyterLab session in a browser there: every
slider and checkbox in the notebooks, and the five playground toys and the
paintable Life canvas. Each figure was compared pixel for pixel with the same
code run headlessly, and the web app's JavaScript models were run next to the
Python ones on identical inputs. What has **not** been tried:

- the Windows and macOS launchers above, on those systems;
- the toys by hand, on another screen or browser (they were driven by scripted
  mouse events);
- the web app's black-hole shader against the Python one (it needs a GPU). Its
  network generator and its Physarum are checked against the Python ones on the
  same random numbers;
- Python 3.13, or the notebooks on any version but 3.14 (the fast tests pass
  on 3.11, 3.12 and 3.14);
- the CI workflow.
