"""Make a tutorial's figures: run its script for the data, then draw from the data.

    python tools/tutorial_figures/make.py poisson_2d_fem            # solve, then draw
    python tools/tutorial_figures/make.py poisson_2d_fem --draw     # draw from the saved data only
    python tools/tutorial_figures/make.py --all --draw              # every tutorial that has a figure script

A tutorial script saves what its figures need when JNO_FIGURE_DATA names a folder (the data cache,
default ~/.cache/jno-tutorial-figures); `tools/tutorial_figures/<stem>.py` reads `<stem>.npz` from there
and writes the PNG/GIF next to the tutorial page. Solving and drawing are separate so a long solve runs
once and the figures can be restyled from its data.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TUTORIALS = ROOT / "docs" / "tutorials"
CACHE = Path(os.environ.get("JNO_FIGURE_DATA", Path.home() / ".cache" / "jno-tutorial-figures"))


def tutorial(stem: str) -> Path:
    hits = sorted(TUTORIALS.glob(f"*/{stem}.py"))
    if len(hits) != 1:
        raise SystemExit(f"no unique tutorial script named {stem}.py under {TUTORIALS} (found {len(hits)})")
    return hits[0]


def run(stem: str, *, solve: bool, gif: bool = False) -> None:
    script, drawer = tutorial(stem), HERE / f"{stem}.py"
    if not drawer.exists():
        raise SystemExit(f"{stem}: no figure script {drawer.relative_to(ROOT)}")
    CACHE.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "JNO_FIGURE_DATA": str(CACHE), "MPLBACKEND": "Agg"}
    if solve:
        t0 = time.time()
        print(f"[{stem}] solving {script.relative_to(ROOT)} ...", flush=True)
        subprocess.run([sys.executable, str(script)], check=True, env=env, cwd=script.parent)
        print(f"[{stem}] solved in {time.time() - t0:.0f} s", flush=True)
    data = CACHE / f"{stem}.npz"
    if not data.exists():
        raise SystemExit(f"{stem}: no data at {data}; run without --draw first")
    subprocess.run(
        [sys.executable, str(drawer), str(data), str(script.parent)] + (["--gif"] if gif else []),
        check=True,
        env=env,
        cwd=HERE,
    )
    print(f"[{stem}] figures written to {script.parent.relative_to(ROOT)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stems", nargs="*", help="tutorial script names without .py")
    ap.add_argument("--all", action="store_true", help="every tutorial that has a figure script")
    ap.add_argument("--draw", action="store_true", help="draw from the saved data, do not solve")
    ap.add_argument("--gif", action="store_true", help="also render the animation")
    a = ap.parse_args()
    stems = a.stems or []
    if a.all:
        stems = sorted(p.stem for p in HERE.glob("*.py") if p.stem not in ("style", "make"))
    for i, stem in enumerate(stems, 1):
        print(f"--- {i}/{len(stems)}: {stem}", flush=True)
        run(stem, solve=not a.draw, gif=a.gif)


if __name__ == "__main__":
    main()
