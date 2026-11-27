"""Execute the example notebooks headless and print a result table (CPU, one notebook at a time).

Usage: python scripts/check_notebooks.py [--out DIR] [--timeout SECONDS] [NOTEBOOK ...]

Without notebook arguments every ``examples/**/*.ipynb`` is run. The executed copies are written
to ``--out`` (default ``notebooks_executed/``, git-ignored); the committed notebooks are not
modified. The exit status is 1 if any notebook fails.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(nb: Path, out: Path, timeout: int) -> tuple[bool, float, str]:
    """Execute ``nb`` into ``out``; return (ok, seconds, first error line)."""
    env = dict(os.environ, PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", MPLBACKEND="Agg")
    cmd = [
        sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", str(nb),
        "--output", str(out / nb.name), f"--ExecutePreprocessor.timeout={timeout}",
    ]  # fmt: skip
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    secs = time.time() - t0
    if proc.returncode == 0:
        return True, secs, ""
    lines = [ln for ln in proc.stderr.splitlines() if ln.strip()]
    err = next((ln for ln in reversed(lines) if "Error" in ln or "Exception" in ln), lines[-1] if lines else "?")
    return False, secs, err.strip()[:200]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("notebooks", nargs="*", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "notebooks_executed")
    ap.add_argument("--timeout", type=int, default=900)
    args = ap.parse_args()
    nbs = args.notebooks or sorted((ROOT / "examples").rglob("*.ipynb"))
    nbs = [n for n in nbs if ".ipynb_checkpoints" not in n.parts]
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for nb in nbs:
        ok, secs, err = run(Path(nb).resolve(), args.out, args.timeout)
        rows.append((str(Path(nb).resolve().relative_to(ROOT)), ok, secs, err))
        print(f"{'ok  ' if ok else 'FAIL'} {rows[-1][0]} {secs:.0f}s {err}", flush=True)
    width = max(len(r[0]) for r in rows)
    print(f"\n{'notebook':<{width}}  status  seconds  first error")
    for name, ok, secs, err in rows:
        print(f"{name:<{width}}  {'ok' if ok else 'FAIL':<6}  {secs:7.0f}  {err}")
    return 0 if all(r[1] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
