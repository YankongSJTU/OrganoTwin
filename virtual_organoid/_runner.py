"""Lightweight orchestrator for the paper reproduction.

Deliberately imports NO scientific stack (no numpy/scipy/sklearn/matplotlib):
the parent process only spawns isolated child processes
(``python -m virtual_organoid.repro --step N``), merges their check files and
prints the summary. This keeps the flaky Windows native-library state out of
the coordinator, and each heavy step gets a fresh interpreter.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RETINA_FILE = ROOT / "data_external" / "retina_Extended_Data_2.csv"
STEPS = list(range(1, 8)) + [10]
FULL_STEPS = [8, 9, 11]


def _spawn(n: int, out: Path, tol: float) -> bool:
    (out / f"checks_step{n}.json").unlink(missing_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               KMP_DUPLICATE_LIB_OK="TRUE", PYTHONFAULTHANDLER="1")
    attempts = 3
    for attempt in range(1, attempts + 1):
        subprocess.run(
            [sys.executable, "-m", "virtual_organoid.repro", "--step", str(n),
             "--outdir", str(out), "--tol", str(tol)],
            env=env, cwd=str(ROOT))
        if (out / f"checks_step{n}.json").exists():
            return True
        print(f"  [step {n}] attempt {attempt} crashed (native library fault)"
              + ("" if attempt < attempts else " -- giving up"), flush=True)
    return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="organotwin-reproduce",
                                 description="Reproduce the OrganoTwin paper numbers")
    ap.add_argument("--full", action="store_true",
                    help="also run the external retina validation (downloads 400MB if absent)")
    ap.add_argument("--outdir", default="results_paper")
    ap.add_argument("--tol", type=float, default=0.5,
                    help="absolute tolerance (percentage points) for paper-number checks")
    a = ap.parse_args(argv)

    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    print("OrganoTwin paper reproduction\n" + "=" * 60, flush=True)

    run_full = a.full or RETINA_FILE.exists()
    steps = STEPS + (FULL_STEPS if run_full else [])
    if a.full and not RETINA_FILE.exists():
        print("[download] retina full CSV missing -> download (400MB) ...", flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "download_external_data.py"),
                        "--which", "retina", "--dest", str(RETINA_FILE.parent)], check=False)

    results = []
    for n in steps:
        ok = _spawn(n, out, a.tol)
        f = out / f"checks_step{n}.json"
        if ok and f.exists():
            results.extend(json.loads(f.read_text(encoding="utf-8")))
        else:
            results.append({"metric": f"step{n} crashed after retries (native library fault)",
                            "got": 0.0, "expected": 1.0, "tol": 1.0, "pass": False})

    all_pass = bool(results) and all(r["pass"] for r in results)
    (out / "summary_checks.csv").write_text(
        "metric,got,expected,tol,pass\n" +
        "\n".join(f"{r['metric']},{r['got']},{r['expected']},{r['tol']},{r['pass']}"
                  for r in results), encoding="utf-8")
    (out / "summary.json").write_text(
        json.dumps({"all_pass": all_pass, "tolerance": a.tol, "checks": results}, indent=2))

    print("\n" + "=" * 60)
    print(f"{'metric':52s} {'got':>8s} {'expected':>9s} {'tol':>5s}  pass")
    for r in results:
        print(f"{r['metric']:52s} {r['got']:8.2f} {r['expected']:9.2f} "
              f"{r['tol']:5.2f}  {'PASS' if r['pass'] else 'FAIL'}")
    if not run_full:
        print("\n(steps 8, 9, 11 external retina validation skipped in bundled mode; "
              "run reproduce_paper.py --full)")
    print(f"\nall figures + CSVs -> {out}/")
    print(f"RESULT: {'ALL CHECKS PASS' if all_pass else 'SOME CHECKS FAILED'}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
