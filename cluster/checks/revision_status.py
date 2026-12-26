"""The revision's runs (cluster/revision.sh): which of the 12 no-vocabulary runs and the timed seed library are there
and clean, and whether every rule list was checked once on every target.

    python cluster/checks/revision_status.py        # from anywhere; exit 0 when nothing is missing or unclean
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / "artifact/out/results"
# benchmark -> training sets, and per check (validation, sealed) the file name and the number of (list, target) pairs
BENCHMARKS = {
    "port_ts_history": (4, {"validation": ("transfer_exact_grid_20_large", 4 * 8),
                            "sealed": ("transfer_sealed_grid_test_large", 4 * 42)}),
    "port_fam_history": (3, {"validation": ("transfer_exact_families_v0", 3 * 60),
                             "sealed": ("transfer_sealed_families_v0", 3 * 24)}),
}


def run_state(run: Path, sets: int) -> str:
    """'ok' and its wall-clock time, or what is wrong."""
    if not run.exists():
        return "missing"
    if not (run / "SYMBOLIC_results.parquet").exists():
        return "UNFINISHED"
    if not (run / "wall.json").exists():
        return "NO wall.json"
    wall = json.loads((run / "wall.json").read_text())
    if wall["failed_requests"]:
        return f"NOT CLEAN: {wall['failed_requests']} failed requests"
    n = len(list((run / "outputs").glob("sample_*.json")))
    took = f"{wall['elapsed_s']:.0f} s" if wall["elapsed_s"] is not None else "no total time: see wall.json's note"
    return f"ok, {took}" if n == sets else f"{n} of {sets} TRAINING SETS"


def checks_state(path: Path, expected: int) -> str:
    """'certified/all' of a check file, or what is wrong. A set that ended without any rules has no rows."""
    if not path.exists():
        return "missing"
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    pairs = Counter((r["source"], r["target"]) for r in rows)
    if len(pairs) != len(rows) or len(rows) != expected:
        return f"{len(rows)} ROWS, {len(pairs)} pairs of {expected}"
    outcomes = Counter(r["outcome"] for r in rows)
    other = ", ".join(f"{n} {o}" for o, n in outcomes.items() if o not in ("certified", "failed"))
    return f"{outcomes['certified']}/{expected}" + (f" ({other})" if other else "")


def main():
    complete = True
    for base, (sets, checks) in BENCHMARKS.items():
        for arm in ("_novocab", "_novocab_xy"):
            for k in (1, 2, 3):
                run = RESULTS / "ablations" / (base + arm) / f"seed_none_{k}"
                state = run_state(run, sets)
                cells = {f"{split} {name}": checks_state(run / f"{file}{suffix}.csv", n)
                         for split, (file, n) in checks.items()
                         for name, suffix in (("frozen", "_determinized"), ("permissive", ""))}
                complete &= state.startswith("ok") and all("/" in c for c in cells.values())
                print(f"{base + arm} {k}: {state}; " + "; ".join(f"{n} {c}" for n, c in cells.items()))
    state = run_state(RESULTS / "timing/port_fam_history/seed_none_1", 3)
    complete &= state.startswith("ok")
    print(f"timed seed library: {state}")
    sys.exit(0 if complete else 1)


if __name__ == "__main__":
    main()
