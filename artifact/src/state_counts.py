"""Size of every benchmark's bare MDP: states, transitions and choices of each training and test instance.

The bare MDP of an instance is the domain's model (`Domain.model`) without a policy module, i.e. the unrestricted model
M_I that synthesis works on, not the model a rule list restricts it to and not the product with an LTL automaton.

Instances (training ids from the run conditions' `train_sets`, test ids from the sealed targets of
`viz/paper_results.py`):
  * random grids: grid_20_large.csv 0-11 (training, 9x9-11x11) and grid_test_large.csv 0-41 (test, up to 20x20);
  * families: families_v0.csv 0, 4, 8, 60, 64, 68, 120, 124, 128 (training, 6x6-8x8) and 36-59, 96-119, 156-179
    (test, 15x15-20x20);
  * Pac-Man: pacman_transfer.csv lengths 14, 16, 18 (training) and 50, 100 (test);
  * MER: mer_transfer.csv and mer_n_transfer.csv 0-2 (training) and 9-11 (test).

Engines: PRISM's explicit engine (as the certification) by default. Pac-Man's lengths 50 and 100 do not fit PRISM's
explicit engine in our memory, and PRISM's MTBDD engine did not finish building the state index of length 50 in
10 minutes, so they are counted by Storm's symbolic (dd) engine through stormpy (`pip install stormpy`), which agrees
with PRISM's explicit engine at length 18 and with Fig. 7's synthesis rows (tab_rq2-synthesis-time.csv) at length 30.
Building a bare model checks no controller, so the sealed guard of src/transfer.py does not apply.

Usage (from artifact/):
    python src/state_counts.py [--only grids families pacman mer mer_n] [--java-max-mem 8g]
                               [--out out/paper/tables/tab_setup-state-counts.csv]
"""
import argparse
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from core.domain import load_domain
from settings import PROJECT_ROOT, get_prism_path

STORM_DD = {("pacman", 10), ("pacman", 11)}          # lengths 50 and 100

# benchmark -> (domain, [(dataset, split, ids)])
BENCHMARKS: Dict[str, Tuple[str, List[Tuple[str, str, List[int]]]]] = {
    "grids": ("gridworld", [("grid_20_large.csv", "training", list(range(12))),
                            ("grid_test_large.csv", "test", list(range(42)))]),
    "families": ("gridworld", [("families_v0.csv", "training", [0, 4, 8, 60, 64, 68, 120, 124, 128]),
                               ("families_v0.csv", "test",
                                list(range(36, 60)) + list(range(96, 120)) + list(range(156, 180)))]),
    "pacman": ("pacman", [("pacman_transfer.csv", "training", [3, 4, 5]),
                          ("pacman_transfer.csv", "test", [10, 11])]),
    "mer": ("mer", [("mer_transfer.csv", "training", [0, 1, 2]), ("mer_transfer.csv", "test", [9, 10, 11])]),
    "mer_n": ("mer", [("mer_n_transfer.csv", "training", [0, 1, 2]), ("mer_n_transfer.csv", "test", [9, 10, 11])]),
}

FIELDS = {"states": re.compile(r"^States:\s+(\d+)", re.M),
          "transitions": re.compile(r"^Transitions:\s+(\d+)", re.M),
          "choices": re.compile(r"^Choices:\s+(\d+)", re.M)}


def prism_explicit(model: str, java_max_mem: str) -> Dict:
    """Build the model with PRISM's explicit engine and read its statistics."""
    with tempfile.TemporaryDirectory(prefix="size_") as tmp:
        path = Path(tmp) / "model.prism"
        path.write_text(model, encoding="utf-8")
        out = subprocess.run([get_prism_path(), str(path), "-explicit", "-javamaxmem", java_max_mem],
                             capture_output=True, text=True).stdout
    found = {k: rx.search(out) for k, rx in FIELDS.items()}
    if not found["states"]:
        raise RuntimeError(out.strip().splitlines()[-1] if out.strip() else "PRISM printed nothing")
    return {k: int(m.group(1)) if m else None for k, m in found.items()}


def storm_dd(model: str) -> Dict:
    """Build the model with Storm's symbolic engine (stormpy) and read its statistics."""
    import stormpy
    with tempfile.TemporaryDirectory(prefix="size_") as tmp:
        path = Path(tmp) / "model.prism"
        path.write_text(model, encoding="utf-8")
        m = stormpy.build_symbolic_model(stormpy.parse_prism_program(str(path)))
    return {"states": m.nr_states, "transitions": m.nr_transitions, "choices": m.nr_choices}


def size_label(data: Dict) -> str:
    if "max_steps" in data:
        return f"length {data['max_steps']}"
    if "x" in data:
        return f"N={data['n']}, x={data['x']}"
    return f"{data['n']}x{data['n']}"


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--only", nargs="+", choices=list(BENCHMARKS), default=list(BENCHMARKS))
    p.add_argument("--java-max-mem", default="8g", help="PRISM's Java heap (MER's N=100 builds within 8g)")
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "out" / "paper" / "tables" / "tab_setup-state-counts.csv")
    a = p.parse_args()
    rows = []
    for bench in a.only:
        domain_name, parts = BENCHMARKS[bench]
        domain = load_domain(domain_name)
        for dataset, split, ids in parts:
            instances = {int(i.id): i for i in domain.load_instances(dataset)}
            family = domain.read_dataset(dataset).get("family")
            for iid in ids:
                inst = instances[iid]
                engine = "storm dd" if (domain_name, iid) in STORM_DD else "prism explicit"
                start = time.time()
                stats = (storm_dd if engine == "storm dd" else
                         lambda m: prism_explicit(m, a.java_max_mem))(domain.model(inst))
                row = {"benchmark": bench, "family": "" if family is None else family.iloc[iid], "split": split,
                       "dataset": dataset, "instance": iid, "size": size_label(inst.data), **stats, "engine": engine,
                       "wall_s": round(time.time() - start, 1)}
                rows.append(row)
                print(f"{bench} {split} {iid} {row['size']}: {stats['states']} states ({engine})", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    sys.exit(main())
