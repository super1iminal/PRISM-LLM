"""The verdicts of the no-vocabulary runs, and of the stored runs they are compared with, checked again.

src/recertify.py takes linear programming's answer where interval iteration does not converge. PRISM's LP works in
doubles: under weak lists the agent can circle for 2^30 steps and more, and it then returns values that are off by up
to 1. Here every checked list's worst case is solved by the fast checker with the elimination that never subtracts
(core/checker.py, `_absorbed`) from the start. No LLM. The validation targets; with --sealed the sealed ones, and only
checks that src/recertify.py has already made.

Run from artifact/:   python ../cluster/checks/accurate_verdicts.py [--sealed] [--workers 12]
Writes out/cluster/accurate_verdicts.csv (accurate_verdicts_sealed.csv): per check PRISM's outcome, solver and
margin, the outcome and margin found
here, and the requirement whose value differs most.
"""
import argparse
import inspect
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, "src")
import core.checker as checker                      # noqa: E402
from config import load_config                      # noqa: E402
from core.domain import load_domain                 # noqa: E402
from transfer import RULES                          # noqa: E402

RESULTS = Path("out/results")
OUT = Path("out/cluster/accurate_verdicts.csv")
DATA = {False: {"port_ts_history": "grid_20_large", "port_fam_history": "families_v0"},           # sealed: no, yes
        True: {"port_ts_history": "grid_test_large", "port_fam_history": "families_v0"}}


def verdicts(run: Path, base: str, rules: str, sealed: bool) -> Path:
    """The CSV with PRISM's verdicts."""
    return run / f"transfer_{'sealed' if sealed else 'exact'}_{DATA[sealed][base]}{RULES[rules][1]}.csv"


def always_accurate() -> None:
    """`reach` with the accurate solver from its first iteration, not only where the usual one fails."""
    if checker.reach.__code__.co_filename == "accurate":        # this process has it already
        return
    source, usual = inspect.getsource(checker.reach), "act.copy(), set(), False"
    assert source.count(usual) == 1, "core/checker.py's reach has changed"
    exec(compile(source.replace(usual, "act.copy(), set(), True"), "accurate", "exec"), checker.__dict__)


def check(job) -> list:
    """One target against every list of one run: a row per list."""
    run, base, rules, sealed, target = job
    always_accurate()
    cfg = load_config(run.parent.name)
    domain = load_domain(cfg.domain.name, cfg.domain.visible_extra)
    lists = {str(k): v for k, v in RULES[rules][0](run).items()}
    prism = pd.read_csv(verdicts(run, base, rules, sealed))
    instance = next(i for i in domain.load_instances(DATA[sealed][base] + ".csv") if int(i.id) == target)
    spec = domain.spec(instance)
    fast, rows = domain.fast_checker(instance, cfg, spec.vocabulary(cfg.rules)), []
    for r in prism[prism.target == target].itertuples():
        worst = fast.worst(lists[str(r.source)])
        theirs = {q.name: getattr(r, f"worst_{q.name}") for q in spec.requirements}
        off = {k: abs(worst[k] - v) for k, v in theirs.items() if v == v}
        most = max(off, key=off.get) if off else None
        rows.append({"condition": run.parent.name, "repeat": run.name, "lists": rules, "source": r.source,
                     "target": target, "own": base != "port_fam_history" or r.source == target // 60,
                     "prism_outcome": r.outcome, "prism_solver": r.solver, "prism_margin": r.margin,
                     "outcome": "certified" if all(q.satisfied(worst[q.name]) for q in spec.requirements) else "failed",
                     "margin": min(q.margin(worst[q.name]) for q in spec.requirements),
                     "differs_most": most, "difference": off.get(most), "prism_value": theirs.get(most),
                     "value": worst.get(most)})
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sealed", action="store_true", help="the sealed targets' verdicts instead of the validation ones")
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    out = OUT.with_stem(OUT.stem + "_sealed") if a.sealed else OUT
    jobs = []
    for base in DATA[a.sealed]:
        for run in sorted([*RESULTS.glob(f"core/{base}/seed_none_*"), *RESULTS.glob(f"ablations/{base}_novocab*/seed_none_*")]):
            for rules in ("determinized", "final"):
                targets = pd.read_csv(verdicts(run, base, rules, a.sealed)).target.unique()
                jobs += [(run, base, rules, a.sealed, int(t)) for t in targets]
    with ProcessPoolExecutor(a.workers) as pool:
        df = pd.DataFrame([row for rows in pool.map(check, jobs, chunksize=4) for row in rows])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.sort_values(["condition", "repeat", "lists", "source", "target"]).to_csv(out, index=False)
    print(f"{out}: {len(df)} checks, PRISM wrong on {((df.prism_outcome == 'certified') != (df.outcome == 'certified')).sum()}")
    own = df[df.own].assign(prism=lambda d: d.prism_outcome == "certified", here=lambda d: d.outcome == "certified")
    print(own.groupby(["condition", "lists"]).agg(checks=("here", "size"), prism=("prism", "sum"), here=("here", "sum")))


if __name__ == "__main__":
    main()
