"""Coverage statistics for RQ1 from the stored checks (no LLM or PRISM calls): each approach's verified coverage on its
controllers' own training instances, and 95% bootstrap confidence intervals of the difference in mean verified coverage
between Full and RL, DT-voc, Restart and NoRepair on the grid worlds.

Controllers are those of Table I (`viz/paper_results.py`: frozen lists, Claude Haiku 5.5 for Full) and, for Restart and
NoRepair, those of the ablation table. Training coverage: per controller, the share of its own training instances it is
verified on (certs.csv, training split), then mean and standard deviation over the approach's controllers. Own training
instances: a Full run's training set, a grid-world tree's or PPO policy's training set (`set<k>` is the condition's
k-th `train_sets` entry), and on Pac-Man and MER the three training instances every compared controller is trained on.

Bootstrap: the statistic is the mean coverage of Full's controllers minus the mean coverage of the other approach's
controllers, on the test (sealed) or validation instances. Primary interval: a percentile bootstrap with 10,000
resamples (seed 0) that resamples each approach's controllers with replacement, independently of the other approach
(`budget_transfer.bootstrap_test`). Secondary interval (`*_2level`): each resample also redraws the held-out instances
with replacement (within each family on the families, where a controller is checked on its own family's members), the
same draw for both approaches, so it also covers the choice of instances.

Usage (from artifact/): python viz/coverage_stats.py
Writes out/paper/tables/tab_rq1-training-coverage.csv and out/paper/tables/tab_rq1-coverage-ci.csv.
"""
import re
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_results as pr  # noqa: E402
from budget_transfer import bootstrap_test  # noqa: E402

REPS, LEVEL, SEED = 10_000, 0.95, 0
GRID_WORLDS = ["grids", "families"]
COMPARED = ["RL", "DT-voc", "Restart", "NoRepair"]
TRAINING_APPROACHES = ["Full", "DT-raw", "DT-voc", "RL"]


def held_out_outcomes(sealed: bool) -> pd.DataFrame:
    """Per (controller, held-out target) outcomes of Full, the baselines, Restart and NoRepair on the grid worlds."""
    parts = [pr.rq1_outcomes(pr.EXP, sealed=sealed)["frozen"]]
    kind = "sealed" if sealed else None
    for bench in GRID_WORLDS:
        b = pr.EXP.spec["benchmarks"][bench]
        dataset = b.dataset or pr.load_config(b.base).domain.dataset
        if sealed:
            dataset = pr.SEALED[bench].get("dataset") or dataset
            b = pr.sealed_bench(b)
        for name, runs, rules in (("Restart", pr.runs_of(pr.RESTARTS[bench], "ablations"), "determinized"),
                                  ("NoRepair", pr.runs_of(b.base), "norepair_determinized")):
            parts += [pr.outcomes(pr.csv_path(r, dataset, rules), b, name, r.name, kind=kind) for r in runs]
    df = pd.concat(parts, ignore_index=True)
    return df[df.bench.isin(GRID_WORLDS)]


def two_level(df: pd.DataFrame, a: str, b: str, rng) -> np.ndarray:
    """Resampled differences of mean coverage (a minus b), redrawing controllers and held-out instances."""
    groups = sorted(df.group.unique())
    targets = {g: np.sort(df[df.group == g].target.unique()) for g in groups}
    mats = {}
    for name in (a, b):
        sub = df[df.approach == name]
        mats[name] = [(g, sub[sub.group == g].pivot_table(index="list", columns="target", values="certified",
                                                          aggfunc="mean").reindex(columns=targets[g]))
                      for g in groups]
    out = np.empty(REPS)
    for i in range(REPS):
        draw = {g: rng.choice(len(targets[g]), len(targets[g])) for g in groups}
        means = []
        for name in (a, b):
            per_list = pd.concat([m.iloc[:, draw[g]].mean(axis=1) for g, m in mats[name]]).to_numpy()
            means.append(rng.choice(per_list, len(per_list)).mean())
        out[i] = means[0] - means[1]
    return out


def ci_table() -> pd.DataFrame:
    rows = []
    for split, sealed in (("test", True), ("validation", False)):
        df = held_out_outcomes(sealed)
        lists = pr.per_list(df)
        for bench in GRID_WORLDS:
            cov = {a: g.coverage.to_numpy() for a, g in lists[lists.bench == bench].groupby("approach")}
            for other in COMPARED:
                if other not in cov:
                    continue
                diff, lo, hi, _ = bootstrap_test(cov["Full"], cov[other], reps=REPS, level=LEVEL, seed=SEED)
                d2 = two_level(df[df.bench == bench], "Full", other, np.random.default_rng(SEED))
                tail = (1 - LEVEL) / 2 * 100
                lo2, hi2 = np.percentile(d2, [tail, 100 - tail])
                rows.append({"bench": bench, "split": split, "comparison": f"Full - {other}",
                             "full_mean": cov["Full"].mean(), "full_n": len(cov["Full"]),
                             "other_mean": cov[other].mean(), "other_n": len(cov[other]), "diff": diff,
                             "ci_low": lo, "ci_high": hi, "excludes_0": lo > 0 or hi < 0,
                             "ci_low_2level": lo2, "ci_high_2level": hi2, "excludes_0_2level": lo2 > 0 or hi2 < 0,
                             "reps": REPS, "level": LEVEL, "seed": SEED})
    return pd.DataFrame(rows)


def own_training(bench: str) -> Dict[int, List[int]]:
    """Set index -> that training set's instance ids, from the core condition's `train_sets`."""
    return dict(enumerate(pr.load_config(pr.EXP.spec["benchmarks"][bench].base).run.train_sets))


def training_shares(path: Path, sources: List[str], bench: str) -> List[float]:
    """Per listed controller of a baseline's check file: the share of its own training instances it is verified on."""
    df = pr.certified_checks(path, "training")
    df = df[df.source.astype(str).isin(sources)]
    sets = own_training(bench) if bench in GRID_WORLDS else None
    shares = []
    for source, g in df.groupby("source"):
        if sets is not None:
            g = g[g.target.isin(sets[int(re.search(r"set(\d+)", str(source)).group(1))])]
        shares.append(g.certified.mean())
    return shares


def training_table() -> pd.DataFrame:
    rows = []
    baselines = {b["name"]: b for b in pr.EXP.spec["baselines"]}
    for bench in pr.RQ1_BENCHES:
        b = pr.EXP.spec["benchmarks"][bench]
        dataset = b.dataset or pr.load_config(b.base).domain.dataset
        rules = "final" if bench == "pacman" else "determinized"
        shares = {"Full": [x for r in pr.runs_of(b.base)
                           for x in pr.training_passed(pr.checked(pr.csv_path(r, dataset, rules)))]}
        for approach in TRAINING_APPROACHES[1:]:
            base = pr.BASELINES[approach]
            spec = baselines.get(base.get(bench) if isinstance(base, dict) else base)
            if spec is None or bench not in spec["config"]:
                continue
            config = spec["config"][bench]
            sources = pr.Comparison._sources(spec["sources"][bench])["sources"]
            configs = [config] + ([config.replace(".yaml", f"_seed{s}.yaml") for s in pr.RL_SEEDS.get(bench, [])]
                                  if approach == "RL" else [])
            shares[approach] = [x for c in configs
                                for x in training_shares(pr.checked(pr.baseline_csv(c)), sources, bench)]
        for approach, values in shares.items():
            s = pr.stats(values)
            rows.append({"bench": bench, "approach": approach, "mean": s["mean"], "sd": s["sd"], "n": s["n"]})
    return pd.DataFrame(rows)


def main():
    pr.EXP = pr.experiment(pr.RQ1_SPEC)
    out = pr.OUT / "tables"
    training = training_table()
    training.to_csv(out / "tab_rq1-training-coverage.csv", index=False)
    print(training.to_string(index=False))
    ci = ci_table()
    ci.to_csv(out / "tab_rq1-coverage-ci.csv", index=False)
    print(ci.to_string(index=False))


if __name__ == "__main__":
    main()
