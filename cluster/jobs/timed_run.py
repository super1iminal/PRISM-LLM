"""One repeat of one condition with its wall-clock time: run_ablation.py, timed from start to finish, and
<run>/wall.json with the result.

    python ../cluster/jobs/timed_run.py port_fam_history --repeat 1 --out-root out/results/timing --determinize
    python ../cluster/jobs/timed_run.py port_ts_history_novocab --repeat 2 --set prism.max_concurrent=20

Run from artifact/ inside a job (cluster/submit.sh cmd ...). A finished run is left alone; an unfinished one is started
over by run_ablation.py. The run records' own `total_time` is no wall clock: it adds up the times of the chosen set's
chains, which run side by side, and leaves out the pick and the repair. wall.json holds, in seconds:
  run_s          run_ablation.py from start to exit
  loop_s         ... of it, until every chain has finished (the program's start included)
  pick_s         ... of it, the pick and the repair of every training set
  determinize_s  determinize.py afterwards (only with --determinize)
  elapsed_s      all of it
and when and where it ran (start, end, cores, the job's record in out/cluster/jobs/, commit) and how many runs shared the job (RUNS_AT_ONCE).

A chain whose LLM request fails for good (an expired key, no credits) just ends, and the run still counts as finished:
with any failed request this exits 3 and says so. Delete such a run and submit it again.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

STAMP = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}) - \w+ - (.*)")


def log_times(log: Path) -> dict:
    """When main.log says the chains were done (the scheduler's summary line) and the results saved, in epoch
    seconds."""
    out = {}
    for line in log.read_text(encoding="utf-8").splitlines():
        m = STAMP.match(line)
        if not m:
            continue
        at = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S,%f").timestamp()
        if m.group(2).startswith(("Event loop: ", "Lockstep: ")):
            out["loop"] = at
        elif m.group(2).startswith("Results saved to: "):
            out["saved"] = at
    return out


def failed_requests(tasks: Path) -> list:
    """The errors of the run's LLM requests that never got an answer."""
    results = [json.loads(line)["result"] for line in tasks.read_text(encoding="utf-8").splitlines()]
    return [r["error"] for r in results if r["error"]]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("condition")
    p.add_argument("--repeat", type=int, default=1, help="which unseeded repeat (seed_none_<repeat>)")
    p.add_argument("--out-root", type=Path, default=Path("out/results/ablations"))
    p.add_argument("--name", default=None, help="directory name instead of the condition's")
    p.add_argument("--set", action="append", default=[], help="run-config override section.key=value")
    p.add_argument("--determinize", action="store_true",
                   help="also time determinize.py, as src/sequential.py's generation_seconds do")
    a = p.parse_args()
    run_dir = a.out_root / (a.name or a.condition) / f"seed_none_{a.repeat}"
    if (run_dir / "SYMBOLIC_results.parquet").exists():
        sys.exit(f"{run_dir} is finished already: nothing to time")
    cmd = [sys.executable, "src/run_ablation.py", a.condition, "--unseeded", str(a.repeat), "--repeat", str(a.repeat),
           "--out-root", str(a.out_root), "--name", a.name or a.condition] + [x for s in a.set for x in ("--set", s)]
    start = time.time()
    code = subprocess.run(cmd).returncode
    ran = time.time()
    if code == 0 and a.determinize:
        code = subprocess.run([sys.executable, "src/determinize.py", str(run_dir)]).returncode
    end = time.time()
    if code:
        sys.exit(f"{run_dir}: failed with exit code {code}; no wall.json")
    at = log_times(run_dir / "main.log")
    failed = failed_requests(run_dir / "llm_tasks.jsonl")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    wall = {"elapsed_s": end - start, "run_s": ran - start, "loop_s": at["loop"] - start,
            "pick_s": at["saved"] - at["loop"], "determinize_s": end - ran if a.determinize else None,
            "start": datetime.fromtimestamp(start).astimezone().isoformat(timespec="seconds"),
            "end": datetime.fromtimestamp(end).astimezone().isoformat(timespec="seconds"),
            "cores": int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count()),
            "job": Path(os.environ["JOB_DIR"]).name if "JOB_DIR" in os.environ else None, "runs_at_once": int(os.environ.get("RUNS_AT_ONCE", 1)),
            "failed_requests": len(failed), "git_commit": commit or None, "command": cmd[1:]}
    (run_dir / "wall.json").write_text(json.dumps(wall, indent=1) + "\n", encoding="utf-8")
    print(f"{run_dir}: {wall['elapsed_s']:.0f} s (chains {wall['loop_s']:.0f}, pick and repair {wall['pick_s']:.0f})")
    if failed:
        print(f"NOT CLEAN: {len(failed)} LLM requests failed, e.g. {failed[0][:200]}\n"
              f"delete {run_dir} and submit it again")
        sys.exit(3)


if __name__ == "__main__":
    main()
