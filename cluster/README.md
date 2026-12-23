# Running the SEAMS experiments on Fir or Trillium

Scripts to run the experiments (E1–E10) on the Alliance clusters **Fir** and **Trillium**. Code goes up with `rsync`, results
come back with `rsync`, and you submit every job by hand from a login node. Nothing here holds a secret:
the OpenRouter key stays in your shell as `OPENROUTER_API_KEY`, and Slurm passes it to the jobs.

**On this branch** (from `replication_seams`): the repo's package is `artifact/`, and `REPO_DIR` is a checkout of its
own on the cluster (`PRISM-LLM-revision`), beside the older `PRISM-LLM` one; the venv and the PRISM build are shared.

| File | Where it runs | What it does |
|---|---|---|
| `site.env` | everywhere | **Create first**, from `site.env.example`: username, Slurm account, notification address, and `SITE` (`fir` or `trillium`). Not in git |
| `config.sh` | everywhere | everything else: paths on Fir, modules, sizes, smoke-test model |
| `push.sh` / `pull.sh` | your machine | rsync code up / all of `out/` back |
| `setup.sh` | Fir login node, once | modules, venv, PRISM 4.10.1 |
| `env.sh` | sourced by every job | modules, venv, PRISM on PATH, `TMPDIR=$SLURM_TMPDIR`, one Java GC thread per JVM |
| `smoke/01_login.sh` | login node | versions, PRISM on a tiny MDP, the repo's PRISM tests, the key, one free LLM request |
| `smoke/02_compute.sbatch` | compute node, 1h | test suite, internet, one free request, a whole toy run plus its certification |
| `smoke/03_timing.sbatch` | compute node, 3h | certification time per benchmark on copies of core runs (no LLM) |
| `submit.sh` | login node | sizes and submits `smoke`, `timing`, `exp` (run_experiment.py) and `cmd` jobs |
| `revision.sh` | login node; with `run`, right where you are | **the revision's runs** (section 0b): no-vocabulary ablation, seed library timing, certification |
| `checks/` | anywhere | `request_dump.py` (are the requests still byte-identical?), `smoke_report.py` (smoke tests), `revision_status.py` (what the revision still misses), `test_timed_run.py` |
| `jobs/certify_llm.sh` | inside a job | certification of runs under `out/results/ablations/`; `SEALED=yes` for the sealed targets |
| `jobs/timed_run.py` | inside a job | one run with its wall-clock time (`<run>/wall.json`) |
| `sacct.sh` | login node | Slurm accounting for every submitted job, to `out/cluster/sacct.csv` |
| `collect.py` | your machine | tidy CSVs from everything pulled back (`out/cluster/tables/`) |

## 0. Once

Copy `cluster/site.env.example` to `cluster/site.env` and fill in your username and Slurm account; git ignores that
file, and `push.sh` takes it to the cluster. Everything on Fir goes under `$FIR_ROOT`, by default `/project/<account>/<username>`.
The ssh host is `fir`, an alias from your `~/.ssh/config`. Every `ssh`/`rsync` call goes to `fir`, so the user, keys and any ControlMaster set there apply. Fir requires MFA, so a
ControlMaster in that entry (`ControlMaster auto`, `ControlPath ~/.ssh/cm-%r@%h:%p`, `ControlPersist 8h`) saves
re-authenticating for every rsync.

Then:

```bash
bash cluster/push.sh --with-results       # local: code plus the existing runs (the experiments reuse the core runs)
ssh fir
cd /project/<account>/<username>/PRISM-LLM-revision
bash cluster/setup.sh                     # ~10 min: modules, venv, PRISM; the log is in $FIR_ROOT/setup.log
```

If a module doesn't load, `module spider java` / `module spider python` lists what Fir has. Set
`JAVA_MODULES` / `PYTHON_MODULES` in `config.sh` and re-run `setup.sh`; it skips what already exists.

## 0b. The revision's runs

Two questions from the reviews: what the hand-built features contribute (four conditions,
`port_{ts,fam}_history_novocab[_xy]`, 3 repeats each), and how long the seed library takes to generate on Fir
(`port_fam_history`, once; only its time is used). Nothing else is rerun.

```bash
bash cluster/push.sh --with-results       # local; the stored runs are needed by the smoke job's tests
ssh fir
cd /project/<account>/<username>/PRISM-LLM-revision
export OPENROUTER_API_KEY=sk-or-...       # the paid key: these are Haiku runs
bash cluster/revision.sh smoke            # then read out/cluster/jobs/<id>_rev-smoke/*.log before going on
bash cluster/revision.sh seed-timing      # alone among our jobs; prints its job id
AFTER=<that id> bash cluster/revision.sh novocab
AFTER=<the novocab id> bash cluster/revision.sh certify
bash cluster/revision.sh status
```

Then, on your machine, `bash cluster/pull.sh` and commit the runs and their validation checks. Only after that:
`SEALED=yes bash cluster/revision.sh certify-sealed` on Fir.

On Trillium, see section 0c.

| Job | Size on Fir | Time limit |
|---|---|---|
| `smoke` | 8 cores, 48 GB | 3 h |
| `seed-timing` | 8 cores, 40 GB | 3 h (expected: under 1 h) |
| `novocab` | 36 cores, 168 GB | 48 h (less if the smoke job shows quick checks) |
| `certify`, `certify-sealed` | 24 cores, 128 GB | 24 h |

The limits are generous because weak lists are slow to check: on a list such as `obs_idx = 0 -> right; true -> down`
one PRISM check took 1 to 10 minutes on a desktop, against seconds for the stored runs' lists. A job that runs out of
time can be submitted again. A run with failed LLM requests is marked NOT CLEAN: delete its directory first.

`wall.json` gives a run's wall-clock time. Don't use the records' `total_time` for that: it adds up chains that ran
side by side and leaves out the pick and the repair.

## 0c. The revision's runs without Fir

Trillium (`SITE=trillium` in `site.env`) gives a job one whole node (192 cores) for at most 24 h. Its jobs have no
internet and can write only to scratch, so everything goes under `/scratch/<username>`, which is not backed up: pull after
every step. The steps that call the LLM run in an **OnDemand** desktop session (ondemand.scinet.utoronto.ca), which has
internet: at most 20 cores, 85 GB and 3 days. The checks run as normal jobs.

```bash
bash cluster/push.sh --with-results                  # your machine
ssh trillium                                         # or a terminal in the OnDemand desktop
cd /scratch/<username>/PRISM-LLM-revision
bash cluster/setup.sh                                # once, ~10 min
```

In a terminal of an OnDemand desktop with 20 cores, 80 GB and 72 hours, one step after the other:

```bash
export OPENROUTER_API_KEY=sk-or-...                  # the paid key
export CORES=20                                      # what the session was given
bash cluster/revision.sh run smoke
bash cluster/revision.sh run seed-timing             # nothing else of ours in the session
BASES=port_ts_history bash cluster/revision.sh run novocab
```

`run` starts the step in the background and prints where its output goes; `revision.sh stop` stops it. When the session
ends, the runs in progress are lost: start the step again in a new session, and finished runs are skipped.

**Faster:** nearly all the time goes to `port_ts_history_novocab`. Give each repeat a session of its own (same size),
with `REPEATS=1`, `REPEATS=2` and `REPEATS=3` in front of the `novocab` line, and `seed-timing` another.

The other half of `novocab` can run on your machine meanwhile. Keep all repeats of a condition on one kind of machine
(PRISM's time limit depends on the CPU), and never start the same repeat in two places.

```bash
SITE=local bash cluster/setup.sh                     # once: venv and PRISM in ~/.local/share/prism-llm (Java 17+)
SITE=local BASES=port_fam_history bash cluster/revision.sh run novocab
bash cluster/push.sh --with-results                  # when it is done: the checks run on Trillium
```

Then, with all 12 runs on Trillium (`bash cluster/revision.sh status`), on its login node: `bash cluster/revision.sh
certify`, and after the validation results are committed, `SEALED=yes bash cluster/revision.sh certify-sealed`.

The seed library's time is then from the session's cores, not from Fir's: state the CPU (`hardware` in the job record's
`meta.json`) with it.

## 1. Smoke tests (free model, no credits needed)

The free model is `nvidia/nemotron-3-ultra-550b-a55b:free`. It has no structured outputs, so the smoke condition
sets `llm.openrouter.structured: false`: the schema goes in the prompt, and the JSON is cut out of the reply.
A key with no credits gets 50 free requests a day (20 a minute). The three smoke tests together use about 6.

```bash
export OPENROUTER_API_KEY=sk-or-...       # in the shell you submit from; never in a file in the repo
bash cluster/smoke/01_login.sh            # ~2 min, prints SMOKE 1 PASSED / FAILED
bash cluster/submit.sh smoke              # smoke 2, ~30 min (the test suite is most of it)
bash cluster/submit.sh timing             # smoke 3, 1-3 h; BENCHES="families grids" for a quicker one
squeue -u $USER                           # state; logs in artifact/out/cluster/slurm/
```

What passing means:
- `01`: PRISM gives 1.0 and 0.5 on the tiny MDP, the PRISM, config and OpenRouter tests pass, and `llm_ping.json`
  shows `parsed: true` and the key's limits.
- `02`: `out/cluster/jobs/<id>_smoke/summary.json` has `"passed": true`. It records each step's seconds and
  the LLM calls and tokens of the toy run (at most 4 calls). The run itself is in `out/results/smoke/fir/`.
  A free model may answer badly; what's being tested is the plumbing, not the rules.
- `03`: `out/cluster/jobs/<id>_timing/timing.csv`, seconds per benchmark and rules variant. This is the
  certification cost the repo doesn't record, so use it to set `--time` limits.

Before the paid runs, once the key has credits, check the real route with one request (about $0.01):

```bash
python cluster/smoke/llm_ping.py --model anthropic/claude-haiku-5.5 --providers anthropic --structured --think \
    --out artifact/out/cluster/smoke/ping_haiku.json
```

## 2. Runs and jobs

Every job writes its record (commit, hardware, our other running jobs) to `out/cluster/jobs/`. A job's PRISM cap is
`prism.max_concurrent` (8 by default) slots in its own `TMPDIR`, shared by everything in the job, generation runs'
`run.workers` included.

**If a run dies midway:** stop its job, delete the run's directory and resubmit; finished runs are skipped.

## 3. Getting the data back

```bash
ssh fir 'cd /project/<account>/<username>/PRISM-LLM-revision && bash cluster/sacct.sh'   # trillium: /scratch/<username>
bash cluster/pull.sh                     # everything under out/ (add "cluster" for the job records only)
python cluster/collect.py                # out/cluster/tables/{jobs,resources,runs,rounds}.csv
```

Everything raw comes back:
- **Each run:** `config.json`, `outputs/sample_*.json` (per round: rules, values, tokens, LLM and PRISM time),
  `llm_tasks.jsonl` (every prompt and reply), the results parquet, the transfer CSVs and the run's log.
- **Each job:** `out/cluster/jobs/<id>_<name>/` holds `meta.json` (hardware, sizes, git commit, modules, exit code),
  `resources.csv` (memory, PRISM processes and load every 30 s) and `stdout.log`. Slurm logs are in
  `out/cluster/slurm/`, and the submission history is in `out/cluster/submissions.csv`.
- **Reports and figures:** `out/results/experiments/` holds what `run_experiment.py` rebuilt on Fir. Commit
  these, the parquet files and the `outputs/` JSON from your machine (logs are gitignored).

The job records leave out the account, node names and absolute paths. Logs may hold them, which is one more reason they
stay out of git.
