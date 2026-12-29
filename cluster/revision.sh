#!/bin/bash
# The revision's runs: the no-vocabulary ablation (review concern 2) and the seed library's wall-clock time
# (concern 3). Run from the repo root on the login node; every job goes through cluster/submit.sh. Add --dry to print
# the sbatch line only. With `run` in front, a step starts right here, detached and without Slurm: in a Trillium
# OnDemand session (the LLM steps need internet, which Trillium's jobs lack) or on your machine (SITE=local).
#
#   bash cluster/revision.sh smoke              # 1. tests, then a cut-down run of each new condition (some cents)
#   bash cluster/revision.sh seed-timing        # 2. port_fam_history's seed library, timed, alone among our jobs
#   bash cluster/revision.sh novocab            # 3. the 4 conditions x 3 repeats, 4 runs at a time
#   bash cluster/revision.sh certify            # 4. their checks on the validation targets
#   SEALED=yes bash cluster/revision.sh certify-sealed    # 5. on the sealed targets, once 4's results are committed
#   CORES=20 bash cluster/revision.sh run novocab                # any of 1-5, here, on 20 cores
#   BASES=port_ts_history bash cluster/revision.sh run novocab   # half of 3-5; the other half can run elsewhere
#   REPEATS=2 BASES=port_ts_history bash cluster/revision.sh run novocab   # one repeat, so each can have its own session
#   ARMS=_novocab_xy ...                        # one of the two conditions of each base
#   bash cluster/revision.sh stop               # stop what `run` started on this machine
#   bash cluster/revision.sh status             # what is there, what is missing (also on your machine, after pull.sh)
#
# 1-3 need OPENROUTER_API_KEY in this shell. AFTER=<job ids or a Slurm dependency> chains a job (submit.sh --after).
# Submitting a step again is safe: clean finished runs and finished checks are skipped, unfinished ones started over
# (what they had is kept in out/results/interrupted/);
# a run with failed LLM requests is reported, and has to be deleted first.
#
# Sizes: weak lists mix slowly, and the no-coordinates arm writes many. One PRISM check of such a list takes minutes (a
# stored round: 5-30 s), up to prism.timeout_s, in the loop and in certification. So novocab runs 32 chains at once over
# its runs (run.workers; the base conditions' 4 changes no budget), and the limits are generous. Runs and PRISM processes
# at once follow the cores. Never start the same repeat of a condition in two places at once: both would write the same directory.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$here/config.sh"
export BASES=${BASES:-port_ts_history port_fam_history} REPEATS=${REPEATS:-1 2 3}
export ARMS=${ARMS:-_novocab _novocab_xy}
TIMED=out/results/timing/port_fam_history/seed_none_1        # beside core/port_fam_history/seed_none_1, never over it
run_here=0; [ "${1:-}" = run ] && { run_here=1; shift; }
what=${1:?usage: revision.sh [run] smoke|seed-timing|novocab|certify|certify-sealed|status|stop [--dry]}
dry=(); [ "${2:-}" = --dry ] && dry=(--dry)
submit() {
    cd "$REPO_DIR"
    if [ $run_here = 1 ]; then start_here "$@"; else
        bash "$here/submit.sh" cmd "${dry[@]}" ${AFTER:+--after "$AFTER"} "$@"
    fi
}
free_cores() {                    # the real cores this session may use, not hyperthreads
    local real may
    real=$(lscpu -p=Core,Socket | grep -v '^#' | sort -u | wc -l)
    may=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
    echo $(( real < may ? real : may ))
}
start_here() {                    # start_here --name X ... -- <command>: the job script itself, in the background
    local name=run log pid
    while [ "$1" != -- ]; do [ "$1" = --name ] && name=$2; shift; done; shift
    export SITE SLURM_JOB_NAME=$name SLURM_SUBMIT_DIR=$REPO_DIR SLURM_CPUS_PER_TASK=${CORES:-$(free_cores)}
    export JOB_RECORD=$(date +%Y%m%d-%H%M%S)_${SLURM_JOB_ID:+${SLURM_JOB_ID}_}$name
    if [ -n "${SLURM_JOB_ID:-}" ] && [ -z "${SLURM_TMPDIR:-}" ]; then       # its own PRISM slots on a shared node
        export TMPDIR=${TMPDIR:-/tmp}/prism-llm-$SLURM_JOB_ID; mkdir -p "$TMPDIR"
    fi
    echo "$name here on $SLURM_CPUS_PER_TASK cores (CORES=<n> to change): $*"
    [ ${#dry[@]} = 0 ] || return 0
    log=artifact/out/cluster/jobs/$JOB_RECORD; mkdir -p "$log"
    setsid nohup bash cluster/jobs/command.sbatch "$@" > "$log/launch.log" 2>&1 < /dev/null &
    pid=$!
    echo "started in the background as process $pid; it goes on when this terminal closes, not when the session ends"
    echo "output: $log/launch.log     stop it: bash cluster/revision.sh stop"
}
this_session() {                  # of the process ids on stdin, those of this Slurm session: a node can hold two of ours
    local pid id
    while read -r pid; do
        id=$(tr '\0' '\n' 2>/dev/null < "/proc/$pid/environ" | sed -n 's/^SLURM_JOB_ID=//p') || continue
        [ "$id" != "${SLURM_JOB_ID:-}" ] || echo "$pid"
    done
}
steps_here() { pgrep -u "$(id -u)" -f 'command\.sbatch bash \.\./cluster/revision\.sh in-job-' | this_session || true; }
stop_here() {                     # every step started here with `run`, down to its PRISM processes (own sessions)
    local all="" level
    level=$(steps_here)
    [ -n "$level" ] || { echo "nothing is running here"; return 0; }
    while [ -n "$level" ]; do all="$all $level"; level=$(pgrep -P "$(echo $level | tr ' ' ,)" || true); done
    kill $all 2>/dev/null || true
    echo "stopped; a run it was in the middle of starts over next time"
}
need_llm() {                      # the steps that call the LLM: a key, and a place with internet
    if [ "$SITE" = trillium ] && [ $run_here = 0 ]; then
        echo "Trillium's jobs have no internet: start this in an OnDemand session, CORES=<n> bash cluster/revision.sh run $what"
        exit 1
    fi
    [ -n "${OPENROUTER_API_KEY:-}" ] || { echo "OPENROUTER_API_KEY is not set in this shell"; exit 1; }
}
our_jobs() {                      # what of ours could be in the way: Slurm's list, or with `run` this machine's steps
    if [ $run_here = 1 ]; then steps_here | xargs -r ps -o pid=,args= -p || true
    else squeue -h -u "$USER" -o "%i %j %T" 2>/dev/null || true; fi
}
in_job() { echo bash ../cluster/revision.sh "in-job-$1"; }          # from artifact/; no absolute path in the job's record

# The parts that run inside the jobs, from artifact/ (cluster/jobs/command.sbatch).
cores=${SLURM_CPUS_PER_TASK:-8}
export RUNS_AT_ONCE=$(( cores / 9 < 2 ? 2 : cores / 9 > 4 ? 4 : cores / 9 ))          # Fir's 36 cores: 4 runs, 32 slots
export SLOTS=$(( cores * 8 / 9 > 8 ? cores * 8 / 9 : 8 ))
export CHAINS_AT_ONCE=$(( 32 / RUNS_AT_ONCE ))                                        # of each run: 32 in all
set_aside() {                     # set_aside <run dir>: keep what is there; run_ablation.py would delete it
    [ -d "$1" ] || return 0
    local to=out/results/interrupted/$(basename "$(dirname "$1")")/$(basename "$1")_$(date +%Y%m%d-%H%M%S)
    mkdir -p "$(dirname "$to")" && mv "$1" "$to" && echo "kept the earlier $1 in $to"
}
one_run() {                       # one_run <condition> <repeat>: timed; its output goes to the job's record
    local run=out/results/ablations/$1/seed_none_$2
    if [ -f "$run/SYMBOLIC_results.parquet" ]; then
        grep -qs '"failed_requests": 0' "$run/wall.json" && { echo "$1 $2: finished already"; return 0; }
        echo "$1 $2: finished but not clean (failed LLM requests or no wall.json): delete artifact/$run first"; return 1
    fi
    set_aside "$run" || return 1
    python ../cluster/jobs/timed_run.py "$1" --repeat "$2" --set "run.workers=$CHAINS_AT_ONCE" --set "prism.max_concurrent=$SLOTS" \
        > "$JOB_DIR/$1_$2.log" 2>&1
    local code=$?
    echo "$1 $2: exit $code; $(tail -n 1 "$JOB_DIR/$1_$2.log")"
    return $code
}
smoke_run() {                     # smoke_run <condition>: one training set, one chain, two rounds, a short repair
    local out=out/results/smoke/revision
    set_aside "$out/$1/seed_none_1" || return 1
    python ../cluster/jobs/timed_run.py "$1" --out-root "$out" --set "run.train_sets=[[0, 4, 8]]" \
        --set planner.chains=1 --set planner.max_rounds=2 --set planner.repair=5 --set planner.repair_tries=20 \
        > "$JOB_DIR/$1.log" 2>&1 &&
        python ../cluster/checks/smoke_report.py "$out/$1/seed_none_1" >> "$JOB_DIR/$1.log" 2>&1
    local code=$?
    echo "$1: $([ $code = 0 ] && echo PASSED || echo "FAILED, see $JOB_DIR/$1.log")"
    return $code
}
export -f set_aside one_run smoke_run
if [ $run_here = 1 ] && [ "$what" != status ] && [ -n "$(our_jobs)" ]; then
    echo "a step is already running here; wait for it, or stop it:"; our_jobs; exit 1
fi

case $what in
smoke)
    need_llm
    submit --name rev-smoke --cpus 8 --mem 48 --time 3:00:00 -- $(in_job smoke) ;;
seed-timing)
    need_llm
    if [ -n "$(our_jobs)" ] && [ -z "${AFTER:-}" ]; then
        echo "the timing run must be alone among our jobs, but these are queued or running:"; our_jobs
        echo "wait for them, or chain it: AFTER=<job ids> bash cluster/revision.sh seed-timing"; exit 1
    fi
    submit --name rev-seed-timing --cpus 8 --mem 40 --time 3:00:00 -- $(in_job seed-timing) ;;
novocab)
    need_llm
    if our_jobs | grep -q seed-timing && [ -z "${AFTER:-}" ]; then
        echo "the timing run is still queued or running and must be alone; chain this job after it:"
        echo "AFTER=<its job id> bash cluster/revision.sh novocab"; exit 1
    fi
    submit --name rev-novocab --cpus 36 --mem 168 --time 48:00:00 -- $(in_job novocab) ;;
certify)
    submit --name rev-certify --cpus 24 --mem 128 --time 24:00:00 -- $(in_job certify) ;;
certify-sealed)
    [ "${SEALED:-no}" = yes ] || { echo "this reads the sealed test set: once the validation results are committed," \
        "run it with SEALED=yes"; exit 1; }
    submit --name rev-certify-sealed --cpus 24 --mem 128 --time 24:00:00 -- $(in_job certify-sealed) ;;
stop)
    stop_here ;;
status)
    python3 "$here/checks/revision_status.py" ;;

in-job-smoke)
    set +e; status=0
    python -m pytest -q -p no:cacheprovider tests/test_novocab.py tests/test_prompt_pins.py || status=1
    for b in $BASES; do for a in $ARMS; do echo "$b$a"; done; done |
        xargs -P 4 -I{} bash -c 'smoke_run {}' || status=1
    [ $status = 0 ] && echo "REVISION SMOKE PASSED" || echo "REVISION SMOKE FAILED"
    exit $status ;;
in-job-seed-timing)
    [ -f "$TIMED/SYMBOLIC_results.parquet" ] || set_aside "$TIMED"
    RUNS_AT_ONCE=1 python ../cluster/jobs/timed_run.py port_fam_history --repeat 1 --out-root "${TIMED%/*/*}" \
        --determinize ;;
in-job-novocab)
    export OMP_NUM_THREADS=$(( cores < 4 ? cores : 4 ))     # env.sh: one per core, for each of several processes
    for k in $REPEATS; do for b in $BASES; do for a in $ARMS; do echo "$b$a $k"; done; done; done |
        xargs -P "$RUNS_AT_ONCE" -L 1 bash -c 'one_run "$1" "$2"' _ ;;
in-job-certify|in-job-certify-sealed)
    [ "$what" = in-job-certify-sealed ] && export SEALED=yes || export SEALED=no
    # 4 conditions side by side, one PRISM per core (Fir's 24: 6 targets at once each), 160 at most
    export SKIP_DONE=yes PRISM_SLOTS=$(( cores < 160 ? cores : 160 ))
    export OMP_NUM_THREADS=$(( cores < 4 ? cores : 4 ))
    export WORKERS=$(( PRISM_SLOTS / 4 > 0 ? PRISM_SLOTS / 4 : 1 ))
    set +e; pids=(); status=0
    for b in $BASES; do for a in $ARMS; do
        CONDITIONS=$b bash "$here/jobs/certify_llm.sh" "$a" > "$JOB_DIR/$b$a.log" 2>&1 &
        pids+=($!)
    done; done
    for p in "${pids[@]}"; do wait "$p" || status=1; done
    tail -n 3 "$JOB_DIR"/port_*.log
    exit $status ;;
*) echo "unknown: $what"; exit 1 ;;
esac
