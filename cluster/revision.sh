#!/bin/bash
# The revision's runs on Fir: the no-vocabulary ablation (review concern 2) and the seed library's wall-clock time
# (concern 3). Run from the repo root on the login node; every job goes through cluster/submit.sh. Add --dry to print
# the sbatch line only.
#
#   bash cluster/revision.sh smoke              # 1. tests, then a cut-down run of each new condition (some cents)
#   bash cluster/revision.sh seed-timing        # 2. port_fam_history's seed library, timed, alone among our jobs
#   bash cluster/revision.sh novocab            # 3. the 4 conditions x 3 repeats, 4 runs at a time
#   bash cluster/revision.sh certify            # 4. their checks on the validation targets
#   SEALED=yes bash cluster/revision.sh certify-sealed    # 5. on the sealed targets, once 4's results are committed
#   bash cluster/revision.sh status             # what is there, what is missing (also on your machine, after pull.sh)
#
# 1-3 need OPENROUTER_API_KEY in this shell. AFTER=<job ids or a Slurm dependency> chains a job (submit.sh --after).
# Submitting a step again is safe: clean finished runs and finished checks are skipped, unfinished ones started over;
# a run with failed LLM requests is reported, and has to be deleted first.
#
# Sizes: weak lists mix slowly, and the no-coordinates arm writes many. One PRISM check of such a list takes minutes (a
# stored round: 5-30 s), up to prism.timeout_s, in the loop and in certification. So novocab runs 8 chains of each run
# at once (run.workers; the base conditions' 4 changes no budget), and the limits are generous.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$here/config.sh"
BASES="port_ts_history port_fam_history"
ARMS="_novocab _novocab_xy"
TIMED=out/results/timing/port_fam_history/seed_none_1        # beside core/port_fam_history/seed_none_1, never over it
what=${1:?usage: revision.sh smoke|seed-timing|novocab|certify|certify-sealed|status [--dry]}
dry=(); [ "${2:-}" = --dry ] && dry=(--dry)
submit() { cd "$REPO_DIR"; bash "$here/submit.sh" cmd "${dry[@]}" ${AFTER:+--after "$AFTER"} "$@"; }
need_key() { [ -n "${OPENROUTER_API_KEY:-}" ] || { echo "OPENROUTER_API_KEY is not set in this shell"; exit 1; }; }
our_jobs() { squeue -h -u "$USER" -o "%i %j %T" 2>/dev/null || true; }
in_job() { echo bash ../cluster/revision.sh "in-job-$1"; }          # from artifact/; no absolute path in the job's record

# The parts that run inside the jobs, from artifact/ (cluster/jobs/command.sbatch).
export RUNS_AT_ONCE=4
one_run() {                       # one_run <condition> <repeat>: timed; its output goes to the job's record
    local run=out/results/ablations/$1/seed_none_$2
    if [ -f "$run/SYMBOLIC_results.parquet" ]; then
        grep -qs '"failed_requests": 0' "$run/wall.json" && { echo "$1 $2: finished already"; return 0; }
        echo "$1 $2: finished but not clean (failed LLM requests or no wall.json): delete artifact/$run first"; return 1
    fi
    python ../cluster/jobs/timed_run.py "$1" --repeat "$2" --set run.workers=8 --set prism.max_concurrent=32 \
        > "$JOB_DIR/$1_$2.log" 2>&1
    local code=$?
    echo "$1 $2: exit $code; $(tail -n 1 "$JOB_DIR/$1_$2.log")"
    return $code
}
smoke_run() {                     # smoke_run <condition>: one training set, one chain, two rounds, a short repair
    local out=out/results/smoke/revision
    rm -rf "$out/$1"
    python ../cluster/jobs/timed_run.py "$1" --out-root "$out" --set "run.train_sets=[[0, 4, 8]]" \
        --set planner.chains=1 --set planner.max_rounds=2 --set planner.repair=5 --set planner.repair_tries=20 \
        > "$JOB_DIR/$1.log" 2>&1 &&
        python ../cluster/checks/smoke_report.py "$out/$1/seed_none_1" >> "$JOB_DIR/$1.log" 2>&1
    local code=$?
    echo "$1: $([ $code = 0 ] && echo PASSED || echo "FAILED, see $JOB_DIR/$1.log")"
    return $code
}
export -f one_run smoke_run

case $what in
smoke)
    need_key
    submit --name rev-smoke --cpus 8 --mem 48 --time 3:00:00 -- $(in_job smoke) ;;
seed-timing)
    need_key
    if [ -n "$(our_jobs)" ] && [ -z "${AFTER:-}" ]; then
        echo "the timing run must be alone among our jobs, but these are queued or running:"; our_jobs
        echo "wait for them, or chain it: AFTER=<job ids> bash cluster/revision.sh seed-timing"; exit 1
    fi
    submit --name rev-seed-timing --cpus 8 --mem 40 --time 3:00:00 -- $(in_job seed-timing) ;;
novocab)
    need_key
    if our_jobs | grep -q rev-seed-timing && [ -z "${AFTER:-}" ]; then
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
    RUNS_AT_ONCE=1 python ../cluster/jobs/timed_run.py port_fam_history --repeat 1 --out-root "${TIMED%/*/*}" \
        --determinize ;;
in-job-novocab)
    for k in 1 2 3; do for b in $BASES; do for a in $ARMS; do echo "$b$a $k"; done; done; done |
        xargs -P 4 -L 1 bash -c 'one_run "$1" "$2"' _ ;;
in-job-certify|in-job-certify-sealed)
    [ "$what" = in-job-certify-sealed ] && export SEALED=yes || export SEALED=no
    export WORKERS=6 PRISM_SLOTS=24 SKIP_DONE=yes          # 4 conditions side by side, one PRISM per core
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
