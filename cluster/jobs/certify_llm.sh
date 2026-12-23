#!/bin/bash
# Items 3 and 7 (Rajan's checklist): certify every finished run of the other LLMs' core conditions under rule 2
# (src/recertify.py: interval iteration at 1e-9, LP where it stalls, inconclusive only within the band), on each
# benchmark's validation held-out targets as in configs/experiments/rq1_comparison.yaml, writing the per-check CSVs in
# Asher's format (<run>/transfer_exact_<dataset>[_suffix].csv) that viz/paper_results.py and viz/rajan_results.py read.
#   bash cluster/jobs/certify_llm.sh <suffix> [rules...]        e.g. _luna   (default rules: frozen and permissive)
#   bash cluster/jobs/certify_llm.sh _luna norepair_determinized             (NoRepair, if time remains)
#   CONDITIONS="port_fam_history" bash cluster/jobs/certify_llm.sh _luna_resample   (item 7's restart arm)
#   SEALED=yes bash cluster/jobs/certify_llm.sh _novocab                     (the sealed test targets, once per run)
# SEALED=yes checks the sealed targets of the grids and the families instead, as in the stored runs: every grid list on
# all of grid_test_large, each family's list on its own family's, into <run>/transfer_sealed_<dataset>[_suffix].csv. It
# refuses a run whose validation checks are missing: look at those, and commit them, first.
# Run from artifact/ inside a job (cluster/submit.sh cmd ...). Finished checks are kept (recertify merges),
# runs still in progress (no results parquet) are skipped. WORKERS = targets certified at once per run (default 2);
# PRISM_SLOTS = PRISM processes at once in the job (default: the run's prism.max_concurrent, 8); SKIP_DONE=yes = leave
# out the checks whose CSV is there already (each is written once, complete), to resume a job that ran out of time.
set -uo pipefail
suffix=${1:?usage: certify_llm.sh <suffix> [rules...]}; shift
rules_arg=("$@")
declare -A TARGETS=([port_ts_history]="12-19" [port_fam_history]="16-35,76-95,136-155"
                    [port_pacman_narrow_core]="0-7,9" [port_mer]="0-8" [port_mer_n]="0-8")
declare -A DATA=([port_pacman_narrow_core]=pacman_transfer.csv [port_mer]=mer_transfer.csv
                 [port_mer_n]=mer_n_transfer.csv)
declare -A SEALED_TARGETS=([port_ts_history]="0-41" [port_fam_history]="36-59,96-119,156-179")
declare -A SEALED_DATA=([port_ts_history]=grid_test_large.csv)
declare -A SEALED_OWN=([port_fam_history]='{"0": "36-59", "1": "96-119", "2": "156-179"}')
declare -A VALIDATED=([port_ts_history]=grid_20_large [port_fam_history]=families_v0)
declare -A FILE_SUFFIX=([determinized]=_determinized [final]="" [norepair_determinized]=_norepair_determinized)
sealed=${SEALED:-no}
[[ $sealed == yes || $sealed == no ]] || { echo "SEALED must be yes or no"; exit 1; }
[ "$sealed" = yes ] && default_bases="port_ts_history port_fam_history" ||
    default_bases="port_ts_history port_fam_history port_pacman_narrow_core port_mer port_mer_n"
status=0
done_already() { [ "${SKIP_DONE:-no}" = yes ] && [ -f "$1" ] && echo "skip $1 (done)"; }
for base in ${CONDITIONS:-$default_bases}; do
    if [ "$sealed" = yes ] && [ -z "${SEALED_TARGETS[$base]:-}" ]; then
        echo "no sealed targets listed here for $base"; status=1; continue
    fi
    if [ ${#rules_arg[@]} -gt 0 ]; then rules=("${rules_arg[@]}")
    elif [ "$base" = port_pacman_narrow_core ]; then rules=(final)          # the narrowed lists, already resolved
    else rules=(determinized final); fi                                     # frozen, permissive
    for run in out/results/ablations/"$base$suffix"/seed_*; do
        [ -f "$run/SYMBOLIC_results.parquet" ] || { echo "skip $run (not finished)"; continue; }
        for r in "${rules[@]}"; do
            if [ "$sealed" = yes ]; then
                [ -f "$run/transfer_exact_${VALIDATED[$base]}${FILE_SUFFIX[$r]}.csv" ] ||
                    { echo "refusing $run --rules $r: no validation checks yet"; status=1; continue; }
                stem=${SEALED_DATA[$base]:-${VALIDATED[$base]}}
                done_already "$run/transfer_sealed_${stem%.csv}${FILE_SUFFIX[$r]}.csv" && continue
                echo "== $run --rules $r (sealed)"
                python src/recertify.py run "$run" --rules "$r" --targets "${SEALED_TARGETS[$base]}" \
                    ${SEALED_DATA[$base]:+--data "${SEALED_DATA[$base]}"} \
                    ${SEALED_OWN[$base]:+--source-targets "${SEALED_OWN[$base]}"} \
                    --prefix transfer_sealed --unseal --workers "${WORKERS:-2}" \
                    ${PRISM_SLOTS:+--prism "max_concurrent=$PRISM_SLOTS"} || status=1
                continue
            fi
            [ -n "${VALIDATED[$base]:-}" ] &&
                done_already "$run/transfer_exact_${VALIDATED[$base]}${FILE_SUFFIX[$r]}.csv" && continue
            echo "== $run --rules $r"
            python src/recertify.py run "$run" --rules "$r" --targets "${TARGETS[$base]}" \
                ${DATA[$base]:+--data "${DATA[$base]}"} --workers "${WORKERS:-2}" \
                ${PRISM_SLOTS:+--prism "max_concurrent=$PRISM_SLOTS"} || status=1
        done
    done
done
exit $status
