#!/bin/bash
# Run on your own machine: copy the repo to the cluster ($SITE in site.env).
#   bash cluster/push.sh                  # code, configs, docs, .git (never out/)
#   bash cluster/push.sh --with-results   # also out/: the existing runs, checks and sequences the jobs read.
#                                         # A file is sent only if the local copy is newer (rsync --update), so
#                                         # newer checks replace stale ones and results made on Fir are never
#                                         # overwritten.
# Add --dry to see what would be sent. With MFA, an ssh ControlMaster saves re-authenticating (README).
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$here/config.sh"
local_root=$(cd "$here/.." && pwd)
remote="$FIR_HOST:$REPO_DIR"
with_results=0 dry=()
for a in "$@"; do
    case $a in --with-results) with_results=1 ;; --dry) dry=(--dry-run) ;; *) echo "unknown: $a"; exit 1 ;; esac
done

ssh "$FIR_HOST" "mkdir -p '$REPO_DIR'"
rsync -az --info=stats1 "${dry[@]}" \
    --exclude 'artifact/out/' --exclude '.venv/' --exclude '__pycache__/' --exclude '.claude/' \
    --exclude '.pytest_cache/' --exclude 'third_party/*/' --exclude '.env' --exclude '/PRISM-Guided-Learning/' \
    "$local_root/" "$remote/"
if [ $with_results = 1 ]; then
    rsync -az --info=stats1 --update "${dry[@]}" --exclude 'smoke/' --exclude 'cluster/' \
        "$local_root/artifact/out/" "$remote/artifact/out/"
fi
echo "pushed to $remote"
