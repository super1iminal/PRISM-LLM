# Settings for the cluster (Alliance Canada: Fir or Trillium) or this machine. Sourced by every script in cluster/.
# Who and where (username, Slurm account, notification address) is in cluster/site.env, which git ignores: copy
# site.env.example and fill it in. cluster/push.sh takes it to Fir. An exported variable wins over the file.
# The OpenRouter key belongs in neither: it stays in your shell's environment as OPENROUTER_API_KEY.

_site="$(dirname "${BASH_SOURCE[0]}")/site.env"
if [ -f "$_site" ]; then
    while IFS='=' read -r _k _v; do                           # NAME=value lines, taken literally
        if [[ $_k =~ ^[A-Z_]+$ && -z ${!_k+set} ]]; then printf -v "$_k" '%s' "$_v"; fi
    done < "$_site"
fi
: "${FIR_USER:?not set: copy cluster/site.env.example to cluster/site.env and fill it in}"
: "${FIR_ACCOUNT:?not set: copy cluster/site.env.example to cluster/site.env and fill it in}"
# Where to run. The FIR_* names are from when there was only Fir: they hold for whichever SITE is set.
#   fir       jobs of any size; compute nodes have internet
#   trillium  whole 192-core nodes, 24 h at most, no internet (OnDemand sessions have it); jobs write to scratch only
#   local     this checkout on this machine, without Slurm (cluster/revision.sh run ...)
SITE=${SITE:-fir}
_checkout=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
case $SITE in                                                 # FIR_HOST: ssh alias from ~/.ssh/config (user, MFA, keys)
    fir)      FIR_HOST=${FIR_HOST:-fir};      FIR_ROOT=${FIR_ROOT:-/project/$FIR_ACCOUNT/$FIR_USER} ;;
    trillium) FIR_HOST=${FIR_HOST:-trillium}; FIR_ROOT=${FIR_ROOT:-/scratch/$FIR_USER} ;;
    local)    FIR_HOST="";                    FIR_ROOT=${LOCAL_ROOT:-$HOME/.local/share/prism-llm}
              REPO_DIR=$_checkout ;;
    *)        echo "config.sh: SITE must be fir, trillium or local, not $SITE" >&2; exit 1 ;;
esac                                                          # FIR_ROOT: where the repo, venv and PRISM live

# Slurm mails every job's state changes (start, end, failure, requeue, 80% of its time limit) here. Empty: no mail.
NOTIFY_EMAIL=${NOTIFY_EMAIL-}
NOTIFY_TYPES=${NOTIFY_TYPES:-ALL,TIME_LIMIT_80}

# --- Layout there (derived) -----------------------------------------------------------------------------
REPO_DIR=${REPO_DIR:-$FIR_ROOT/PRISM-LLM-revision}            # the rsync'd repo (cluster/push.sh); not PRISM-LLM, the older layout's checkout
VENV_DIR=${VENV_DIR:-$FIR_ROOT/venv-prism-llm}                # Python venv (cluster/setup.sh)
PRISM_VERSION=${PRISM_VERSION:-4.10.1}
# Built from source on Fir: the prebuilt Linux binary's liblpsolve55.so needs GLIBC 2.38, newer than Fir's
# software stack, so its native engines (hybrid, sparse, multi-objective LP) fail to load.
# This machine: the prebuilt one.
if [ "$SITE" = local ]; then
    PRISM_HOME=${PRISM_HOME:-$FIR_ROOT/prism-$PRISM_VERSION-linux64-x86}
    PRISM_URL=${PRISM_URL:-https://github.com/prismmodelchecker/prism/releases/download/v$PRISM_VERSION/prism-$PRISM_VERSION-linux64-x86.tar.gz}
fi
PRISM_HOME=${PRISM_HOME:-$FIR_ROOT/prism-$PRISM_VERSION-src/prism}
PRISM_URL=${PRISM_URL:-https://github.com/prismmodelchecker/prism/releases/download/v$PRISM_VERSION/prism-$PRISM_VERSION-src.tar.gz}

# --- Modules (StdEnv/2023); cluster/setup.sh tries these in order and records the ones that loaded -------
MODULES_BASE=${MODULES_BASE:-"StdEnv/2023"}
JAVA_MODULES=${JAVA_MODULES:-"java/21.0.1 java/17.0.6 java"}
PYTHON_MODULES=${PYTHON_MODULES:-"python/3.12 python/3.13 python/3.11"}
EXTRA_MODULES=${EXTRA_MODULES:-"arrow"}                       # Alliance ships pyarrow through the arrow module

# --- Per-run sizing (docs: cluster/README.md) ------------------------------------------------------------
# One LLM run keeps up to prism.max_concurrent (8) PRISM processes busy, each with a 4 GB heap.
CORES_PER_RUN=${CORES_PER_RUN:-8}
MEM_GB_PER_RUN=${MEM_GB_PER_RUN:-40}
MEM_GB_BASE=${MEM_GB_BASE:-8}                                 # the launcher, reports, page cache

# --- Smoke-test model (free on OpenRouter; no structured outputs, so llm.openrouter.structured=false) ---
SMOKE_MODEL=${SMOKE_MODEL:-nvidia/nemotron-3-ultra-550b-a55b:free}
