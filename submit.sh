#!/usr/bin/env bash
# Submit a plan + sharded render pipeline to SLURM.
#
# Modes (--mode):
#   array       [default] one SLURM array task per shard; tasks scheduled independently
#   single-node plan + all N shards run as parallel background processes in one job
#
# Usage:
#   ./submit.sh [--n-shards N] [--n-trajectories M]
#               [--mode array|single-node]
#               [--cpu-partition PART] [--gpu-partition PART]
#               [--plan-time HH:MM:SS] [--render-time HH:MM:SS]
#               [--cpus-per-shard C] [--mem-per-shard M]
#               [--gpus G] [--cpu-only]
#
# Examples:
#   ./submit.sh --n-shards 8
#   ./submit.sh --n-shards 8 --mode single-node
#   ./submit.sh --n-shards 16 --n-trajectories 4000
#   ./submit.sh --n-shards 4 --cpu-only --cpu-partition batch

set -euo pipefail

# ── defaults (edit or override via flags) ────────────────────────────────────
NSHARDS=8
NTRAJ=""            # empty = use n_trajectories from config.yaml
MODE=single-node         # array | single-node
CPU_PARTITION=altair
GPU_PARTITION=proxima
PLAN_TIME=00:10:00
RENDER_TIME=08:00:00
CPUS_PER_SHARD=4
MEM_PER_SHARD=6    # GB
NGPUS=0
CPU_ONLY=1
# ─────────────────────────────────────────────────────────────────────────────

while [[ $# -gt 0 ]]; do
  case $1 in
    --n-shards)        NSHARDS="$2";        shift 2 ;;
    --n-trajectories)  NTRAJ="$2";          shift 2 ;;
    --mode)            MODE="$2";           shift 2 ;;
    --cpu-partition)   CPU_PARTITION="$2";  shift 2 ;;
    --gpu-partition)   GPU_PARTITION="$2";  shift 2 ;;
    --plan-time)       PLAN_TIME="$2";      shift 2 ;;
    --render-time)     RENDER_TIME="$2";    shift 2 ;;
    --cpus-per-shard)  CPUS_PER_SHARD="$2"; shift 2 ;;
    --mem-per-shard)   MEM_PER_SHARD="$2";  shift 2 ;;
    --gpus)            NGPUS="$2";          shift 2 ;;
    --cpu-only)        CPU_ONLY=1;          shift ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${ROOT}/output"
LOGS="${OUT}/logs"
mkdir -p "${LOGS}"

# RUN_DIR is fixed at submission time so every shard writes to the same place.
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RUN_DIR="${OUT}/data/run_${TIMESTAMP}"
mkdir -p "${RUN_DIR}"

if [[ "${CPU_ONLY}" -eq 1 ]]; then
  RENDER_PARTITION="${CPU_PARTITION}"
  GPU_DIRECTIVES=""
  RENDER_EXTRA="--cpu-only"
else
  RENDER_PARTITION="${GPU_PARTITION}"
  GPU_DIRECTIVES="#SBATCH --gres=gpu:${NGPUS}"
  RENDER_EXTRA=""
fi

PLAN_EXTRA=""
[ -n "${NTRAJ}" ] && PLAN_EXTRA="--n-trajectories ${NTRAJ}"

echo "=== CLEVR sharded pipeline ==="
echo "  mode           : ${MODE}"
echo "  shards         : ${NSHARDS}"
echo "  n_trajectories : ${NTRAJ:-<from config.yaml>}"
echo "  run dir        : ${RUN_DIR}"
echo "  cpu-only       : ${CPU_ONLY}"
echo ""

JOB_SCRIPT=$(mktemp /tmp/clevr_XXXXXX.sh)
trap 'rm -f "${JOB_SCRIPT}"' EXIT

# ── mode: array — separate SLURM array job per shard ─────────────────────────
if [[ "${MODE}" == array ]]; then

  PLAN_JID=$(sbatch --parsable \
    --job-name=clevr-plan \
    --chdir="${ROOT}" \
    --nodes=1 --ntasks=1 --cpus-per-task=4 \
    --mem=8G \
    --time="${PLAN_TIME}" \
    --partition="${CPU_PARTITION}" \
    --output="${LOGS}/plan_%j.out" \
    --error="${LOGS}/plan_%j.err" \
    --wrap="uv run python dataset/sampler.py \
      --config '${ROOT}/config.yaml' \
      --out '${OUT}/plan.json' ${PLAN_EXTRA}")

  echo "  plan job   : ${PLAN_JID}"

  # Write the array job to a file so $SLURM_ARRAY_TASK_ID is not expanded now.
  cat > "${JOB_SCRIPT}" <<SCRIPT
#!/usr/bin/env bash
#SBATCH --job-name=clevr-render
#SBATCH --chdir=${ROOT}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=${CPUS_PER_SHARD}
#SBATCH --mem=${MEM_PER_SHARD}G
#SBATCH --time=${RENDER_TIME}
#SBATCH --partition=${RENDER_PARTITION}
${GPU_DIRECTIVES}
#SBATCH --array=0-$((NSHARDS - 1))
#SBATCH --output=${LOGS}/render_%A_%a.out
#SBATCH --error=${LOGS}/render_%A_%a.err

set -euo pipefail
export RUN_DIR="${RUN_DIR}"
./run.sh render-shard \${SLURM_ARRAY_TASK_ID} ${NSHARDS} ${RENDER_EXTRA}
SCRIPT

  RENDER_JID=$(sbatch --parsable \
    --dependency=afterok:"${PLAN_JID}" \
    "${JOB_SCRIPT}")

  echo "  render job : ${RENDER_JID}  (array 0–$((NSHARDS - 1)))"
  echo ""
  echo "Monitor : squeue -j ${PLAN_JID},${RENDER_JID}"

# ── mode: single-node — plan + N parallel shards in one job ──────────────────
elif [[ "${MODE}" == single-node ]]; then

  TOTAL_CPUS=$(( NSHARDS * CPUS_PER_SHARD ))
  TOTAL_MEM=$(( NSHARDS * MEM_PER_SHARD ))

  cat > "${JOB_SCRIPT}" <<SCRIPT
#!/usr/bin/env bash
#SBATCH --job-name=clevr-singlenode
#SBATCH --chdir=${ROOT}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=${TOTAL_CPUS}
#SBATCH --mem=${TOTAL_MEM}G
#SBATCH --time=${RENDER_TIME}
#SBATCH --partition=${RENDER_PARTITION}
${GPU_DIRECTIVES}
#SBATCH --output=${LOGS}/render_%j.out
#SBATCH --error=${LOGS}/render_%j.err
#SBATCH --account=pl0603-01

set -euo pipefail

echo "=== Plan ===" >&2
uv run python dataset/sampler.py \
  --config '${ROOT}/config.yaml' \
  --out '${OUT}/plan.json' ${PLAN_EXTRA}

export RUN_DIR="${RUN_DIR}"
echo "=== Rendering ${NSHARDS} shards in parallel (RUN_DIR=\${RUN_DIR}) ===" >&2

PIDS=()
for i in \$(seq 0 $((NSHARDS - 1))); do
  ./run.sh render-shard \${i} ${NSHARDS} ${RENDER_EXTRA} \
    > '${LOGS}/shard_'\${i}'.log' 2>&1 &
  PIDS+=(\$!)
done

FAILED=0
for i in "\${!PIDS[@]}"; do
  if ! wait "\${PIDS[\$i]}"; then
    echo "Shard \${i} failed — see ${LOGS}/shard_\${i}.log" >&2
    FAILED=1
  fi
done
exit \${FAILED}
SCRIPT

  JID=$(sbatch --parsable "${JOB_SCRIPT}")

  echo "  job : ${JID}  (${NSHARDS} shards in one node)"
  echo ""
  echo "Monitor : squeue -j ${JID}"

else
  echo "Unknown --mode '${MODE}': choose 'array' or 'single-node'" >&2
  exit 1
fi

echo "Logs    : ${LOGS}/"
echo "Output  : ${RUN_DIR}/"
