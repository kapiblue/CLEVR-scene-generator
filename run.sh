#!/usr/bin/env bash
# Offline dataset rendering for the STROP temporal-consistency study, using uv.
#
# One-time setup:
#   uv sync
#   uv run blenderproc quickstart --custom-blender-path "${ROOT}/blender-4.2.1-linux-x64/blender"
#
# All scene/camera/render parameters live in config.yaml.
#
# Usage:
#   ./run.sh plan [N]              # generate transition plan -> output/plan.json
#   ./run.sh render                # render -> output/data/run_<timestamp>/
#   ./run.sh render-shard 0 4      # render shard 0 of 4 (parallel processes)
#   ./run.sh null                  # null-floor set -> output/data_null/run_<ts>/

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BLENDER="${ROOT}/blender-4.2.1-linux-x64/"
OUT="${ROOT}/output"
CONFIG="${STROP_CONFIG:-${ROOT}/config.yaml}"
mkdir -p "${OUT}"
cd "${ROOT}"

case "${1:-}" in
  plan)
    # N (optional) overrides n_trajectories in the config.
    EXTRA=""
    [ -n "${2:-}" ] && EXTRA="--n-trajectories ${2}"
    uv run python dataset/sampler.py --config "${CONFIG}" --out "${OUT}/plan.json" ${EXTRA}
    ;;

  render)
    # camera/samples/seed all come from the plan's embedded config.
    # Pass --cpu-only to disable OPTIX/CUDA (useful if GPU rendering silently fails).
    EXTRA=""
    [ "${2:-}" = "--cpu-only" ] && EXTRA="--cpu-only"
    uv run blenderproc run --custom-blender-path "${BLENDER}" dataset/render_dataset.py -- \
      --plan "${OUT}/plan.json" --out "${OUT}/data" ${EXTRA}
    ;;

  render-shard)
    SHARD="${2:?shard index}"; NSHARD="${3:?num shards}"
    NFRAMES=$(uv run python -c "import json;print(len(json.load(open('${OUT}/plan.json'))['frames']))")
    PER=$(( (NFRAMES + NSHARD - 1) / NSHARD ))
    START=$(( SHARD * PER ))
    # NOTE: shards must share ONE run dir. Create it once, pass via --run-dir.
    : "${RUN_DIR:?set RUN_DIR to a shared run directory for all shards, e.g. output/data/run_manual}"
    uv run blenderproc run --custom-blender-path "${BLENDER}" dataset/render_dataset.py -- \
      --plan "${OUT}/plan.json" --out "${OUT}/data" --run-dir "${RUN_DIR}" \
      --start "${START}" --limit "${PER}"
    ;;

  null)
    uv run python dataset/make_null_plan.py --config "${CONFIG}" \
      --out "${OUT}/null_plan.json" --repeats 8
    uv run blenderproc run --custom-blender-path "${BLENDER}" dataset/render_dataset.py -- \
      --plan "${OUT}/null_plan.json" --out "${OUT}/data_null" --jitter-render-noise
    echo "Now run the Stage 0 noise analysis on the new run dir under ${OUT}/data_null/."
    ;;

  *)
    echo "usage: $0 {plan [N]|render|render-shard IDX N|null}"
    echo "  parameters live in config.yaml (or \$STROP_CONFIG)"
    echo "  render-shard: set RUN_DIR to a shared dir across shards"
    exit 1
    ;;
esac
