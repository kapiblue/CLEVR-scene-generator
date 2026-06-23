#!/usr/bin/env bash
# End-to-end offline dataset rendering for the STROP temporal-consistency study.
#
# Usage:
#   ./run.sh build                 # build the docker image (once)
#   ./run.sh null                  # render the null-floor set (Stage 0)
#   ./run.sh plan                  # generate the main transition plan (host, fast)
#   ./run.sh render                # render the main dataset (slow, in container)
#   ./run.sh render-shard 0 4      # render shard 0 of 4 (parallel containers)
#
# The sampler runs on the HOST (pure Python, no Blender). Only rendering needs the
# container. Outputs land in ./output/ on the host via a bind mount.

set -euo pipefail
IMG=clevr-gen
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${ROOT}/output"
mkdir -p "${OUT}"

case "${1:-}" in
  build)
    docker build -t "${IMG}" "${ROOT}"
    ;;

  null)
    # Stage 0: characterize render noise. Repeat one scene; jitter the render seed.
    python3 "${ROOT}/dataset/make_null_plan.py" --out "${OUT}/null_plan.json" --repeats 8
    docker run --rm -v "${OUT}:/workspace/output" "${IMG}" \
      blenderproc run dataset/render_dataset.py -- \
        --plan output/null_plan.json --out output/data_null --jitter-render-noise
    echo "Now run the noise analysis (Stage 0) on output/data_null/."
    ;;

  plan)
    python3 "${ROOT}/dataset/sampler.py" \
      --out "${OUT}/plan.json" \
      --n-trajectories "${2:-2000}" \
      --traj-min 4 --traj-max 8 --n-min 3 --n-max 10 \
      --edit-weights "null:0.15,pose:0.40,attribute:0.25,add:0.10,remove:0.10" \
      --split-sizes "${3:-train:0.8,val:0.1,test:0.1}"
    ;;

  render)
    docker run --rm -v "${OUT}:/workspace/output" "${IMG}" \
      blenderproc run dataset/render_dataset.py \
        --plan output/plan.json \
        --out output/data
    ;;

  render-shard)
    # $2 = shard index, $3 = number of shards. Each container renders a strided slice
    # via --start; combine with --limit for a contiguous block instead if preferred.
    SHARD="${2:?shard index}"; NSHARD="${3:?num shards}"
    NFRAMES=$(python3 -c "import json;print(len(json.load(open('${OUT}/plan.json'))['frames']))")
    PER=$(( (NFRAMES + NSHARD - 1) / NSHARD ))
    START=$(( SHARD * PER ))
    docker run --rm -v "${OUT}:/workspace/output" "${IMG}" \
      blenderproc run dataset/render_dataset.py \
        --plan output/plan.json --out output/data --start "${START}" --limit "${PER}"
    ;;

  *)
    echo "usage: $0 {build|null|plan [N] [SPLITS]|render|render-shard IDX N}"
    echo "  SPLITS e.g. 'train:0.8,val:0.1,test:0.1'"
    exit 1
    ;;
esac
