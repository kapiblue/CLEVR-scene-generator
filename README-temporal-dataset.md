# STROP temporal-consistency dataset pipeline

Offline renderer for paired CLEVR-style frames, built on top of
[`cinnmnm/SceneGenerator`](https://github.com/cinnmnm/SceneGenerator).

Drop the `dataset/` folder and `run.sh` into a clone of that repo (they sit
alongside `src/`, `templates/`, `Dockerfile`). Then rebuild the image so the new
files are copied in.

## Why these scripts exist (the one-init constraint)

`RendererAdapter.__init__` calls `bproc.init()`, and `SceneGenerator.generate()`
builds a fresh adapter on every call. BlenderProc's `bproc.init()` is meant to run
**once per process** — looping over `generate()` re-initializes and breaks. So the
dataset cannot be produced by calling the stock API in a Python loop.

`dataset/render_dataset.py` is a custom driver that initializes **once**, then
renders every frame in a plan, calling `bproc.clean_up()` (not re-init) between
frames. It reuses the exact materials, lighting, camera, and shape templates from
the original `renderer_adapter.py`.

## Pieces

- `dataset/sampler.py` — pure-Python transition-graph sampler. No Blender. Walks a
  scene state, applies one typed edit per step (`null` / `pose` / `attribute` /
  `add` / `remove`), and writes a `plan.json` of frames + consecutive pairs. Object
  `id`s are stable across edits, giving ground-truth frame-to-frame correspondence.
- `dataset/render_dataset.py` — BlenderProc driver. Reads `plan.json`, renders each
  frame to `<scene_id>.png` + `<scene_id>_metadata.json`. Resumable (skips frames
  already on disk). `--start`/`--limit` allow sharding across parallel containers.
- `dataset/make_null_plan.py` — emits a one-scene-repeated plan for the render-noise
  floor (Stage 0).
- `run.sh` — wraps the Docker workflow.

## Workflow

```bash
./run.sh build                 # build image (rebuild after editing dataset/*)

# Stage 0 — render-noise floor: render ONE scene 8x with a jittered render seed
./run.sh null                  # -> output/data_null/  (then run your noise analysis)

# Main dataset
./run.sh plan 2000             # host-side, fast: -> output/plan.json (~12k frames)
./run.sh render                # in container, slow: -> output/data/

# Parallel rendering across 4 containers:
./run.sh render-shard 0 4 &
./run.sh render-shard 1 4 &
./run.sh render-shard 2 4 &
./run.sh render-shard 3 4 &
```

Outputs land in `./output/` on the host via a bind mount.

## Determinism / the null floor

By default the Cycles seed is **hashed from scene content**, so two frames with
identical objects render byte-identically. That makes a `null` pair a true zero in
pixel space — any program-ID difference on a null pair then comes purely from the
encoder/quantizer, not the renderer.

To measure the *render* noise instead, render the null plan with
`--jitter-render-noise` (what `./run.sh null` does): the seed varies across the
identical renders, so the pixel/DINO-feature spread you observe is the render-noise
floor. Run both views: the gap between "identical-pixels, two encodings" and
"jittered renders" separates model nondeterminism from render nondeterminism.

`--samples` (default 512) trades speed for noise. For a fast first pass, drop it
(e.g. `--samples 128`) — but characterize the null floor at whatever sample count
you train on, since the floor depends on it.

## Metadata each frame carries

`<scene_id>_metadata.json` is the original `SceneRequest` shape plus extra fields
the training/eval code uses:

```json
{
  "scene_id": "t000123_f004",
  "object_rotation_unit": "degrees",
  "objects": [ ... SceneObject list ... ],
  "traj_id": 123,
  "frame_index": 4,
  "split": "train",
  "edit": {"type": "pose", "object_id": "o2", "detail": {"from": [...], "to": [...]}}
}
```

`output/data/dataset_plan.json` is a copy of the plan, including the `pairs` list
(`scene_id_a`, `scene_id_b`, `edit`, `split`) that the Siamese training loop
iterates over. Every frame also carries a structural `signature` used for the
leakage guarantees below.

## Avoiding train/test leakage

The split is decided once, at plan time, and frozen into the data (`split` field on
every frame and pair). The split is **trajectory-level and dedup-safe**:

- **Atomic trajectories.** Whole trajectories go to one split. Because every
  consistency pair lives inside a single trajectory, no pair can straddle a split
  boundary — the thing the consistency loss is defined on never cross-contaminates.
- **Signature dedup.** Each scene gets an order-invariant structural signature
  (multiset of per-object attributes + position quantized to `SIG_POS_GRID`). If two
  trajectories share any signature, a union-find forces them into the **same** split,
  so a structural near-duplicate can never appear on both sides. Tune aggressiveness
  with `SIG_POS_GRID` (coarser grid = more conservative).
- **Stable hashing.** Signatures use `hashlib`, not Python's salted `hash()`, so
  splits are reproducible across runs and machines.
- **Per-trajectory seeds.** `Random(seed + traj_id)` makes trajectories independent
  and individually regenerable; the plan is byte-identical across runs.

`build_plan` calls `verify_no_leak`, which **raises** if any trajectory straddles a
split, any signature crosses splits, or any pair is split-inconsistent. Generation
fails loudly rather than producing a leaky dataset.

What this does **not** cover (handle in the eval code):

- **Feature-space near-duplicates.** Structural signatures catch identical layouts,
  not "visually almost the same." The Stage 0 analysis script adds a DINO-feature
  nearest-neighbor check across splits and flags/drops test frames within ε of any
  train frame.
- **Probe-context leakage.** For the attribute-token and LLM-decoding probes, draw
  the few-shot/in-context pool only from trajectories disjoint from the tokenizer's
  test split, so "tokenizer never saw it" and "probe context never saw it" both hold.

Set proportions with `--split-sizes`, e.g. `train:0.7,val:0.15,test:0.15` (or pass
as the 3rd arg to `./run.sh plan`). The realized trajectory counts are written to
`meta.split_traj_counts` so the actual split is auditable, not assumed.

## Notes / caveats

- **Collisions**: the sampler enforces a center-to-center separation (`MIN_SEP`) so
  objects don't interpenetrate; the renderer itself does no validation.
- **Shadows**: moving/removing one object changes its cast shadow and can re-shade
  neighbors, so a single-object edit is *not* a single-region pixel edit. Compute
  your ground-truth "what changed" mask empirically from the before/after
  DINO-feature difference rather than from object silhouettes.
- **Edit weights** are tunable via `--edit-weights`. The default over-samples `pose`
  (the cleanest count-preserving signal) and keeps enough `add`/`remove` for the
  harder set-distance evaluation.
