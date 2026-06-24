# STROP temporal-consistency dataset pipeline

Offline renderer for paired CLEVR-style frames, built on top of
[`cinnmnm/SceneGenerator`](https://github.com/cinnmnm/SceneGenerator).

Drop the `dataset/` folder, `run.sh`, `pyproject.toml`, and `INSTALL.md` into a
clone (or fork) of that repo, alongside `src/` and `templates/`. Then `uv sync`
(see `INSTALL.md`). The `Dockerfile` from the original repo is no longer used.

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
- `config.yaml` — single source of truth: object sizes, scene counts, separation,
  edit weights, splits, camera (extrinsics + intrinsics), and render settings. Both
  the sampler and renderer read it, and it is snapshotted into every plan.
- `dataset/sceneconfig.py` — shared config loader + camera projection / object
  visibility test, imported by both sampler and renderer so optics never diverge.
- `run.sh` — wraps the uv workflow (`uv run ...`).

## Workflow

All parameters live in `config.yaml` (or `$STROP_CONFIG`). Setup is via **uv** — see
`INSTALL.md`. BlenderProc renders inside its own Blender 4.2.1; the sampler runs in
the venv.

```bash
uv sync                            # one-time
uv run blenderproc quickstart      # one-time: download Blender 4.2.1

# Stage 0 — render-noise floor
./run.sh null                      # -> output/data_null/run_<timestamp>/

# Main dataset
./run.sh plan 2000                 # host-side -> output/plan.json
./run.sh render                    # -> output/data/run_<timestamp>/

# Parallel rendering: all shards share ONE run dir
RUN_DIR=output/data/run_manual ./run.sh render-shard 0 4 &
RUN_DIR=output/data/run_manual ./run.sh render-shard 1 4 &
RUN_DIR=output/data/run_manual ./run.sh render-shard 2 4 &
RUN_DIR=output/data/run_manual ./run.sh render-shard 3 4 &
wait
```

Each render creates a fresh timestamped run dir under `output/data/`, partitioned
on disk into `train/`, `val/`, and `test/` subdirs (a frame is written to the subdir
matching its `split`). The run dir also holds a copy of the plan (`dataset_plan.json`)
and a `render_manifest.json` recording the exact samples/seed/camera used:

```
output/data/run_<timestamp>/
  train/   t000000_f000.png  t000000_f000_metadata.json  ...
  val/     ...
  test/    ...
  dataset_plan.json
  render_manifest.json
```

### Changing parameters

Edit `config.yaml`. Object count range is `scene.n_min`/`scene.n_max` (currently
1-7). To shrink the largest objects, lower `attributes.sizes.large`. Colors are a
name->RGBA map under `attributes.colors` — add a color in ONE place and both the
sampler and renderer pick it up; the renderer asserts every color used has an RGB
entry, so a typo fails loudly rather than rendering white. Keep colors perceptually
distinct (not a fine gradient) so the dedup signature and attribute analyses stay
meaningful.
To change how spread out scenes are, adjust `scene.sep_margin`. Camera optics
(`camera.lens_mm`, `sensor_width_mm`, extrinsics) are used by BOTH the visibility
test and the render, so they can't drift apart. After any change, **regenerate the
plan** (`./run.sh plan`) and render into a fresh run dir.

### Objects fully in frame

Placement is not a fixed rectangle — the visible ground region is a perspective
trapezoid. The sampler projects each object's bounding extent (base + top, accounting
for height) through the configured camera and rejects any placement / pose / size
edit that would clip. `verify_no_leak` asserts every object in every frame projects
fully in-frame, so off-frame objects fail at generation time, not by eye.

### Speeding up generation

Rendering dominates wall-clock. Options, roughly by impact:
- **GPU**: enable Cycles GPU if available (often 5-20x). 
- **Fewer samples**: lower `render.samples` (512 -> 128 or 64) for non-final passes;
  characterize the null floor at whatever sample count you train on.
- **Shard** across processes (`render-shard`); scales near-linearly on multi-core.
- **Cache DINO features** once rendered so training never re-runs the ViT (the
  biggest *downstream* speedup).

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