"""
Emit a 'null-floor' plan: a single scene repeated R times.

Render this with:
  blenderproc run dataset/render_dataset.py -- --plan null_plan.json --out output/data_null --jitter-render-noise

The --jitter-render-noise flag varies the Cycles seed across the identical renders,
so the pixel/feature spread you measure is the *true* render-noise floor. Without
that flag, identical scenes render byte-identical (seed is content-hashed), which
isolates downstream encoder/quantizer noise instead.

Uses the same config (sizes, separation, camera/visibility) as the main sampler, so
the base scene obeys non-overlap and full-frame visibility, and the plan embeds the
config the renderer needs.
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sceneconfig as sc
import sampler as smp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="null_plan.json")
    ap.add_argument("--repeats", type=int, default=8)
    ap.add_argument("--n-objects", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    cfg = sc.load_config(args.config)
    smp.configure(cfg)

    rng = random.Random(args.seed)
    # place n objects using the SAME placement logic (separation + visibility)
    objs = []
    idc = [0]
    while len(objs) < args.n_objects:
        o = smp._new_object(objs, rng, oid=f"o{idc[0]}")
        if o is None:
            break
        idc[0] += 1
        objs.append(o)
    base = [o.to_scene_object() for o in objs]

    R = args.repeats
    frames = [{
        "scene_id": f"null_f{r:03d}", "traj_id": 0, "frame_index": r,
        "objects": base, "signature": smp.scene_signature(base), "split": "test",
        "edit": {"type": "null" if r > 0 else "init", "object_id": None, "detail": {}},
    } for r in range(R)]
    pairs = [{
        "traj_id": 0, "t": r, "scene_id_a": "null_f000", "scene_id_b": f"null_f{r:03d}",
        "edit": {"type": "null", "object_id": None, "detail": {}}, "split": "test",
    } for r in range(1, R)]

    plan = {"meta": {"seed": args.seed, "n_trajectories": 1, "n_frames": R,
                     "n_pairs": R - 1, "rotation_unit": cfg.get("rotation_unit", "degrees"),
                     "purpose": "null_floor", "config": cfg},
            "frames": frames, "pairs": pairs}
    json.dump(plan, open(args.out, "w"))
    print(f"wrote {args.out}: {len(base)} objects, {R} identical-scene frames, {R-1} null pairs")


if __name__ == "__main__":
    main()
