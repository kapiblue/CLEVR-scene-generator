"""
Emit a 'null-floor' plan: a single scene repeated R times.

Render this with:
  blenderproc run dataset/render_dataset.py -- --plan null_plan.json --out data_null/ --jitter-render-noise

The --jitter-render-noise flag varies the Cycles seed across the identical renders,
so the pixel/feature spread you measure is the *true* render-noise floor. Without
that flag, identical scenes render byte-identical (seed is content-hashed), which
isolates downstream encoder/quantizer noise instead.
"""
import argparse, json, math, random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="null_plan.json")
    ap.add_argument("--repeats", type=int, default=8)
    ap.add_argument("--n-objects", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    COLORS = ["gray", "red", "blue", "green", "brown", "purple", "cyan", "yellow"]
    SHAPES = ["cube", "sphere", "cylinder"]
    MATERIALS = ["Metal", "Rubber"]
    SIZES = [0.5, 0.8]

    SEP_MARGIN = 0.35

    def min_sep(a, b):
        return float(a) + float(b) + SEP_MARGIN

    def place(objs, size):
        for _ in range(200):
            x, y = rng.uniform(-2.6, 2.6), rng.uniform(-2.6, 2.6)
            if all(math.hypot(x - o["position"][0], y - o["position"][1])
                   >= min_sep(size, o["size"]) for o in objs):
                return x, y
        return None

    base = []
    for i in range(args.n_objects):
        size = rng.choice(SIZES)
        xy = place(base, size)
        if xy is None:
            break
        base.append({
            "id": f"o{i}", "shape": rng.choice(SHAPES), "color": rng.choice(COLORS),
            "size": size, "material": rng.choice(MATERIALS),
            "position": [round(xy[0], 3), round(xy[1], 3), 0.0],
            "rotation": [0.0, 0.0, round(rng.uniform(0, 360), 1)],
        })

    R = args.repeats
    frames = [{
        "scene_id": f"null_f{r:03d}", "traj_id": 0, "frame_index": r,
        "objects": base,
        "edit": {"type": "null" if r > 0 else "init", "object_id": None, "detail": {}},
    } for r in range(R)]
    pairs = [{
        "traj_id": 0, "t": r, "scene_id_a": "null_f000", "scene_id_b": f"null_f{r:03d}",
        "edit": {"type": "null", "object_id": None, "detail": {}},
    } for r in range(1, R)]

    plan = {"meta": {"seed": args.seed, "n_trajectories": 1, "n_frames": R,
                     "n_pairs": R - 1, "rotation_unit": "degrees", "purpose": "null_floor"},
            "frames": frames, "pairs": pairs}
    json.dump(plan, open(args.out, "w"))
    print(f"wrote {args.out}: {R} identical-scene frames, {R-1} null pairs")


if __name__ == "__main__":
    main()