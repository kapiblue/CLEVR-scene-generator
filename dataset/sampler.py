"""
Transition-graph sampler for STROP temporal-consistency experiments.

Pure Python, no Blender. Produces a "render plan": a list of frames, each a
SceneRequest-compatible dict, grouped into trajectories. Consecutive frames in a
trajectory differ by exactly one typed edit, recorded so the training/eval code
knows the ground-truth change.

Edit types:
  null      : identical scene re-rendered (render-noise / quantizer-noise floor)
  pose      : one object's position (and optionally rotation) perturbed by a small delta
  attribute : one object's color/material/size changed, position fixed
  add       : one object added (collision-checked)
  remove    : one object removed

Object ids are STABLE across edits within a trajectory (a removed object's id is
retired; an added object gets a fresh id), giving ground-truth correspondence
between frames for the position-aligned vs. set-based program-ID metrics.
"""

import argparse
import hashlib
import json
import math
import random
from dataclasses import dataclass, field, asdict
from typing import List, Optional

# ---- CLEVR attribute vocabulary (matches renderer_adapter.color_map + templates) ----
COLORS = ["gray", "red", "blue", "green", "brown", "purple", "cyan", "yellow"]
SHAPES = ["cube", "sphere", "cylinder"]
MATERIALS = ["Metal", "Rubber"]
SIZES = {"small": 0.5, "large": 0.8}        # name -> scale used by the renderer

# Ground-plane placement bounds (x, y). CLEVR-ish tabletop.
XY_MIN, XY_MAX = -2.6, 2.6
# Non-overlap is enforced as a SIZE-AWARE pairwise minimum center-to-center
# distance: dist(a, b) >= radius(a) + radius(b) + SEP_MARGIN.
#   - size is the object scale (small=0.5, large=0.8); we use it directly as the
#     footprint radius. This is conservative for cubes (rendered at size/sqrt(2))
#     and matches spheres/cylinders, so objects never interpenetrate.
#   - SEP_MARGIN adds a visible gap so adjacent objects don't merely touch.
SEP_MARGIN = 0.35
MAX_PLACEMENT_TRIES = 200


def _radius(size: float) -> float:
    """Footprint radius used for collision checks. Conservative (uses full size)."""
    return float(size)


def _min_sep(size_a: float, size_b: float) -> float:
    return _radius(size_a) + _radius(size_b) + SEP_MARGIN

# Position quantization (grid cells) used only for the structural near-duplicate
# signature, NOT for rendering. Coarser grid -> more aggressive dedup.
SIG_POS_GRID = 0.5


def scene_signature(objects: List[dict]) -> str:
    """
    Stable, order-invariant structural fingerprint of a scene. Two scenes with the
    same multiset of (shape, color, size, material, quantized-x, quantized-y) get
    the same signature. Used to guarantee no near-duplicate scene appears in two
    splits. Uses hashlib (NOT Python's salted hash()) so it is stable across runs
    and machines.
    """
    items = []
    for o in objects:
        qx = round(o["position"][0] / SIG_POS_GRID)
        qy = round(o["position"][1] / SIG_POS_GRID)
        items.append((o["shape"], o["color"], round(float(o["size"]), 3),
                      o["material"], qx, qy))
    items.sort()
    blob = json.dumps(items, sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


@dataclass
class Obj:
    id: str
    shape: str
    color: str
    size: float
    material: str
    position: List[float]                       # [x, y, z]; z=0 sits on ground
    rotation: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])

    def to_scene_object(self) -> dict:
        # Matches models.SceneObject field names exactly.
        return {
            "id": self.id,
            "shape": self.shape,
            "color": self.color,
            "size": self.size,
            "material": self.material,
            "position": list(self.position),
            "rotation": list(self.rotation),
        }


def _sep_ok(x: float, y: float, size: float, objs: List[Obj]) -> bool:
    """True if an object of the given size placed at (x, y) clears all of objs
    by the size-aware minimum separation."""
    for o in objs:
        dx, dy = x - o.position[0], y - o.position[1]
        if math.hypot(dx, dy) < _min_sep(size, o.size):
            return False
    return True


def _sample_xy(objs: List[Obj], size: float, rng: random.Random) -> Optional[tuple]:
    for _ in range(MAX_PLACEMENT_TRIES):
        x = rng.uniform(XY_MIN, XY_MAX)
        y = rng.uniform(XY_MIN, XY_MAX)
        if _sep_ok(x, y, size, objs):
            return x, y
    return None


def _new_object(objs: List[Obj], rng: random.Random, oid: str) -> Optional[Obj]:
    # Pick size FIRST: the required separation depends on it, so position must be
    # sampled against the chosen size.
    size_name = rng.choice(list(SIZES.keys()))
    size = SIZES[size_name]
    xy = _sample_xy(objs, size, rng)
    if xy is None:
        return None
    return Obj(
        id=oid,
        shape=rng.choice(SHAPES),
        color=rng.choice(COLORS),
        size=size,
        material=rng.choice(MATERIALS),
        position=[round(xy[0], 3), round(xy[1], 3), 0.0],
        rotation=[0.0, 0.0, round(rng.uniform(0, 360), 1)],
    )


def _initial_scene(rng: random.Random, n_min: int, n_max: int, id_counter: list) -> List[Obj]:
    n = rng.randint(n_min, n_max)
    objs: List[Obj] = []
    while len(objs) < n:
        o = _new_object(objs, rng, oid=f"o{id_counter[0]}")
        if o is None:
            break  # ran out of room; accept whatever placed
        id_counter[0] += 1
        objs.append(o)
    return objs


# ---------------- edits ----------------
# Each returns (new_objs, edit_record) or None if the edit can't apply to this state.

def edit_null(objs, rng, id_counter):
    return [Obj(**asdict(o)) for o in objs], {"type": "null", "object_id": None, "detail": {}}


def edit_pose(objs, rng, id_counter, max_delta=0.6, rotate=True):
    if not objs:
        return None
    idx = rng.randrange(len(objs))
    target = objs[idx]
    others = [o for i, o in enumerate(objs) if i != idx]
    # try a small displacement that keeps separation
    for _ in range(MAX_PLACEMENT_TRIES):
        ang = rng.uniform(0, 2 * math.pi)
        r = rng.uniform(0.15, max_delta)
        nx = min(max(target.position[0] + r * math.cos(ang), XY_MIN), XY_MAX)
        ny = min(max(target.position[1] + r * math.sin(ang), XY_MIN), XY_MAX)
        if _sep_ok(nx, ny, target.size, others):
            new = [Obj(**asdict(o)) for o in objs]
            old_pos = list(new[idx].position)
            new[idx].position = [round(nx, 3), round(ny, 3), 0.0]
            if rotate:
                new[idx].rotation = [0.0, 0.0, round(rng.uniform(0, 360), 1)]
            return new, {"type": "pose", "object_id": target.id,
                         "detail": {"from": old_pos, "to": new[idx].position}}
    return None


def edit_attribute(objs, rng, id_counter):
    if not objs:
        return None
    idx = rng.randrange(len(objs))
    target = objs[idx]
    others = [o for i, o in enumerate(objs) if i != idx]

    # Candidate attributes. A size change alters the object's footprint, so it is
    # only allowed if the NEW size still clears all neighbors (otherwise growing a
    # small object into a large one would silently overlap its neighbors). We build
    # the set of valid attribute kinds for this target, then pick among them.
    valid = ["color", "material"]
    cur_is_large = abs(target.size - SIZES["large"]) < 1e-6
    new_size = SIZES["small"] if cur_is_large else SIZES["large"]
    size_ok = all(
        math.hypot(target.position[0] - o.position[0],
                   target.position[1] - o.position[1]) >= _min_sep(new_size, o.size)
        for o in others)
    if size_ok:
        valid.append("size")

    attr = rng.choice(valid)
    new = [Obj(**asdict(o)) for o in objs]
    if attr == "color":
        choices = [c for c in COLORS if c != target.color]
        old, val = target.color, rng.choice(choices)
        new[idx].color = val
    elif attr == "material":
        choices = [m for m in MATERIALS if m != target.material]
        old, val = target.material, rng.choice(choices)
        new[idx].material = val
    else:  # size (already validated to clear neighbors)
        old, val = target.size, new_size
        new[idx].size = val
    return new, {"type": "attribute", "object_id": target.id,
                 "detail": {"attr": attr, "from": old, "to": val}}


def edit_add(objs, rng, id_counter, n_max=10):
    if len(objs) >= n_max:
        return None
    o = _new_object(objs, rng, oid=f"o{id_counter[0]}")
    if o is None:
        return None
    id_counter[0] += 1
    new = [Obj(**asdict(x)) for x in objs] + [o]
    return new, {"type": "add", "object_id": o.id, "detail": {"shape": o.shape, "color": o.color}}


def edit_remove(objs, rng, id_counter, n_min=3):
    if len(objs) <= n_min:
        return None
    idx = rng.randrange(len(objs))
    removed = objs[idx]
    new = [Obj(**asdict(o)) for i, o in enumerate(objs) if i != idx]
    return new, {"type": "remove", "object_id": removed.id, "detail": {}}


EDIT_FUNCS = {
    "null": edit_null,
    "pose": edit_pose,
    "attribute": edit_attribute,
    "add": edit_add,
    "remove": edit_remove,
}


def _assign_splits(traj_ids, traj_signatures, split_sizes, base_seed):
    """
    Assign each trajectory to a split, atomically, with two guarantees:
      1. Whole trajectories go to one split (no frame/pair straddles a boundary).
      2. No scene SIGNATURE appears in more than one split. If two trajectories
         share any signature, they are forced into the SAME split (union-find),
         so structural near-duplicates can never cross the train/test boundary.

    split_sizes: dict like {"train":0.8,"val":0.1,"test":0.1}; values are
    proportions (normalized internally).
    """
    # union-find over trajectories that share any signature
    parent = {t: t for t in traj_ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    sig_to_traj = {}
    for t in traj_ids:
        for sig in traj_signatures[t]:
            if sig in sig_to_traj:
                union(sig_to_traj[sig], t)
            else:
                sig_to_traj[sig] = t

    # group trajectories into connected components (duplicate-linked clusters)
    comps = {}
    for t in traj_ids:
        comps.setdefault(find(t), []).append(t)
    components = list(comps.values())

    # deterministic shuffle of components, then greedily fill splits to target sizes
    rng = random.Random(base_seed ^ 0x5151)
    rng.shuffle(components)

    names = list(split_sizes.keys())
    total = sum(split_sizes.values())
    n_traj = len(traj_ids)
    targets = {k: split_sizes[k] / total * n_traj for k in names}
    counts = {k: 0 for k in names}
    assignment = {}
    for comp in components:
        # assign whole component to the split that is most under its target
        deficit = {k: targets[k] - counts[k] for k in names}
        choice = max(names, key=lambda k: deficit[k])
        for t in comp:
            assignment[t] = choice
        counts[choice] += len(comp)
    return assignment, counts


def build_plan(args) -> dict:
    edit_types = list(args.edit_weights.keys())
    weights = list(args.edit_weights.values())

    frames = []          # flat list of frame dicts
    pairs = []           # pair dicts
    traj_signatures = {} # traj_id -> set of scene signatures
    traj_ids = []

    traj_id = 0
    while traj_id < args.n_trajectories:
        # Per-trajectory derived seed: trajectories are independent and any one
        # can be regenerated in isolation (reproducible split slices).
        rng = random.Random(args.seed + traj_id)
        id_counter = [0]
        objs = _initial_scene(rng, args.n_min, args.n_max, id_counter)
        if len(objs) < args.n_min:
            traj_id += 1
            continue  # placement failed badly; skip this id (keep ids stable)
        traj_len = rng.randint(args.traj_min, args.traj_max)

        sigs = set()
        traj_frames = []
        traj_pairs = []

        init_objs = [o.to_scene_object() for o in objs]
        prev_scene_id = f"t{traj_id:06d}_f000"
        sig0 = scene_signature(init_objs)
        sigs.add(sig0)
        traj_frames.append({
            "scene_id": prev_scene_id, "traj_id": traj_id, "frame_index": 0,
            "objects": init_objs, "signature": sig0,
            "edit": {"type": "init", "object_id": None, "detail": {}},
        })

        f = 1
        attempts = 0
        while f < traj_len and attempts < traj_len * 10:
            attempts += 1
            etype = rng.choices(edit_types, weights=weights, k=1)[0]
            result = EDIT_FUNCS[etype](objs, rng, id_counter)
            if result is None:
                continue
            new_objs, rec = result
            obj_dicts = [o.to_scene_object() for o in new_objs]
            scene_id = f"t{traj_id:06d}_f{f:03d}"
            sig = scene_signature(obj_dicts)
            sigs.add(sig)
            traj_frames.append({
                "scene_id": scene_id, "traj_id": traj_id, "frame_index": f,
                "objects": obj_dicts, "signature": sig, "edit": rec,
            })
            traj_pairs.append({
                "traj_id": traj_id, "t": f - 1,
                "scene_id_a": prev_scene_id, "scene_id_b": scene_id,
                "edit": rec,
            })
            objs = new_objs
            prev_scene_id = scene_id
            f += 1

        frames.extend(traj_frames)
        pairs.extend(traj_pairs)
        traj_signatures[traj_id] = sigs
        traj_ids.append(traj_id)
        traj_id += 1

    # --- trajectory-level split, dedup-safe ---
    assignment, counts = _assign_splits(
        traj_ids, traj_signatures, args.split_sizes, args.seed)
    for fr in frames:
        fr["split"] = assignment[fr["traj_id"]]
    for pr in pairs:
        pr["split"] = assignment[pr["traj_id"]]

    return {
        "meta": {
            "seed": args.seed,
            "n_trajectories": len(traj_ids),
            "edit_weights": args.edit_weights,
            "split_sizes": args.split_sizes,
            "split_traj_counts": counts,
            "sig_pos_grid": SIG_POS_GRID,
            "n_frames": len(frames),
            "n_pairs": len(pairs),
            "rotation_unit": "degrees",
        },
        "frames": frames,
        "pairs": pairs,
    }


def verify_no_leak(plan):
    """Hard assertions that the split is leak-free. Raises on any violation."""
    frames = plan["frames"]
    pairs = plan["pairs"]
    f_by_id = {fr["scene_id"]: fr for fr in frames}

    # 1. each trajectory lives in exactly one split
    traj_split = {}
    for fr in frames:
        s = traj_split.setdefault(fr["traj_id"], fr["split"])
        assert fr["split"] == s, f"traj {fr['traj_id']} straddles splits"

    # 2. no signature appears in more than one split
    sig_split = {}
    for fr in frames:
        prev = sig_split.setdefault(fr["signature"], fr["split"])
        assert prev == fr["split"], (
            f"signature {fr['signature']} leaks across {prev} and {fr['split']}")

    # 3. every pair is split-consistent and references existing frames
    for pr in pairs:
        a, b = f_by_id[pr["scene_id_a"]], f_by_id[pr["scene_id_b"]]
        assert a["split"] == b["split"] == pr["split"], (
            f"pair {pr['scene_id_a']}->{pr['scene_id_b']} straddles a split")

    # 4. no frame contains interpenetrating objects (size-aware separation).
    #    Catches the overlap-artifact class of bug at generation time rather than
    #    leaving it to be spotted by eye in a render.
    for fr in frames:
        objs = fr["objects"]
        for i in range(len(objs)):
            for j in range(i + 1, len(objs)):
                oi, oj = objs[i], objs[j]
                d = math.hypot(oi["position"][0] - oj["position"][0],
                               oi["position"][1] - oj["position"][1])
                need = _min_sep(oi["size"], oj["size"])
                assert d >= need - 1e-6, (
                    f"overlap in {fr['scene_id']}: objects {oi['id']},{oj['id']} "
                    f"dist={d:.3f} < required {need:.3f}")
    return True


def parse_weights(s: str) -> dict:
    # e.g. "null:0.15,pose:0.4,attribute:0.25,add:0.1,remove:0.1"
    out = {}
    for tok in s.split(","):
        k, v = tok.split(":")
        out[k.strip()] = float(v)
    return out


def parse_splits(s: str) -> dict:
    # e.g. "train:0.8,val:0.1,test:0.1"
    out = {}
    for tok in s.split(","):
        k, v = tok.split(":")
        out[k.strip()] = float(v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="plan.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-trajectories", type=int, default=2000)
    ap.add_argument("--traj-min", type=int, default=4)
    ap.add_argument("--traj-max", type=int, default=8)
    ap.add_argument("--n-min", type=int, default=3)
    ap.add_argument("--n-max", type=int, default=10)
    ap.add_argument("--edit-weights",
                    default="null:0.15,pose:0.40,attribute:0.25,add:0.10,remove:0.10")
    ap.add_argument("--split-sizes", default="train:0.8,val:0.1,test:0.1",
                    help="trajectory-level split proportions, e.g. "
                         "'train:0.8,val:0.1,test:0.1'")
    args = ap.parse_args()
    args.edit_weights = parse_weights(args.edit_weights)
    args.split_sizes = parse_splits(args.split_sizes)

    plan = build_plan(args)
    verify_no_leak(plan)  # raises if any leak path is open
    with open(args.out, "w") as fh:
        json.dump(plan, fh)
    m = plan["meta"]
    print(f"wrote {args.out}: {m['n_frames']} frames, {m['n_pairs']} pairs, "
          f"{m['n_trajectories']} trajectories")
    print("split traj counts:", m["split_traj_counts"])
    # frame/pair counts per split + edit histogram
    from collections import Counter
    fsplit = Counter(fr["split"] for fr in plan["frames"])
    psplit = Counter(pr["split"] for pr in plan["pairs"])
    print("frames per split:", dict(fsplit))
    print("pairs per split:", dict(psplit))
    hist = Counter(p["edit"]["type"] for p in plan["pairs"])
    print("pair edit histogram:", dict(hist))
    print("leak check: PASSED")


if __name__ == "__main__":
    main()