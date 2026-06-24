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
import logging
import math
import os
import random
import sys
from dataclasses import dataclass, field, asdict
from typing import List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sceneconfig as sc

log = logging.getLogger("strop.sampler")


def _progress(iterable, total=None, desc=""):
    """tqdm progress bar if available, else a plain iterator."""
    try:
        from tqdm import tqdm
        return tqdm(iterable, total=total, desc=desc, unit="traj")
    except Exception:
        return iterable


def setup_logging(logfile=None, level=logging.INFO):
    handlers = [logging.StreamHandler()]
    if logfile:
        handlers.append(logging.FileHandler(logfile))
    logging.basicConfig(
        level=level, handlers=handlers,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        force=True)

# ---- module-level parameters, populated from config by configure() ----
# Defaults mirror config.yaml so importing the module before configure() still works
# for unit tests, but the CLI always calls configure() with the real config.
COLORS: list = ["gray", "red", "blue", "green", "brown", "purple", "cyan", "yellow"]
SHAPES: list = ["cube", "sphere", "cylinder"]
MATERIALS: list = ["Metal", "Rubber"]
SIZES: dict = {"small": 0.5, "large": 0.8}
PLACEMENT_BOX = {"x_min": -4.0, "x_max": 4.0, "y_min": -4.0, "y_max": 4.0}
SEP_MARGIN = 0.35
POSE_MIN_DELTA = 0.4
POSE_MAX_DELTA = 0.6
MAX_PLACEMENT_TRIES = 200
SIG_POS_GRID = 0.5
CAMERA = None          # sceneconfig.Camera, set by configure()
CONFIG = None          # full config dict


def configure(cfg: dict):
    """Populate module globals from a loaded config dict."""
    global COLORS, SHAPES, MATERIALS, SIZES, PLACEMENT_BOX, SEP_MARGIN
    global POSE_MAX_DELTA, POSE_MIN_DELTA, MAX_PLACEMENT_TRIES, SIG_POS_GRID, CAMERA, CONFIG
    CONFIG = cfg
    a = cfg["attributes"]
    COLORS = list(a["colors"].keys())   # colors is a name->RGBA dict in config
    SHAPES = list(a["shapes"])
    MATERIALS = list(a["materials"])
    SIZES = dict(a["sizes"])
    s = cfg["scene"]
    SEP_MARGIN = s["sep_margin"]
    POSE_MAX_DELTA = s["pose_max_delta"]
    POSE_MIN_DELTA = s.get("pose_min_delta", 0.15)
    MAX_PLACEMENT_TRIES = s["max_placement_tries"]
    SIG_POS_GRID = s["sig_pos_grid"]
    PLACEMENT_BOX = dict(cfg["placement_box"])
    CAMERA = sc.Camera(cfg["camera"])


def _radius(size: float) -> float:
    """Footprint radius used for collision checks. Conservative (uses full size)."""
    return float(size)


def _min_sep(size_a: float, size_b: float) -> float:
    return _radius(size_a) + _radius(size_b) + SEP_MARGIN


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


def _sample_xy(objs: List[Obj], size: float, shape: str, rng: random.Random) -> Optional[tuple]:
    """Sample (x,y) within the placement box that (a) clears all objs by the
    size-aware separation AND (b) projects fully inside the camera frame.

    Rounds the candidate to the stored precision (3dp) BEFORE checking, so the
    validated position is exactly the one written to the plan (no unrounded/rounded
    visibility gap, which can clip far-from-camera objects after rounding)."""
    box = PLACEMENT_BOX
    for _ in range(MAX_PLACEMENT_TRIES):
        x = round(rng.uniform(box["x_min"], box["x_max"]), 3)
        y = round(rng.uniform(box["y_min"], box["y_max"]), 3)
        if not _sep_ok(x, y, size, objs):
            continue
        if CAMERA is not None and not CAMERA.object_fully_visible(x, y, size, shape):
            continue
        return x, y
    return None


def _visible(x: float, y: float, size: float, shape: str) -> bool:
    return CAMERA is None or CAMERA.object_fully_visible(x, y, size, shape)


def _sample_rotation(shape: str, rng: random.Random) -> List[float]:
    """Random z-rotation, except spheres (rotation is visually meaningless)."""
    if shape == "sphere":
        return [0.0, 0.0, 0.0]
    return [0.0, 0.0, round(rng.uniform(0, 360), 1)]


def _new_object(objs, rng, oid):
    # Pick size and shape FIRST: separation depends on size, visibility depends on
    # both, so position must be sampled against the chosen size+shape.
    size_name = rng.choice(list(SIZES.keys()))
    size = SIZES[size_name]
    shape = rng.choice(SHAPES)
    xy = _sample_xy(objs, size, shape, rng)
    if xy is None:
        return None
    return Obj(
        id=oid,
        shape=shape,
        color=rng.choice(COLORS),
        size=size,
        material=rng.choice(MATERIALS),
        position=[round(xy[0], 3), round(xy[1], 3), 0.0],
        rotation=_sample_rotation(shape, rng),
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


def edit_pose(objs, rng, id_counter, max_delta=None, rotate=True):
    if not objs:
        return None
    if max_delta is None:
        max_delta = POSE_MAX_DELTA
    idx = rng.randrange(len(objs))
    target = objs[idx]
    others = [o for i, o in enumerate(objs) if i != idx]
    box = PLACEMENT_BOX
    # try a small displacement that keeps separation AND stays fully in frame
    for _ in range(MAX_PLACEMENT_TRIES):
        ang = rng.uniform(0, 2 * math.pi)
        r = rng.uniform(POSE_MIN_DELTA, max_delta)
        nx = round(min(max(target.position[0] + r * math.cos(ang), box["x_min"]), box["x_max"]), 3)
        ny = round(min(max(target.position[1] + r * math.sin(ang), box["y_min"]), box["y_max"]), 3)
        # clamping to the box edge can shrink the realized move below the minimum;
        # require the ACTUAL displacement to still meet pose_min_delta (so a pose
        # edit is always a meaningful translation, never a near-null).
        realized = math.hypot(nx - target.position[0], ny - target.position[1])
        if realized < POSE_MIN_DELTA - 1e-6:
            continue
        if not _sep_ok(nx, ny, target.size, others):
            continue
        if not _visible(nx, ny, target.size, target.shape):
            continue
        new = [Obj(**asdict(o)) for o in objs]
        old_pos = list(new[idx].position)
        new[idx].position = [nx, ny, 0.0]
        if rotate and target.shape != "sphere":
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
    size_names = list(SIZES.keys())
    cur_name = min(size_names, key=lambda n: abs(SIZES[n] - target.size))
    candidates = [SIZES[n] for n in size_names if n != cur_name]
    new_size = rng.choice(candidates)
    size_ok = all(
        math.hypot(target.position[0] - o.position[0],
                   target.position[1] - o.position[1]) >= _min_sep(new_size, o.size)
        for o in others)
    # A larger object is also taller, so it can clip the top of the frame even if
    # the base was fine. Require the grown object to still project fully in-frame.
    if size_ok and _visible(target.position[0], target.position[1], new_size, target.shape):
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


def edit_add(objs, rng, id_counter, n_max=None):
    if n_max is None:
        n_max = CONFIG["scene"]["n_max"] if CONFIG else 10
    if len(objs) >= n_max:
        return None
    o = _new_object(objs, rng, oid=f"o{id_counter[0]}")
    if o is None:
        return None
    id_counter[0] += 1
    new = [Obj(**asdict(x)) for x in objs] + [o]
    return new, {"type": "add", "object_id": o.id, "detail": {"shape": o.shape, "color": o.color}}


def edit_remove(objs, rng, id_counter, n_min=None):
    if n_min is None:
        n_min = CONFIG["scene"]["n_min"] if CONFIG else 3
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
    sc_cfg = CONFIG["scene"]
    n_min, n_max = sc_cfg["n_min"], sc_cfg["n_max"]
    traj_min, traj_max = sc_cfg["traj_min"], sc_cfg["traj_max"]

    frames = []          # flat list of frame dicts
    pairs = []           # pair dicts
    traj_signatures = {} # traj_id -> set of scene signatures
    traj_records = []    # per-trajectory provenance (length, edit sequence, ...)
    traj_ids = []

    traj_id = 0
    pbar = _progress(range(args.n_trajectories), total=args.n_trajectories,
                     desc="sampling trajectories")
    pbar_iter = iter(pbar)
    log.info("sampling %d trajectories (objects %d-%d, traj_len %d-%d)",
             args.n_trajectories, n_min, n_max, traj_min, traj_max)
    while traj_id < args.n_trajectories:
        # advance the bar once per trajectory id consumed
        try:
            next(pbar_iter)
        except StopIteration:
            pass
        # Per-trajectory derived seed: trajectories are independent and any one
        # can be regenerated in isolation (reproducible split slices).
        rng = random.Random(args.seed + traj_id)
        id_counter = [0]
        objs = _initial_scene(rng, n_min, n_max, id_counter)
        if len(objs) < n_min:
            traj_id += 1
            continue  # placement failed badly; skip this id (keep ids stable)
        traj_len = rng.randint(traj_min, traj_max)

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
        edit_seq = []
        prev_edit_type = "init"          # init frame precedes the first edit; not null
        while f < traj_len and attempts < traj_len * 10:
            attempts += 1
            etype = rng.choices(edit_types, weights=weights, k=1)[0]
            result = EDIT_FUNCS[etype](objs, rng, id_counter)
            if result is None:
                continue
            new_objs, rec = result
            obj_dicts = [o.to_scene_object() for o in new_objs]
            sig = scene_signature(obj_dicts)
            # No consecutive nulls: a null is a probe OF a real state, so it must
            # follow a non-null. (init counts as non-null, so a leading null is OK.)
            if rec["type"] == "null" and prev_edit_type == "null":
                continue
            # No within-trajectory revisits by a non-null edit (null is exempt).
            if rec["type"] != "null" and sig in sigs:
                continue
            sigs.add(sig)
            scene_id = f"t{traj_id:06d}_f{f:03d}"
            traj_frames.append({
                "scene_id": scene_id, "traj_id": traj_id, "frame_index": f,
                "objects": obj_dicts, "signature": sig, "edit": rec,
            })
            traj_pairs.append({
                "traj_id": traj_id, "t": f - 1,
                "scene_id_a": prev_scene_id, "scene_id_b": scene_id,
                "edit": rec,
            })
            edit_seq.append(rec["type"])
            prev_edit_type = rec["type"]   # update ONLY on an accepted frame
            objs = new_objs
            prev_scene_id = scene_id
            f += 1

        frames.extend(traj_frames)
        pairs.extend(traj_pairs)
        traj_signatures[traj_id] = sigs
        traj_records.append({
            "traj_id": traj_id,
            "length": len(traj_frames),
            "n_objects_start": len(init_objs),
            "edit_sequence": edit_seq,
            "n_unique_scenes": len(sigs),
        })
        traj_ids.append(traj_id)
        traj_id += 1

    # --- trajectory-level split, dedup-safe ---
    assignment, counts = _assign_splits(
        traj_ids, traj_signatures, args.split_sizes, args.seed)
    for fr in frames:
        fr["split"] = assignment[fr["traj_id"]]
    for pr in pairs:
        pr["split"] = assignment[pr["traj_id"]]
    for rec in traj_records:
        rec["split"] = assignment[rec["traj_id"]]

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
        "trajectories": traj_records,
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
                # positions are stored rounded to 3dp, so allow a small tolerance
                # above the rounding error (~5e-4) before flagging a real overlap.
                assert d >= need - 2e-3, (
                    f"overlap in {fr['scene_id']}: objects {oi['id']},{oj['id']} "
                    f"dist={d:.4f} < required {need:.4f}")

    # 5. every object projects fully inside the camera frame (no clipped objects).
    if CAMERA is not None:
        for fr in frames:
            for o in fr["objects"]:
                assert CAMERA.object_fully_visible(
                    o["position"][0], o["position"][1], o["size"], o["shape"]), (
                    f"object {o['id']} in {fr['scene_id']} is not fully in frame")

    # 6. no within-trajectory scene revisit by a non-null edit: walking each
    #    trajectory in frame order, a non-null frame's signature must be new.
    by_traj = {}
    for fr in frames:
        by_traj.setdefault(fr["traj_id"], []).append(fr)
    for tid, frs in by_traj.items():
        frs.sort(key=lambda f: f["frame_index"])
        seen = set()
        for fr in frs:
            etype = fr["edit"]["type"]
            if etype in ("init", "null"):
                seen.add(fr["signature"])
                continue
            assert fr["signature"] not in seen, (
                f"trajectory {tid} revisits scene {fr['signature']} via "
                f"non-null edit at {fr['scene_id']}")
            seen.add(fr["signature"])

    # 7. spheres carry no rotation (visually meaningless).
    for fr in frames:
        for o in fr["objects"]:
            if o["shape"] == "sphere":
                assert all(abs(v) < 1e-9 for v in o["rotation"]), (
                    f"sphere {o['id']} in {fr['scene_id']} has nonzero rotation")

    # 8. pose edits are meaningful translations (>= pose_min_delta after clamping).
    pmin = CONFIG["scene"].get("pose_min_delta", 0.0) if CONFIG else 0.0
    for fr in frames:
        e = fr["edit"]
        if e["type"] == "pose":
            a, b = e["detail"]["from"], e["detail"]["to"]
            d = math.hypot(a[0] - b[0], a[1] - b[1])
            assert d >= pmin - 2e-3, (
                f"pose edit in {fr['scene_id']} too small: {d:.3f} < {pmin}")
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
    ap.add_argument("--config", default=None,
                    help="path to config.yaml (default: repo config.yaml or $STROP_CONFIG)")
    ap.add_argument("--out", default="plan.json")
    # Optional overrides; if omitted, values come from the config file.
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--n-trajectories", type=int, default=None)
    ap.add_argument("--edit-weights", default=None,
                    help="override config, e.g. 'null:0.15,pose:0.40,...'")
    ap.add_argument("--split-sizes", default=None,
                    help="override config, e.g. 'train:0.8,val:0.1,test:0.1'")
    ap.add_argument("--log", default=None, help="optional logfile for progress")
    args = ap.parse_args()

    setup_logging(args.log)
    cfg = sc.load_config(args.config)
    configure(cfg)

    # resolve runtime knobs: CLI > config
    args.seed = cfg["seed"] if args.seed is None else args.seed
    args.n_trajectories = (cfg["n_trajectories"] if args.n_trajectories is None
                           else args.n_trajectories)
    args.edit_weights = (dict(cfg["edit_weights"]) if args.edit_weights is None
                         else parse_weights(args.edit_weights))
    args.split_sizes = (dict(cfg["splits"]) if args.split_sizes is None
                        else parse_splits(args.split_sizes))

    plan = build_plan(args)
    # snapshot the config used into the plan for provenance
    plan["meta"]["config"] = cfg
    log.info("verifying plan (leak / overlap / visibility / no-revisit / sphere-rot)")
    verify_no_leak(plan)  # raises on any violation
    with open(args.out, "w") as fh:
        json.dump(plan, fh)
    m = plan["meta"]
    log.info("wrote %s: %d frames, %d pairs, %d trajectories",
             args.out, m["n_frames"], m["n_pairs"], m["n_trajectories"])
    log.info("split traj counts: %s", m["split_traj_counts"])
    print(f"wrote {args.out}: {m['n_frames']} frames, {m['n_pairs']} pairs, "
          f"{m['n_trajectories']} trajectories")
    print("split traj counts:", m["split_traj_counts"])
    from collections import Counter
    fsplit = Counter(fr["split"] for fr in plan["frames"])
    psplit = Counter(pr["split"] for pr in plan["pairs"])
    print("frames per split:", dict(fsplit))
    print("pairs per split:", dict(psplit))
    hist = Counter(p["edit"]["type"] for p in plan["pairs"])
    print("pair edit histogram:", dict(hist))
    print("leak + overlap + visibility checks: PASSED")


if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()