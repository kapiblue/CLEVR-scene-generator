import blenderproc as bproc  # MUST be the first import (BlenderProc parses for this)

"""
Render a plan.json (from dataset/sampler.py) into an offline dataset.

MUST be run with:  blenderproc run dataset/render_dataset.py -- --plan plan.json --out data/

Why a custom driver instead of looping SceneGenerator.generate():
  RendererAdapter.__init__ calls bproc.init(), and SceneGenerator.generate()
  constructs a RendererAdapter per call. bproc.init() is intended to run ONCE
  per process; calling generate() in a loop re-inits and breaks. This driver
  initializes once, then renders every frame, cleaning up scene contents between
  frames (NOT re-initializing).

Determinism: we set the Cycles seed per-frame so identical scene contents render
identically (this is what makes "null" pairs a true noise floor). Pass
--jitter-render-noise to deliberately vary render noise across null renders if you
want to *measure* render noise.

Outputs, per frame, into --out:
  <scene_id>.png
  <scene_id>_metadata.json   (the SceneRequest, matches the original adapter)
and copies plan.json into --out as dataset_plan.json for the training/eval code.

NOTE: `import blenderproc as bproc` is deliberately the first line, ABOVE this
docstring. BlenderProc's launcher textually checks that its import is the first
import in the file and refuses to run otherwise.
"""

import argparse
import hashlib
import json
import logging
import math
import os
import shutil
import sys

import bpy
from scipy.spatial.transform import Rotation as R
from PIL import Image

log = logging.getLogger("strop.render")


def _progress(iterable, total=None, desc=""):
    try:
        from tqdm import tqdm
        return tqdm(iterable, total=total, desc=desc, unit="frame")
    except Exception:
        return iterable


def setup_logging(logfile=None, level=logging.INFO):
    handlers = [logging.StreamHandler()]
    if logfile:
        handlers.append(logging.FileHandler(logfile))
    logging.basicConfig(
        level=level, handlers=handlers,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s", force=True)

# --- argument parsing: blenderproc passes script args after a literal "--" ---
def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True,
                    help="parent output directory; a fresh timestamped run dir is "
                         "created inside it unless --run-dir is given")
    ap.add_argument("--run-dir", default=None,
                    help="explicit run directory (e.g. to resume a previous run); "
                         "overrides the auto timestamped dir under --out")
    ap.add_argument("--templates", default="templates",
                    help="path to templates/ dir (shapes, materials)")
    # camera/render settings come from the plan's embedded config; these override.
    ap.add_argument("--samples", type=int, default=None,
                    help="Cycles samples (default: from config)")
    ap.add_argument("--seed", type=int, default=None,
                    help="base Cycles seed (default: from config)")
    ap.add_argument("--jitter-render-noise", action="store_true",
                    help="vary the Cycles seed per render so null pairs differ "
                         "(use ONLY to characterize render noise)")
    ap.add_argument("--limit", type=int, default=-1,
                    help="render at most N frames (debug)")
    ap.add_argument("--start", type=int, default=0,
                    help="skip the first N frames (sharding)")
    ap.add_argument("--cpu-only", action="store_true",
                    help="force CPU rendering (disables OPTIX/CUDA; useful for diagnosing GPU issues)")
    return ap.parse_args()


def setup_engine(samples, use_cpu_only=False):
    """One-time engine/render config. These settings survive bproc.clean_up()."""
    bproc.renderer.set_max_amount_of_samples(samples)
    bproc.renderer.set_output_format("PNG")
    if use_cpu_only:
        bproc.renderer.set_render_devices(use_only_cpu=True)
        log.info("CPU-only rendering enabled (OPTIX/CUDA disabled)")
    bpy.context.scene.cycles.blur_glossy = 2.0
    bpy.context.scene.cycles.transparent_min_bounces = 8
    bpy.context.scene.cycles.transparent_max_bounces = 8
    bproc.renderer.set_light_bounces(
        diffuse_bounces=8, glossy_bounces=1, max_bounces=12, ao_bounces_render=3
    )


def load_base_materials(templates):
    """
    Load the two base materials FRESH for the current frame.

    Must be called after bproc.clean_up() each frame: clean_up frees Blender
    datablocks, so a material loaded once before the loop becomes a dangling
    StructRNA ("StructRNA of type Material has been removed") on the next frame.
    Returns (base_metal, base_rubber), either may be None if the template lacks
    the expected material name.
    """
    # Defensively purge any leftover materials with the names we're about to load,
    # so the freshly loaded ones keep their exact names (no ".001" suffixes that
    # would break bpy.data.materials.get(<name>)).
    for name in ("Material", "BMD_Rubber_0004"):
        existing = bpy.data.materials.get(name)
        if existing is not None:
            try:
                bpy.data.materials.remove(existing, do_unlink=True)
            except Exception:
                pass

    with bpy.data.libraries.load(os.path.join(templates, "materials/MyMetal.blend"),
                                 link=False) as (src, dst):
        if "Material" in src.materials:
            dst.materials = ["Material"]
    base_metal = bpy.data.materials.get("Material")

    with bpy.data.libraries.load(os.path.join(templates, "materials/Rubber.blend"),
                                 link=False) as (src, dst):
        if "BMD_Rubber_0004" in src.materials:
            dst.materials = ["BMD_Rubber_0004"]
    base_rubber = bpy.data.materials.get("BMD_Rubber_0004")
    return base_metal, base_rubber


def build_scene(objects, templates, base_metal, base_rubber, cam_cfg, color_map,
                rotation_unit="degrees"):
    """Populate the (already-cleaned) scene with ground, lights, camera, objects.
    Camera resolution/extrinsics/intrinsics come from cam_cfg (the config) so the
    rendered optics match the sampler's visibility test exactly. color_map is the
    name->RGBA dict from config."""
    # world background
    for world in bpy.data.worlds:
        world.use_nodes = True
        nodes = world.node_tree.nodes
        nodes.clear()
        bg = nodes.new(type="ShaderNodeBackground")
        bg.inputs[0].default_value = (0.1, 0.1, 0.1, 1.0)
        bg.inputs[1].default_value = 0.6
        out = nodes.new(type="ShaderNodeOutputWorld")
        world.node_tree.links.new(bg.outputs[0], out.inputs[0])

    ground = bproc.object.create_primitive("PLANE")
    ground.set_scale([500.0, 500.0, 1.0])
    ground.set_location([0.0, 0.0, 0.0])
    gmat = bproc.material.create("ground_material")
    gmat.set_principled_shader_value("Base Color", [0.6, 0.6, 0.6, 1.0])
    gmat.set_principled_shader_value("Metallic", 0.0)
    gmat.set_principled_shader_value("Roughness", 1.0)
    ground.replace_materials(gmat)

    W, H = cam_cfg["resolution"]
    bproc.camera.set_resolution(W, H)
    # set lens/sensor explicitly so optics are not Blender defaults-by-accident and
    # always match the sampler's Camera model.
    cam_data = bpy.context.scene.camera.data if bpy.context.scene.camera else None
    if cam_data is None:
        # camera object is created by add_camera_pose below; set after.
        pass
    rot = R.from_euler("xyz", cam_cfg["rotation_euler"]).as_matrix()
    cam_pose = bproc.math.build_transformation_mat(list(cam_cfg["location"]), rot)
    bproc.camera.add_camera_pose(cam_pose)
    # now the scene camera exists; set intrinsics
    cam_data = bpy.context.scene.camera.data
    cam_data.lens = cam_cfg["lens_mm"]
    cam_data.sensor_width = cam_cfg["sensor_width_mm"]

    mult = 3.0
    for loc, energy, color, scale in [
        ([6.4467, -2.9052, 4.2584], 78.54 * mult, [1.0, 0.932, 0.817], [0.5, 0.5, 0.5]),
        ([-4.6711, -4.0136, 3.0112], 23.56 * mult, [0.762, 0.818, 1.0], [0.5, 0.5, 0.5]),
        ([-1.1685, 2.6460, 5.8157], 39.27 * mult, [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]),
    ]:
        L = bproc.types.Light()
        L.set_type("AREA")
        L.set_location(loc)
        L.set_energy(energy)
        L.set_color(color)
        L.set_scale(scale)
        L.blender_obj.data.shape = "DISK"

    to_radians = rotation_unit.lower() != "radians"
    shape_file = {
        "cube": "shapes/SmoothCube_v2.blend",
        "sphere": "shapes/Sphere.blend",
        "cylinder": "shapes/SmoothCylinder.blend",
    }
    for obj in objects:
        shp = obj["shape"].lower()
        if shp not in shape_file:
            continue
        scale = obj["size"]
        if shp == "cube":
            scale = obj["size"] / math.sqrt(2)
        loaded = bproc.loader.load_blend(os.path.join(templates, shape_file[shp]))
        b = loaded[0]
        b.set_scale([scale, scale, scale])
        pos = obj["position"]
        b.move_origin_to_bottom_mean_point()
        b.set_location([pos[0] if len(pos) > 0 else 0.0,
                        pos[1] if len(pos) > 1 else 0.0,
                        pos[2] if len(pos) > 2 else 0.0])
        if obj.get("rotation") and len(obj["rotation"]) == 3:
            r = [float(v) for v in obj["rotation"]]
            if to_radians:
                r = [math.radians(v) for v in r]
            b.set_rotation_euler(r)

        rgba = color_map.get(obj["color"].lower(), [1, 1, 1, 1])
        new_mat = None
        if "metal" in obj["material"].lower() and base_metal:
            new_mat = base_metal.copy()
            new_mat.name = f"Metal_{obj['id']}"
            new_mat.node_tree.nodes["Group"].inputs["Color"].default_value = rgba
        elif base_rubber:
            new_mat = base_rubber.copy()
            new_mat.name = f"Rubber_{obj['id']}"
            new_mat.node_tree.nodes["Rubber"].inputs["Color"].default_value = rgba
        if new_mat:
            b.blender_obj.data.materials.clear()
            b.blender_obj.data.materials.append(new_mat)


def main():
    args = get_args()
    with open(args.plan) as fh:
        plan = json.load(fh)

    cfg = plan.get("meta", {}).get("config", {})
    cam_cfg = cfg.get("camera")
    if cam_cfg is None:
        raise RuntimeError(
            "plan has no embedded camera config (regenerate the plan with the "
            "config-driven sampler). The renderer needs the same camera the "
            "sampler validated visibility against.")
    rotation_unit = cfg.get("rotation_unit", plan.get("meta", {}).get("rotation_unit", "degrees"))
    render_cfg = cfg.get("render", {})
    samples = args.samples if args.samples is not None else render_cfg.get("samples", 512)
    base_seed = args.seed if args.seed is not None else render_cfg.get("seed", 12345)
    jitter = args.jitter_render_noise or render_cfg.get("jitter_render_noise", False)

    # color name -> RGBA, read from the embedded config (no hardcoded map).
    color_map = {k.lower(): v for k, v in cfg["attributes"]["colors"].items()}
    # fail loudly if any color used in the plan lacks an RGB entry (would otherwise
    # silently render white).
    used_colors = {o["color"].lower() for fr in plan["frames"] for o in fr["objects"]}
    missing = used_colors - set(color_map)
    if missing:
        raise RuntimeError(f"plan uses colors with no RGB in config: {sorted(missing)}")

    # --- per-run output directory ---
    if args.run_dir:
        run_dir = args.run_dir          # explicit (e.g. resuming)
    else:
        import datetime
        stamp = datetime.datetime.now().strftime("run_%Y%m%d_%H%M%S")
        run_dir = os.path.join(args.out, stamp)
    os.makedirs(run_dir, exist_ok=True)
    # split subdirs: frames are written under run_dir/<split>/ so the dataset is
    # partitioned on disk into train/ val/ test/.
    for sp in ("train", "val", "test"):
        os.makedirs(os.path.join(run_dir, sp), exist_ok=True)

    # global logging to a file inside the run dir (durable progress for long runs)
    setup_logging(os.path.join(run_dir, "render.log"))
    log.info("render run dir: %s", run_dir)
    log.info("samples=%d base_seed=%d jitter=%s start=%d limit=%d",
             samples, base_seed, jitter, args.start, args.limit)

    # provenance: snapshot the plan + config + the exact render settings used
    with open(os.path.join(run_dir, "dataset_plan.json"), "w") as fh:
        json.dump(plan, fh)
    with open(os.path.join(run_dir, "render_manifest.json"), "w") as fh:
        json.dump({
            "plan_path": os.path.abspath(args.plan),
            "samples": samples, "base_seed": base_seed,
            "jitter_render_noise": jitter, "start": args.start, "limit": args.limit,
            "camera": cam_cfg, "rotation_unit": rotation_unit,
        }, fh, indent=2)

    bproc.init()                                   # <-- exactly once
    setup_engine(samples, use_cpu_only=args.cpu_only)  # engine config survives clean_up

    frames = plan["frames"]

    # For null pairs: frame B is identical to frame A, so we can copy A's PNG
    # instead of re-rendering. Build a lookup: scene_id_b -> scene_id_a for all
    # null-edit pairs. The source frame must be rendered first; because the sampler
    # never emits consecutive nulls and always precedes a null with its non-null
    # parent, plan["frames"] is already in the right order for this to work.
    null_source: dict = {}
    for pr in plan.get("pairs", []):
        if pr["edit"]["type"] == "null":
            null_source[pr["scene_id_b"]] = pr["scene_id_a"]

    # determine the slice this process will render (for the progress bar total)
    end = len(frames) if args.limit < 0 else min(len(frames), args.start + args.limit)
    slice_total = max(0, end - args.start)
    rendered = skipped = symlinked = 0
    bar = _progress(range(slice_total), total=slice_total, desc="rendering")
    bar_iter = iter(bar)
    for i, frame in enumerate(frames):
        if i < args.start:
            continue
        if args.limit >= 0 and rendered >= args.limit:
            break
        try:
            next(bar_iter)
        except StopIteration:
            pass
        scene_id = frame["scene_id"]
        split = frame.get("split", "train")
        sp_dir = os.path.join(run_dir, split)
        img_path = os.path.join(sp_dir, f"{scene_id}.png")
        meta_path = os.path.join(sp_dir, f"{scene_id}_metadata.json")
        if os.path.exists(img_path) and os.path.exists(meta_path):
            skipped += 1
            continue

        # Null pairs: copy source PNG instead of re-rendering (the scene is
        # bit-for-bit identical; re-rendering wastes GPU time and risks subtle
        # non-determinism from Blender internal state between calls).
        scene_request = {
            "scene_id": scene_id,
            "object_rotation_unit": rotation_unit,
            "objects": frame["objects"],
            "traj_id": frame["traj_id"],
            "frame_index": frame["frame_index"],
            "split": frame.get("split"),
            "edit": frame["edit"],
        }
        if scene_id in null_source:
            src_id = null_source[scene_id]
            src_img = os.path.join(sp_dir, f"{src_id}.png")
            if os.path.exists(src_img):
                shutil.copy2(src_img, img_path)
                with open(meta_path, "w") as fh:
                    json.dump(scene_request, fh, indent=2)
                symlinked += 1
                if symlinked % 50 == 0:
                    log.info("copied %d null pairs (skipped %d) last=%s",
                             symlinked, skipped, scene_id)
                continue
            # source not yet rendered (shouldn't happen given plan ordering, but
            # fall through to render normally rather than silently drop the frame)
            log.warning("null source %s not found for %s; rendering instead",
                        src_id, scene_id)

        bproc.clean_up(clean_up_camera=True)       # wipe scene contents, keep process

        # Materials must be (re)loaded AFTER clean_up each frame: clean_up frees
        # datablocks, so materials loaded once before the loop become dangling
        # StructRNA references. Fresh load -> always-live datablocks.
        base_metal, base_rubber = load_base_materials(args.templates)

        # Seed Cycles on traj_id (not object content) so every frame in the same
        # trajectory uses the same RNG sequence. Cycles seeds each pixel as
        # hash(global_seed, x, y, sample); with the same global seed, pixels whose
        # geometry is unchanged between A and B get bit-identical samples and
        # therefore bit-identical output. Only the edited object's pixels differ.
        # (Previously seeding on the object-content hash meant every non-null pair
        # had a different seed per frame, flooding the background with noise.)
        if jitter:
            seed = (base_seed + i) & 0x7FFFFFFF
        else:
            traj_hash = int(hashlib.sha1(str(frame["traj_id"]).encode()).hexdigest()[:8], 16)
            seed = (base_seed + traj_hash) & 0x7FFFFFFF
        try:
            bpy.context.scene.cycles.seed = seed
        except Exception:
            pass

        build_scene(frame["objects"], args.templates, base_metal, base_rubber,
                    cam_cfg, color_map, rotation_unit)
        try:
            data = bproc.renderer.render()
        except Exception:
            log.exception("render FAILED for frame %s (i=%d) — see traceback above; "
                          "re-run with --cpu-only to test without OPTIX", scene_id, i)
            raise

        with open(meta_path, "w") as fh:
            json.dump(scene_request, fh, indent=2)

        if data and "colors" in data and len(data["colors"]) > 0:
            Image.fromarray(data["colors"][0]).save(img_path)
        else:
            log.warning("render returned no color data for frame %s (data keys: %s)",
                        scene_id, list(data.keys()) if data else "empty")
        rendered += 1
        if rendered % 50 == 0:
            log.info("rendered %d (skipped %d, copied %d null) last=%s",
                     rendered, skipped, symlinked, scene_id)

    log.info("DONE run_dir=%s rendered=%d skipped=%d null_copied=%d total_frames=%d",
             run_dir, rendered, skipped, symlinked, len(frames))
    print(f"DONE: run_dir={run_dir} rendered={rendered} skipped={skipped} "
          f"null_copied={symlinked} total_frames={len(frames)}")


if __name__ == "__main__":
    main()