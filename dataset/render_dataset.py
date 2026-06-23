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
import math
import os
import sys

import bpy
from scipy.spatial.transform import Rotation as R
from PIL import Image

# --- argument parsing: blenderproc passes script args after a literal "--" ---
def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--templates", default="templates",
                    help="path to templates/ dir (shapes, materials)")
    ap.add_argument("--samples", type=int, default=512,
                    help="Cycles samples; lower = faster + noisier")
    ap.add_argument("--seed", type=int, default=12345,
                    help="base Cycles seed; identical scenes -> identical render")
    ap.add_argument("--jitter-render-noise", action="store_true",
                    help="vary the Cycles seed per render so null pairs differ "
                         "(use ONLY to characterize render noise)")
    ap.add_argument("--limit", type=int, default=-1,
                    help="render at most N frames (debug)")
    ap.add_argument("--start", type=int, default=0,
                    help="skip the first N frames (sharding)")
    return ap.parse_args()


COLOR_MAP = {
    "gray": [0.345, 0.345, 0.345, 1.0], "red": [0.682, 0.118, 0.118, 1.0],
    "blue": [0.169, 0.224, 0.643, 1.0], "green": [0.129, 0.443, 0.231, 1.0],
    "brown": [0.345, 0.227, 0.133, 1.0], "purple": [0.322, 0.180, 0.435, 1.0],
    "cyan": [0.169, 0.541, 0.659, 1.0], "yellow": [0.686, 0.655, 0.141, 1.0],
}


def setup_engine(samples):
    """One-time engine/render config. These settings survive bproc.clean_up()."""
    bproc.renderer.set_max_amount_of_samples(samples)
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


def build_scene(objects, templates, base_metal, base_rubber, rotation_unit="degrees"):
    """Populate the (already-cleaned) scene with ground, lights, camera, objects."""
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

    bproc.camera.set_resolution(320, 240)
    rot = R.from_euler("xyz", [1.10932, 0.01082, 0.81493]).as_matrix()
    cam_pose = bproc.math.build_transformation_mat([7.48113, -6.50764, 5.34367], rot)
    bproc.camera.add_camera_pose(cam_pose)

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

        rgba = COLOR_MAP.get(obj["color"].lower(), [1, 1, 1, 1])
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
    os.makedirs(args.out, exist_ok=True)
    with open(args.plan) as fh:
        plan = json.load(fh)
    # copy plan alongside the data so downstream code finds it
    with open(os.path.join(args.out, "dataset_plan.json"), "w") as fh:
        json.dump(plan, fh)

    rotation_unit = plan.get("meta", {}).get("rotation_unit", "degrees")

    bproc.init()                                   # <-- exactly once
    setup_engine(args.samples)                     # engine config survives clean_up

    frames = plan["frames"]
    rendered = skipped = 0
    for i, frame in enumerate(frames):
        if i < args.start:
            continue
        if args.limit >= 0 and rendered >= args.limit:
            break
        scene_id = frame["scene_id"]
        img_path = os.path.join(args.out, f"{scene_id}.png")
        meta_path = os.path.join(args.out, f"{scene_id}_metadata.json")
        if os.path.exists(img_path) and os.path.exists(meta_path):
            skipped += 1
            continue

        bproc.clean_up(clean_up_camera=True)       # wipe scene contents, keep process

        # Materials must be (re)loaded AFTER clean_up each frame: clean_up frees
        # datablocks, so materials loaded once before the loop become dangling
        # StructRNA references. Fresh load -> always-live datablocks.
        base_metal, base_rubber = load_base_materials(args.templates)

        # deterministic per-frame seed: identical objects -> identical render,
        # unless we explicitly want to measure render noise. Uses hashlib (NOT
        # the salted built-in hash()) so identical content yields the same seed
        # across runs and machines.
        if args.jitter_render_noise:
            seed = (args.seed + i) & 0x7FFFFFFF
        else:
            blob = json.dumps(frame["objects"], sort_keys=True).encode()
            content_hash = int(hashlib.sha1(blob).hexdigest()[:8], 16)
            seed = (args.seed + content_hash) & 0x7FFFFFFF
        try:
            bpy.context.scene.cycles.seed = seed
        except Exception:
            pass

        build_scene(frame["objects"], args.templates, base_metal, base_rubber, rotation_unit)
        data = bproc.renderer.render()

        # write metadata in the SceneRequest shape the original adapter used
        scene_request = {
            "scene_id": scene_id,
            "object_rotation_unit": rotation_unit,
            "objects": frame["objects"],
            # extra fields (ignored by renderer, used by training/eval):
            "traj_id": frame["traj_id"],
            "frame_index": frame["frame_index"],
            "edit": frame["edit"],
        }
        with open(meta_path, "w") as fh:
            json.dump(scene_request, fh, indent=2)

        if data and "colors" in data and len(data["colors"]) > 0:
            Image.fromarray(data["colors"][0]).save(img_path)
        rendered += 1
        if rendered % 50 == 0:
            print(f"[{rendered}] rendered {scene_id} (skipped {skipped})", flush=True)

    print(f"DONE: rendered {rendered}, skipped {skipped}, total frames {len(frames)}")


if __name__ == "__main__":
    main()