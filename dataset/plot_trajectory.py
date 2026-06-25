"""
Plot one trajectory: its frames left-to-right with arrows labeling each edit.

Usage:
  python dataset/plot_trajectory.py --run output/data/run_<ts> --traj 0
  python dataset/plot_trajectory.py --run output/data/run_<ts> --traj 5 --out traj5.png

Reads <run>/dataset_plan.json for the frame/edit structure and loads images from
<run>/<split>/<scene_id>.png. Works with the split-partitioned layout.
"""
import argparse
import json
import os

import matplotlib.pyplot as plt
import matplotlib.image as mpimg


def edit_label(edit):
    """Human-readable description of what changed, from the edit record."""
    t = edit.get("type", "?")
    oid = edit.get("object_id")
    d = edit.get("detail", {}) or {}
    if t == "init":
        return "init"
    if t == "null":
        return "null\n(identical)"
    if t == "add":
        extra = f"\n{d.get('color','')} {d.get('shape','')}".rstrip()
        return f"add {oid}{extra}"
    if t == "remove":
        return f"remove {oid}"
    if t == "pose":
        a, b = d.get("from"), d.get("to")
        if a and b:
            dx, dy = b[0] - a[0], b[1] - a[1]
            return f"move {oid}\n(\u0394x={dx:+.2f}, \u0394y={dy:+.2f})"
        return f"move {oid}"
    if t == "attribute":
        return f"{oid}: {d.get('attr','?')}\n{d.get('from')}\u2192{d.get('to')}"
    return t


def find_image(run_dir, scene_id, split):
    # primary location: <run>/<split>/<scene_id>.png
    cand = os.path.join(run_dir, split or "", f"{scene_id}.png")
    if os.path.exists(cand):
        return cand
    # fallback: search the split subdirs (in case split label is missing)
    for sp in ("train", "val", "test", ""):
        c = os.path.join(run_dir, sp, f"{scene_id}.png")
        if os.path.exists(c):
            return c
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="render run dir (with dataset_plan.json)")
    ap.add_argument("--traj", type=int, required=True, help="traj_id to plot")
    ap.add_argument("--out", default=None, help="output image (default: show)")
    args = ap.parse_args()

    plan = json.load(open(os.path.join(args.run, "dataset_plan.json")))
    frames = [f for f in plan["frames"] if f["traj_id"] == args.traj]
    if not frames:
        raise SystemExit(f"no frames for traj_id={args.traj}")
    frames.sort(key=lambda f: f["frame_index"])

    n = len(frames)
    # layout: image columns separated by narrow arrow columns
    fig, axes = plt.subplots(1, 2 * n - 1, figsize=(3.0 * n, 3.4),
                             gridspec_kw={"width_ratios": [6, 2] * (n - 1) + [6]})
    if 2 * n - 1 == 1:
        axes = [axes]

    missing = []
    for k, fr in enumerate(frames):
        ax = axes[2 * k]
        img_path = find_image(args.run, fr["scene_id"], fr.get("split"))
        if img_path:
            ax.imshow(mpimg.imread(img_path))
        else:
            missing.append(fr["scene_id"])
            ax.text(0.5, 0.5, "image\nnot found", ha="center", va="center")
        ax.set_title(f"f{fr['frame_index']}  ({len(fr['objects'])} obj)", fontsize=9)
        ax.axis("off")

        # arrow + label to the next frame
        if k < n - 1:
            aax = axes[2 * k + 1]
            aax.axis("off")
            aax.annotate("", xy=(0.95, 0.5), xytext=(0.05, 0.5),
                         xycoords="axes fraction",
                         arrowprops=dict(arrowstyle="-|>", lw=2, color="#333"))
            nxt = frames[k + 1]["edit"]
            aax.text(0.5, 0.72, edit_label(nxt), ha="center", va="bottom",
                     fontsize=8, color="#b00", transform=aax.transAxes)

    tr = next((t for t in plan.get("trajectories", []) if t["traj_id"] == args.traj), None)
    split = frames[0].get("split", "?")
    suptitle = f"trajectory {args.traj}  (split={split}, {n} frames)"
    if tr:
        suptitle += f"  start_objs={tr['n_objects_start']}"
    fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    if missing:
        print(f"warning: {len(missing)} images not found (not rendered yet?): "
              f"{missing[:5]}{'...' if len(missing) > 5 else ''}")
    if args.out:
        fig.savefig(args.out, dpi=200, bbox_inches="tight")
        print(f"wrote {args.out}")
    else:
        plt.show()


if __name__ == "__main__":
    main()