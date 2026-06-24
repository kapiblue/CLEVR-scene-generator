"""
Shared config + camera geometry for the CLEVR transition dataset.

Both dataset/sampler.py and dataset/render_dataset.py import from here so that
object sizes, separation rules, and — critically — the camera optics used for the
visibility test are identical to the optics used to render. No numpy dependency at
import time for the sampler's hot path: projection uses plain math.
"""

import math
import os
from functools import lru_cache

try:
    import yaml
except ImportError as e:  # pragma: no cover
    raise ImportError("pyyaml is required; it ships with blenderproc / `uv sync`") from e


DEFAULT_CONFIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                              "config.yaml")


def load_config(path=None):
    path = path or os.environ.get("STROP_CONFIG", DEFAULT_CONFIG)
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    # Defensive: YAML parses a bare `null` key as None. The edit type is the string
    # "null", so map any None key back. (config.yaml quotes it, but be robust.)
    ew = cfg.get("edit_weights")
    if isinstance(ew, dict) and None in ew:
        ew["null"] = ew.pop(None)
    return cfg


# ----------------------------- camera model -----------------------------
# Blender camera looks down its local -Z axis; local +X is right, +Y is up.
# World->camera: p_cam = R^T (p_world - cam_loc), with R the camera rotation matrix.

def _euler_xyz_matrix(rx, ry, rz):
    """Rotation matrix for Blender 'xyz' euler (R = Rz @ Ry @ Rx), in radians."""
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    # Rx
    Rx = [[1, 0, 0], [0, cx, -sx], [0, sx, cx]]
    Ry = [[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]
    Rz = [[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]

    def matmul(A, B):
        return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]

    return matmul(Rz, matmul(Ry, Rx))


class Camera:
    """Pinhole projection matching Blender's default sensor-fit-to-larger-axis."""

    def __init__(self, cam_cfg):
        self.loc = list(cam_cfg["location"])
        R = _euler_xyz_matrix(*cam_cfg["rotation_euler"])
        # store R^T (world->camera rotation)
        self.Rt = [[R[j][i] for j in range(3)] for i in range(3)]
        self.W, self.H = cam_cfg["resolution"]
        lens = cam_cfg["lens_mm"]
        sensor_w = cam_cfg["sensor_width_mm"]
        # landscape (W >= H): sensor fits to width -> horizontal FOV from sensor_w.
        # portrait would fit to height; handle both for safety.
        if self.W >= self.H:
            self.fov_x = 2 * math.atan((sensor_w / 2) / lens)
            self.fov_y = 2 * math.atan(math.tan(self.fov_x / 2) * (self.H / self.W))
        else:
            self.fov_y = 2 * math.atan((sensor_w / 2) / lens)
            self.fov_x = 2 * math.atan(math.tan(self.fov_y / 2) * (self.W / self.H))
        self.tan_x = math.tan(self.fov_x / 2)
        self.tan_y = math.tan(self.fov_y / 2)
        self.margin = cam_cfg.get("visibility_margin", 0.0)

    def project_ndc(self, pw):
        """World point -> (ndc_x, ndc_y) in [-1,1]^2 if in frame, or None if behind."""
        dx = pw[0] - self.loc[0]
        dy = pw[1] - self.loc[1]
        dz = pw[2] - self.loc[2]
        Rt = self.Rt
        cx = Rt[0][0] * dx + Rt[0][1] * dy + Rt[0][2] * dz
        cy = Rt[1][0] * dx + Rt[1][1] * dy + Rt[1][2] * dz
        cz = Rt[2][0] * dx + Rt[2][1] * dy + Rt[2][2] * dz
        z = -cz  # in front of camera if z > 0
        if z <= 1e-6:
            return None
        return (cx / z) / self.tan_x, (cy / z) / self.tan_y

    def _pt_in_frame(self, pw):
        ndc = self.project_ndc(pw)
        if ndc is None:
            return False
        lim = 1.0 - self.margin + 1e-4  # tiny slack for 3dp position rounding
        return abs(ndc[0]) <= lim and abs(ndc[1]) <= lim

    def object_fully_visible(self, x, y, size, shape):
        """
        Conservatively require an object's bounding extent to fall inside the frame.
        Object sits on the ground (base z=0); height ~ 2*size for spheres/cylinders/
        cubes in this asset set. We sample the base circle (radius ~ size) at its
        extreme points plus the top, which bounds the silhouette for this camera.
        """
        r = float(size)
        h = 2.0 * float(size)  # generous height bound
        # base ring extremes + center, and top center + ring (covers tall clipping)
        pts = []
        for (ox, oy) in [(0, 0), (r, 0), (-r, 0), (0, r), (0, -r),
                         (r * 0.707, r * 0.707), (-r * 0.707, r * 0.707),
                         (r * 0.707, -r * 0.707), (-r * 0.707, -r * 0.707)]:
            pts.append((x + ox, y + oy, 0.0))     # base ring
            pts.append((x + ox, y + oy, h))       # top ring
        return all(self._pt_in_frame(p) for p in pts)


@lru_cache(maxsize=4)
def _camera_cached(cfg_path):
    cfg = load_config(cfg_path)
    return Camera(cfg["camera"])


def get_camera(cfg=None, cfg_path=None):
    """Build a Camera. Pass a loaded cfg dict, or a path, or rely on default."""
    if cfg is not None:
        return Camera(cfg["camera"])
    return _camera_cached(cfg_path or os.environ.get("STROP_CONFIG", DEFAULT_CONFIG))
