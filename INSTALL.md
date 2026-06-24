# Environment setup (uv)

This project uses [uv](https://docs.astral.sh/uv/) instead of Docker.

## The one thing to understand first

BlenderProc does **not** run inside this venv's Python. It downloads and manages
its own **Blender 4.2.1** (whose bundled Python is 3.11) and runs your render
script inside *that* interpreter via `blenderproc run`. The `blenderproc` pip
package is only a thin launcher.

Consequences:
- `uv` installs the **launcher** (`blenderproc`) plus the few host-side imports
  (`scipy`, `pillow`, `numpy`). It does *not* — and cannot — install the actual
  rendering dependencies into a venv BlenderProc will use.
- The heavy render deps (numpy, matplotlib, h5py, …) are installed by BlenderProc
  **into Blender's own Python** automatically on the first `blenderproc run`.
- The pure-Python **sampler** runs directly under the venv (`uv run python …`);
  only the **renderer** goes through `blenderproc run`.

(If you later want a single-Python setup with no separate Blender, the path is to
port the renderer from BlenderProc to the official `bpy` module — see the note at
the bottom. That's a fork-cleanup task, not needed to generate data.)

## Install

```bash
# 1. install uv (if you don't have it)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. create the venv and install the launcher + host deps (reads pyproject.toml)
uv sync

# 3. force BlenderProc to download Blender 4.2.1 once (~a few hundred MB).
#    This also triggers BlenderProc to install its in-Blender deps.
uv run blenderproc quickstart
```

`uv sync` writes a `uv.lock` you should commit, pinning the launcher and host deps
exactly. Blender itself is fetched out-of-band by BlenderProc and lives in its own
cache (default `~/blender/`), not in the venv — so the lock doesn't pin Blender;
the BlenderProc version does (2.8.0 → Blender 4.2.1).

### Optional: Stage 0 / eval extras

The render pipeline needs nothing beyond the above. For the Stage 0 noise analysis
and downstream probes (which load DINOv3 via torch):

```bash
uv sync --group analysis
```

## Run

```bash
./run.sh plan 2000                 # host-side, fast -> output/plan.json
./run.sh render                    # slow -> output/data/
./run.sh null                      # Stage 0 render-noise floor -> output/data_null/

# parallel rendering across 4 processes:
for s in 0 1 2 3; do ./run.sh render-shard $s 4 & done; wait
```

Everything is relative to the repo root; `run.sh` `cd`s there so the `templates/`
paths resolve. Outputs land in `./output/`.

## Why these versions

- **blenderproc==2.8.0** — current release; pins Blender 4.2.1 / Python 3.11. The
  launcher has no `python_requires`, but we cap the venv at `<3.13` to stay aligned
  with Blender's 3.11 interpreter and avoid scipy/pillow ABI surprises across the
  boundary.
- **scipy / pillow / numpy** — imported by the driver and the original
  `renderer_adapter`. Pinned to recent, mutually compatible majors.

## Troubleshooting

- **`import bpy` fails under `uv run python`** — expected. `bpy` only exists inside
  `blenderproc run`. The sampler doesn't import it; the driver is only ever invoked
  via `blenderproc run` (which `run.sh` does for you).
- **First render is slow / downloads a lot** — that's the one-time Blender fetch and
  in-Blender pip install. Subsequent runs are fast.
- **Headless server, no display** — fine; BlenderProc renders headless via Cycles.
  Ensure the OS libs Blender needs are present (on bare Linux:
  `libgl1 libxrender1 libxxf86vm1 libxfixes3 libxi6 libxkbcommon0 libsm6 libxext6
  libglib2.0-0`).

## Future: single-Python via `bpy` (fork cleanup)

The generator only uses BlenderProc for init, primitive/light/camera creation, and
render. Porting `renderer_adapter.py` to the official `bpy` module
(`pip install bpy`, a normal wheel uv installs directly) would collapse this into
one Python with no separate Blender and no `blenderproc run` indirection — and would
make the one-`bpy.init()` constraint disappear. Note `bpy` pins one Python version
per release (current `bpy` 5.x → Python 3.13; 4.5.x LTS → 3.11), so the venv's
Python would pin to match. File as a fork issue; not required to generate data.
