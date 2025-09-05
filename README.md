# Python Ceiling-Cam Ray Tracing Demo

[Deutsch / German README](README_DE.md)

A compact real‑time(ish) CPU ray tracing playground in pure Python (numpy + pygame) featuring a static ceiling camera and a bouncing emissive fireball you can shoot with a mouse click.

## Features
- Static overhead (ceiling) camera looking into a boxed room
- Analytic sphere + room plane intersections (no external geometry files)
- Click to launch a glowing fireball (radial emissive gradient + point light)
- Physically inspired bounce count (3 bounces then extinguish)
- Simple lighting: ambient + directional “sun” + dynamic point light
- Dynamic internal resolution scaling (performance vs quality on the fly)
- One‑key full 1280×720 snapshot (saved as `frame.png`)
- Pure NumPy vectorized path (optional Numba hook placeholder)

## Start
```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install numpy pygame numba  # numba optional
python main.py
```

If Numba is installed the code is structured so you can easily drop in `@njit` variants (currently the vectorized numpy path is fast enough; a JIT version can be added later).

## How It Works (Short)
1. Build a grid of primary rays for the current internal resolution.
2. Rotate them once by the fixed ceiling camera orientation (cached until scale changes).
3. Intersect spheres (loop in Python over a small list; per‑ray math is NumPy‑vectorized).
4. Intersect the 6 planes of the enclosing room.
5. Shade with ambient + directional + optional point light from the active fireball.
6. Add emissive gradient for the fireball surface itself (white hot center → orange → deep red edge).
7. Upscale result to the window size if internal scaling < 1.

## Fireball Mechanics
- Spawn direction: computed from click position converted to a camera ray.
- Velocity: constant magnitude; elastic reflection when touching room bounds.
- Termination: after 3 bounces it fades (flag = inactive, light removed).
- Flicker: slight random brightness modulation each frame while active.

## Performance Tips
- Start at the default internal scale (0.5). Raise it gradually (Up Arrow) to approach full 1.0 resolution.
- Lower scale (Down Arrow) if FPS dips—resolution scales roughly with pixel count.
- Numba acceleration could fuse sphere + plane tests into a single `@njit` kernel if needed.

## Adding More Objects
Just append more `Sphere` instances to the `spheres` list in `main()`. Avoid extremely large lists unless you also introduce a spatial acceleration structure (BVH / uniform grid) or a JIT kernel.