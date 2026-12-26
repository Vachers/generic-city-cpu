# Generic Procedural City Renderer (2026)

A from-scratch, fully procedural city scene rendered entirely on the CPU by code: no 3D assets,
no downloaded textures, no video models.  It is built as a general-purpose renderer and later can
be re-themed (e.g. **Bursa 1900**: Ottoman streets, Ulu Cami-style domes, Uludağ backdrop).

![towers across the river at night](docs/stills/S04_0.0.jpg)

![boulevard at night](docs/preview.gif)

[Watch the boulevard clip (docs/S03.mp4)](docs/S03.mp4)

| | |
| --- | --- |
| ![dusk skyline](docs/stills/S01_0.0.jpg) | ![river at violet dusk](docs/stills/S02_0.0.jpg) |
| ![boulevard at night](docs/stills/S03_0.0.jpg) | ![towers across the river](docs/stills/S04_0.0.jpg) |
| ![boulevard in the rain](docs/stills/S05_0.0.jpg) | ![moon over the river](docs/stills/S06_0.0.jpg) |
| ![morning](docs/stills/S07_0.0.jpg) | |

## How it works

- `city/city.py` builds the city from SDF primitives: towers, old houses, mosques, lamps, cars,
  trees, bridges, boats and a river.  Everything is procedural with a fixed seed.
- `city/bvh.py` turns the shape list into a flat-array bounding volume hierarchy.
- `city/raycast.py` does exact ray intersections for boxes, cylinders, cones, spheres and
  ellipsoids (accelerated by the BVH).
- `city/render.py` is a numba path tracer: direct sun, sky ambient, next-event estimation for
  hundreds of street lanterns, patterned lit windows, wet-ground and water reflections, fog.
- `city/sky.py` defines sky moods; `city/post.py` adds bloom, ACES tonemapping, vignette, grain,
  and optional rain streaks.
- `render_film.py` renders stills, short films and encodes mp4.

## Requirements

Python 3.12, Linux x86_64, ~6 CPU cores.  Install with:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Render

```bash
# all stills (480x270 @ 4 spp; 1-3 s per still after the first compile)
.venv/bin/python render_film.py --stills --size 480 270 --spp 4

# a single still at t=0 of a shot, higher quality
.venv/bin/python render_film.py --still S01:0 --size 960 540 --spp 16

# a film clip for one shot (e.g. 6 s at 12 fps, 640x360 @ 6 spp)
.venv/bin/python render_film.py --film S03 --size 640 360 --spp 6 --fps 12
.venv/bin/python render_film.py --encode
```

The first run compiles numba kernels (~30-90 s once per source revision; kernels are cached in
`cache/numba_*`).  Later runs reuse the cache.

## Outputs

- `docs/stills/S01_0.0.jpg` ... `S07_0.0.jpg` — 960x540, 16 spp hero stills (one per shot).
- `docs/S03.mp4` — 5 s clip of the boulevard at night (640x360, 12 fps, 60 frames) and
  `docs/preview.gif` as a quick in-page preview.
- A fresh render writes to `out/` (ignored by git).

## Shots

`S01` skyline at dusk, `S02` river at violet dusk, `S03` boulevard at night,
`S04` towers across the river, `S05` boulevard in the rain, `S06` moon over the river,
`S07` morning over the city.

## Extending

- New material: add a row in `city/materials.py` and use its id in `city/city.py`.
- New shape type: add a kind in `city/geom.py` + `city/bvh.py` and a ray/normal routine in
  `city/raycast.py`.
- New theme (Bursa 1900): change palettes in `city/materials.py`, swap skyline pieces for domes
  and minarets in `city/city.py`, and pick different sky moods.

## Notes

- Pure Python + numba + numpy + pillow + scipy + imageio-ffmpeg; no GPU required.
- Deterministic: the same seed always renders the same frame.
- The renderer is intentionally simple (analytic rays, single bounce of sampled lights) so it is
  fast enough on a CPU and easy to extend.
