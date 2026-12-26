#!/usr/bin/env python3
"""Render Bursa 1900 / generic-city stills and film frames from nothing but code.

  python render_film.py --stills                       all shots -> out/stills/*.jpg
  python render_film.py --still S01:1.5                one shot at 1.5 s -> out/stills/S01_1.5.jpg
  python render_film.py --still S03 --size 1280 720 --spp 24
  python render_film.py --film S03 --fps 12 --size 640 360 --spp 6   -> out/film/S03/####.png
  python render_film.py --encode                       frames -> out/film/*.mp4
"""

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.environ.setdefault("NUMBA_NUM_THREADS", str(os.cpu_count() or 4))

def _cache_dir():
    """Keep numba's compiled kernels per source revision, so edits to materials/sky never hit stale code."""
    import glob, hashlib
    h = hashlib.md5()
    # only the modules whose constants get frozen into compiled code (palette + renderer)
    for name in ("render.py", "raycast.py", "materials.py"):
        with open(os.path.join(ROOT, "city", name), "rb") as fh:
            h.update(fh.read())
    return os.path.join(ROOT, "cache", "numba_" + h.hexdigest()[:12])

os.environ.setdefault("NUMBA_CACHE_DIR", _cache_dir())

import numpy as np


def build_scene(seed=7):
    from city import bvh, city
    t = time.time()
    scene = city.build(seed=seed)
    B = bvh.build(scene["shapes"])
    scene["bvh"] = B
    return scene


def render(still_spec, size, spp, seed=7, scene=None, out_path=None, quiet=False):
    from city import film, render as R, sky, post
    from PIL import Image

    if scene is None:
        scene = build_scene(seed)
    if ":" in still_spec:
        name, us = still_spec.split(":");
        u = float(us)
    else:
        name, u = still_spec, 0.0
    shot = film.SHOTS[name]
    W, H = size
    cam = film.make_cam(shot, u, W / H)
    env, win = film.render_params(shot)
    sky_arr = sky.mood(shot["mood"])
    B = scene["bvh"]
    out = np.zeros((H, W, 3), np.float32)
    t = time.time()
    R.render(W, H, spp, cam, B["node_box"], B["node_idx"], B["kinds"], B["mats"], B["params"], 0.0,
             sky_arr, float(shot["sun"]), scene["lights"], scene["light_cum"], scene["light_tot"],
             win, env, out)
    dt = time.time() - t
    p = shot["post"]
    img = post.finish(out, seed=int(u * 1000) + hash(name) % 1000, exposure=p["exposure"],
                      gain=p["gain"], saturation=p["saturation"], contrast=p["contrast"],
                      bloom_k=p["bloom_k"], rain=float(shot["env"][1]))
    if out_path is None:
        out_path = os.path.join(ROOT, "out", "stills", "%s_%.1f.jpg" % (name, u))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    Image.fromarray(img).save(out_path, quality=92)
    if not quiet:
        lum = img.astype(np.float64).mean() / 255.0
        print("%s @ %.1fs  %dx%d  %d spp  %.1fs  mean=%.3f  -> %s" % (name, u, W, H, spp, dt, lum, out_path), flush=True)
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stills", action="store_true")
    ap.add_argument("--still", action="append", default=[])
    ap.add_argument("--shots", nargs="+", default=[])
    ap.add_argument("--film", default=None)
    ap.add_argument("--encode", action="store_true")
    ap.add_argument("--size", nargs=2, type=int, default=[960, 540])
    ap.add_argument("--spp", type=int, default=8)
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    from city import film
    if a.stills:
        scene = build_scene(a.seed)
        names = a.shots or film.ORDER
        for n in names:
            render("%s:0.0" % n, a.size, a.spp, a.seed, scene)
        return
    if a.still:
        scene = build_scene(a.seed)
        for s in a.still:
            render(s, a.size, a.spp, a.seed, scene)
        return
    if a.film:
        from PIL import Image
        scene = build_scene(a.seed)
        shot = film.SHOTS[a.film]
        nfr = int(round((a.seconds or shot["dur"]) * a.fps))
        d = os.path.join(ROOT, "out", "film", a.film)
        os.makedirs(d, exist_ok=True)
        for i in range(nfr):
            u = i / a.fps
            p = os.path.join(d, "%04d.png" % i)
            if os.path.exists(p):
                continue
            render("%s:%.3f" % (a.film, u), a.size, a.spp, a.seed, scene, out_path=p)
        return
    if a.encode:
        import subprocess, imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        base = os.path.join(ROOT, "out", "film")
        for n in sorted(os.listdir(base)):
            d = os.path.join(base, n)
            if not os.path.isdir(d) or not os.listdir(d):
                continue
            mp4 = os.path.join(base, n + ".mp4")
            subprocess.run([ff, "-y", "-framerate", str(a.fps), "-i", os.path.join(d, "%04d.png"),
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", mp4], check=True)
            print("encoded", mp4)
        return
    ap.print_help()


if __name__ == "__main__":
    main()
