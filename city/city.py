"""Procedural city generator: blocks, towers, old-town houses, a mosque, trees, lanterns, cars,
a river, bridges and the mountain backdrop.  Produces SDF shapes + point lights for the renderer.

The layout is deliberately theme-driven so a later Bursa 1900 variant can swap palettes and
densities in city/themes.py without rewriting the generator.
"""

import math
import numpy as np

from .geom import _box, _cyl, _cone, _sphere, _ellipsoid
from .materials import (M_GROUND, M_SIDEWALK, M_WATER, M_WALL_A, M_WALL_B, M_WALL_C, M_WALL_D,
                        M_ROOF, M_WINDOW, M_WOOD, M_TREE, M_LEAF, M_METAL, M_LAMP, M_BEACON,
                        M_STONE, M_MARBLE, M_DOME, M_GRASS, M_BARK, M_BOAT, M_SAIL, M_MOUNTAIN,
                        M_HAZE_TREE)

# ---------------------------------------------------------------- geometry helpers

def add_shape(S, s):
    S.append(s)
    return s


def box(S, lo, hi, mat):
    return add_shape(S, _box(tuple(float(v) for v in lo), tuple(float(v) for v in hi), 0, mat))


def cyl(S, x, y, z0, r, h, mat, r2=None, top=None):
    if r2 is None:
        return add_shape(S, _cyl(float(x), float(y), float(z0), float(r), float(h), 0, mat))
    return add_shape(S, _cone(float(x), float(y), float(z0), float(r), float(r2), float(h), 0, mat))


# ---------------------------------------------------------------- lights

class Lights:
    def __init__(self):
        self.rows = []

    def add(self, x, y, z, rad, r, g, b, power):
        self.rows.append((float(x), float(y), float(z), float(rad), float(r), float(g), float(b), float(power)))

    def array(self):
        if not self.rows:
            return np.zeros((0, 8), np.float64), np.zeros(0, np.float64), 0.0
        a = np.array(self.rows, np.float64)
        cum = np.cumsum(a[:, 7])
        return a, cum, float(cum[-1])


# ---------------------------------------------------------------- pieces

def lantern(S, L, x, y, z0, h=5.2, power=420.0, warm=(1.0, 0.70, 0.40), height_top=None):
    """Street lamp: slim pole + lantern glass; also registers the light."""
    cyl(S, x, y, z0, 0.10, h, M_METAL)
    cyl(S, x, y, z0 + h, 0.34, 0.62, M_LAMP, r2=0.30)
    box(S, (x - 0.38, y - 0.38, z0 + h + 0.58), (x + 0.38, y + 0.38, z0 + h + 0.70), M_METAL)
    L.add(x, y, z0 + h + 0.3, 2.0, warm[0], warm[1], warm[2], power)


def tree_plane(S, x, y, z0=0.0, s=1.0):
    cyl(S, x, y, z0, 0.28 * s, 3.4 * s, M_BARK)
    add_shape(S, _ellipsoid(x, y, z0 + 5.0 * s, 2.6 * s, 2.6 * s, 2.5 * s, 0, M_TREE))


def tree_cypress(S, x, y, z0=0.0, s=1.0):
    cyl(S, x, y, z0, 0.22 * s, 1.6 * s, M_BARK)
    cyl(S, x, y, z0 + 1.2 * s, 0.85 * s, 8.5 * s, M_HAZE_TREE, r2=0.08)


def tower(S, L, x, y, w, d, h, mat, tall=False, beacon=None, rng=None):
    box(S, (x - w / 2, y - d / 2, 0), (x + w / 2, y + d / 2, h), mat)
    # roof slab + mast
    box(S, (x - w / 2 - 0.4, y - d / 2 - 0.4, h), (x + w / 2 + 0.4, y + d / 2 + 0.4, h + 0.9), M_DOME)
    if tall and rng is not None and rng.random() < 0.7:
        mh = 6.0 + rng.random() * 8.0
        cyl(S, x, y, h + 0.9, 0.25, mh, M_METAL)
        add_shape(S, _sphere(x, y, h + 0.9 + mh, 0.45, 0, M_BEACON))
        L.add(x, y, h + 0.9 + mh, 1.0, 1.0, 0.12, 0.08, 60.0)
        beacon = True
    return beacon


def old_house(S, x, y, w, d, h, rng):
    """Low tile-roofed house: plaster box + timber band + pyramid roof."""
    mat = [M_WALL_A, M_WALL_B, M_WALL_C, M_WALL_D][int(rng.integers(0, 4))]
    box(S, (x - w / 2, y - d / 2, 0), (x + w / 2, y + d / 2, h), mat)
    # a timber cantilever floor band on some
    if rng.random() < 0.5:
        box(S, (x - w / 2 - 0.45, y - d / 2 - 0.45, h * 0.45), (x + w / 2 + 0.45, y + d / 2 + 0.45, h * 0.45 + 0.5), M_WOOD)
    r = 0.5 * math.sqrt(w * w + d * d) + 0.6
    cyl(S, x, y, h, r, min(w, d) * 0.42, M_ROOF, r2=0.15)


def mosque(S, L, x, y, scale=1.0):
    """Domed stone mosque with two minarets and a courtyard."""
    s = scale
    bw, bd, bh = 28 * s, 34 * s, 13 * s
    box(S, (x - bw / 2, y - bd / 2, 0), (x + bw / 2, y + bd / 2, bh), M_STONE)
    # central dome (lower half hidden inside the prayer hall)
    add_shape(S, _ellipsoid(x, y, bh + 2 * s, 10.5 * s, 10.5 * s, 11.5 * s, 0, M_DOME))
    # half domes
    add_shape(S, _ellipsoid(x - 12 * s, y, bh + 1 * s, 5.5 * s, 6.5 * s, 6.0 * s, 0, M_DOME))
    add_shape(S, _ellipsoid(x + 12 * s, y, bh + 1 * s, 5.5 * s, 6.5 * s, 6.0 * s, 0, M_DOME))
    # finial
    cyl(S, x, y, bh + 13 * s, 0.35 * s, 3.5 * s, M_METAL)
    # minarets
    for mx in (x - bw / 2 - 3.0 * s, x + bw / 2 + 3.0 * s):
        cyl(S, mx, y + bd / 2 - 4 * s, 0, 1.5 * s, 30 * s, M_STONE)
        cyl(S, mx, y + bd / 2 - 4 * s, 21 * s, 2.3 * s, 1.1 * s, M_STONE)
        cyl(S, mx, y + bd / 2 - 4 * s, 30 * s, 1.7 * s, 7.0 * s, M_DOME, r2=0.12)
    # courtyard arcade
    box(S, (x - bw / 2 - 6 * s, y - bd / 2 - 10 * s, 0), (x + bw / 2 + 6 * s, y - bd / 2, 4.4 * s), M_STONE)
    return bw, bd


def car(S, L, x, y, heading, rng, lit=True):
    """Simple car on the boulevard; heading along x or y."""
    if abs(heading) < 0.5:
        box(S, (x - 2.1, y - 0.9, 0.25), (x + 2.1, y + 0.9, 1.0), M_METAL if rng.random() < 0.5 else M_WOOD)
        box(S, (x - 1.1, y - 0.8, 1.0), (x + 1.2, y + 0.8, 1.55), M_DOME)
        if lit:
            add_shape(S, _sphere(x + 2.15, y - 0.55, 0.75, 0.16, 0, M_LAMP))
            add_shape(S, _sphere(x + 2.15, y + 0.55, 0.75, 0.16, 0, M_LAMP))
            L.add(x + 2.2, y, 0.8, 0.8, 1.0, 0.93, 0.78, 35.0)
    else:
        box(S, (x - 0.9, y - 2.1, 0.25), (x + 0.9, y + 2.1, 1.0), M_METAL if rng.random() < 0.5 else M_WOOD)
        box(S, (x - 0.8, y - 1.1, 1.0), (x + 0.8, y + 1.2, 1.55), M_DOME)
        if lit:
            add_shape(S, _sphere(x - 0.55, y + 2.15, 0.75, 0.16, 0, M_LAMP))
            add_shape(S, _sphere(x + 0.55, y + 2.15, 0.75, 0.16, 0, M_LAMP))
            L.add(x, y + 2.2, 0.8, 0.8, 1.0, 0.93, 0.78, 35.0)


# ---------------------------------------------------------------- the city

def build(seed=7, R=2.0):
    """Return dict(shapes, lights, light_cum, light_tot)."""
    rng = np.random.default_rng(seed)
    S = []
    L = Lights()

    RIVER_Y = 130.0
    RIVER_HALF = 15.0
    BLVD_Y = -170.0          # street centre between blocks gy=-3 and gy=-2
    BLVD_HALF = 8.0
    AVE_X = 42.0             # street centre between blocks gx=0 and gx=1
    AVE_HALF = 8.0

    # ---- ground plane handled by the renderer; river strip + quays + bridge ----
    box(S, (-900, RIVER_Y - RIVER_HALF, 0.0), (900, RIVER_Y + RIVER_HALF, 0.06), M_WATER)
    box(S, (-900, RIVER_Y - RIVER_HALF - 1.2, 0.0), (900, RIVER_Y - RIVER_HALF, 1.1), M_STONE)
    box(S, (-900, RIVER_Y + RIVER_HALF, 0.0), (900, RIVER_Y + RIVER_HALF + 1.2, 1.1), M_STONE)
    # bridge over the avenue
    box(S, (AVE_X - AVE_HALF, RIVER_Y - RIVER_HALF - 2, 0.0), (AVE_X + AVE_HALF, RIVER_Y + RIVER_HALF + 2, 1.3), M_STONE)
    box(S, (AVE_X - AVE_HALF, RIVER_Y - RIVER_HALF - 2, 1.3), (AVE_X - AVE_HALF + 0.5, RIVER_Y + RIVER_HALF + 2, 2.0), M_STONE)
    box(S, (AVE_X + AVE_HALF - 0.5, RIVER_Y - RIVER_HALF - 2, 1.3), (AVE_X + AVE_HALF, RIVER_Y + RIVER_HALF + 2, 2.0), M_STONE)
    # second footbridge further east
    box(S, (210, RIVER_Y - RIVER_HALF - 2, 0.0), (219, RIVER_Y + RIVER_HALF + 2, 1.4), M_STONE)

    # ---- mountains (Uludag-like backdrop to the north) ----
    add_shape(S, _ellipsoid(-80, 1500, -80, 1500, 620, 720, 0, M_MOUNTAIN))
    add_shape(S, _ellipsoid(650, 1650, -60, 1100, 500, 560, 0, M_MOUNTAIN))
    add_shape(S, _ellipsoid(-950, 1350, -50, 900, 520, 520, 0, M_MOUNTAIN))

    # ---- city blocks ----
    bw, bd = 84.0, 68.0       # block pitch
    street = 16.0
    half_x = bw / 2 - street / 2
    half_y = bd / 2 - street / 2

    cx_core, cy_core = 70.0, -170.0

    n_towers = 0
    for gx in range(-7, 8):
        for gy in range(-5, 8):
            bx = gx * bw
            by = gy * bd
            # skip blocks intersecting the river corridor and its banks
            if by + half_y > RIVER_Y - RIVER_HALF - 14 and by - half_y < RIVER_Y + RIVER_HALF + 14:
                continue
            dist_core = math.hypot(bx - cx_core, by - cy_core)
            old_town = (by > RIVER_Y + 30) or (bx < -330)
            # subdivided parcels inside the block
            if old_town:
                nx = int(rng.integers(2, 4)); ny = int(rng.integers(2, 4))
            else:
                nx = int(rng.integers(1, 3)); ny = int(rng.integers(1, 3))
            plt_w = (2 * half_x) / nx
            plt_d = (2 * half_y) / ny
            for ix in range(nx):
                for iy in range(ny):
                    px = bx - half_x + (ix + 0.5) * plt_w
                    py = by - half_y + (iy + 0.5) * plt_d
                    if old_town:
                        # low houses with trees, skip some plots
                        if rng.random() < 0.16:
                            tree_cypress(S, px + rng.normal(0, 3), py + rng.normal(0, 3), 0, 1.0 + 0.4 * rng.random())
                            continue
                        w = plt_w * (0.55 + 0.3 * rng.random())
                        d = plt_d * (0.55 + 0.3 * rng.random())
                        h = 5.5 + rng.random() * 4.5
                        old_house(S, px + rng.normal(0, 2), py + rng.normal(0, 2), w, d, h, rng)
                        if rng.random() < 0.3:
                            tree_plane(S, px + plt_w * 0.4, py + plt_d * 0.4, 0, 0.8 + 0.3 * rng.random())
                    else:
                        core = max(0.0, 1.0 - dist_core / 330.0)
                        w = plt_w * (0.62 + 0.2 * rng.random())
                        d = plt_d * (0.62 + 0.2 * rng.random())
                        if core > 0.25 and rng.random() < 0.85:
                            h = 26.0 + core * (55.0 + 95.0 * rng.random())
                            mat = M_WINDOW if rng.random() < 0.72 else [M_WALL_A, M_WALL_B, M_WALL_C][int(rng.integers(0, 3))]
                            tall = core > 0.55
                            tower(S, L, px, py, w, d, h, mat, tall=tall, rng=rng)
                            n_towers += 1
                        else:
                            # mid-rise block with a shop-like warm facade
                            h = 11.0 + 16.0 * rng.random()
                            mat = [M_WALL_A, M_WALL_B, M_WALL_C][int(rng.integers(0, 3))]
                            tower(S, L, px, py, w, d, h, mat, tall=False)
                            n_towers += 1
            # street trees on the block's sidewalk ring
            if rng.random() < 0.35 and not old_town:
                tree_plane(S, bx + half_x - 1.0, by + rng.uniform(-half_y, half_y) * 0.8, 0, 0.9)

    # ---- mosque on the old-town side (north of the river) ----
    mosque(S, L, -70.0, 300.0, 1.0)
    mosque(S, L, 190.0, 265.0, 0.72)
    # small square / park with cypress grove near the mosque
    for k in range(14):
        tree_cypress(S, -150 + k * 7.5 + rng.normal(0, 1.5), 242 + rng.normal(0, 6), 0, 0.9 + 0.5 * rng.random())
    # plaza lanterns around the mosque and a few lanes between the old houses
    for (lx, ly) in [(-102, 250), (-38, 250), (-102, 292), (-38, 292), (-160, 262), (20, 262)]:
        lantern(S, L, lx, ly, 0.0, h=4.4, power=300.0, warm=(1.0, 0.74, 0.46))
    for _k in range(26):
        gx = int(rng.integers(-6, 5)); gy = int(rng.integers(3, 7))
        lantern(S, L, gx * bw + rng.uniform(-40, 40), gy * bd + rng.choice([-34.0, 34.0]) + rng.uniform(-2, 2),
                0.0, h=4.0, power=210.0, warm=(1.0, 0.72, 0.42))

    # ---- boulevard: lanterns, trees, cars ----
    for x in range(-560, 600, 26):
        if abs(x - AVE_X) < AVE_HALF + 3:
            continue
        for sy in (-1, 1):
            y = BLVD_Y + sy * (BLVD_HALF - 1.6)
            lantern(S, L, x + (sy * 6.5), y, 0.0, h=5.4, power=380.0, warm=(1.0, 0.72, 0.42))
            if (x // 26) % 2 == 0 and rng.random() < 0.7:
                tree_plane(S, x + 13 + rng.normal(0, 1), y + sy * 1.4, 0, 0.85)
    for y in range(-470, 100, 26):
        if abs(y - BLVD_Y) < BLVD_HALF + 2:
            continue
        for sx in (-1, 1):
            x = AVE_X + sx * (AVE_HALF - 1.6)
            lantern(S, L, x, y, 0.0, h=5.2, power=340.0, warm=(1.0, 0.72, 0.42))
    # lamps along the river banks
    for x in range(-500, 520, 34):
        lantern(S, L, x + 5, RIVER_Y - RIVER_HALF - 3.5, 0.0, h=4.6, power=300.0, warm=(1.0, 0.76, 0.5))
        lantern(S, L, x + 21, RIVER_Y + RIVER_HALF + 3.5, 0.0, h=4.6, power=300.0, warm=(1.0, 0.76, 0.5))
    # cars on the boulevard
    for k in range(18):
        x = rng.uniform(-520, 520)
        if abs(x - AVE_X) < 16:
            continue
        sy = -1 if rng.random() < 0.5 else 1
        car(S, L, x, BLVD_Y + sy * 2.8, 0.0, rng, lit=True)
    for k in range(8):
        y = rng.uniform(-420, 90)
        sx = -1 if rng.random() < 0.5 else 1
        car(S, L, AVE_X + sx * 2.8, y, 1.0, rng, lit=True)

    # ---- riverside trees ----
    for x in range(-500, 520, 46):
        tree_plane(S, x + 3, RIVER_Y - RIVER_HALF - 5.5, 0, 0.9 + 0.3 * rng.random())
        tree_plane(S, x + 29, RIVER_Y + RIVER_HALF + 5.5, 0, 0.9 + 0.3 * rng.random())

    # ---- a few boats on the river ----
    for k in range(5):
        bx = -220 + k * 110 + rng.uniform(-20, 20)
        box(S, (bx - 5, RIVER_Y - 1.6, 0.06), (bx + 5, RIVER_Y + 1.6, 1.0), M_BOAT)
        box(S, (bx - 4.2, RIVER_Y - 1.2, 1.0), (bx + 4.2, RIVER_Y + 1.2, 1.35), M_WOOD)
        lsx = bx + rng.uniform(-2, 2); lsz = 1.6
        add_shape(S, _sphere(lsx, RIVER_Y, lsz, 0.22, 0, M_LAMP))
        L.add(lsx, RIVER_Y, lsz, 0.7, 1.0, 0.72, 0.4, 90.0)

    lights, cum, tot = L.array()
    return dict(shapes=S, lights=lights, light_cum=cum, light_tot=tot,
                info=dict(buildings=n_towers, shapes=len(S), lights=len(L.rows)))
