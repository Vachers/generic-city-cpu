"""Signed-distance shapes shared by the CPU renderer and the city generator.

Every shape is a dict with an integer ``kind``.  ``sd(pr, shape)`` returns the signed distance
from point ``pr = (x, y, z)`` (negative inside), and ``bounds(shape)`` an axis aligned box that
contains it.  The renderer samples the scene as one signed distance field, so any new shape added
here can be placed by the city generator without touching the renderer.
"""

import math

K_BOX = 0
K_CYL = 1          # vertical cylinder standing on z0
K_CONE = 2         # vertical frustum, radius r (bottom) .. r2 (top), z0 .. z0+h
K_SPHERE = 3
K_ELLIPSOID = 4


def _box(lo, hi, tag=0, mat=0, extra=None):
    return dict(kind=K_BOX, lo=lo, hi=hi, tag=tag, mat=mat, extra=extra or {})


def _cyl(x, y, z0, r, h, tag=0, mat=0, extra=None):
    return dict(kind=K_CYL, x=x, y=y, z0=z0, r=r, h=h, tag=tag, mat=mat, extra=extra or {})


def _cone(x, y, z0, r, r2, h, tag=0, mat=0, extra=None):
    return dict(kind=K_CONE, x=x, y=y, z0=z0, r=r, r2=r2, h=h, tag=tag, mat=mat, extra=extra or {})


def _sphere(x, y, z, r, tag=0, mat=0, extra=None):
    return dict(kind=K_SPHERE, x=x, y=y, z=z, r=r, tag=tag, mat=mat, extra=extra or {})


def _ellipsoid(x, y, z, rx, ry, rz, tag=0, mat=0, extra=None):
    return dict(kind=K_ELLIPSOID, x=x, y=y, z=z, rx=rx, ry=ry, rz=rz, tag=tag, mat=mat, extra=extra or {})


def sd(pr, s):
    k = s["kind"]
    if k == K_BOX:
        lo = s["lo"]; hi = s["hi"]
        dx = max(lo[0] - pr[0], pr[0] - hi[0])
        dy = max(lo[1] - pr[1], pr[1] - hi[1])
        dz = max(lo[2] - pr[2], pr[2] - hi[2])
        ox = max(dx, 0.0); oy = max(dy, 0.0); oz = max(dz, 0.0)
        inside = min(max(dx, dy, dz), 0.0)
        return math.sqrt(ox * ox + oy * oy + oz * oz) + inside
    if k == K_CYL:
        dx = pr[0] - s["x"]; dy = pr[1] - s["y"]
        rr = math.sqrt(dx * dx + dy * dy) - s["r"]
        dz = s["z0"] - pr[2]
        dz2 = pr[2] - (s["z0"] + s["h"])
        if dz > dz2:
            dz2 = dz
        ox = rr if rr > 0.0 else 0.0; oz = dz2 if dz2 > 0.0 else 0.0
        return math.sqrt(ox * ox + oz * oz) + min(max(rr, dz2), 0.0)
    if k == K_CONE:
        dx = pr[0] - s["x"]; dy = pr[1] - s["y"]
        rad = math.sqrt(dx * dx + dy * dy)
        h = s["h"]; r1 = s["r"]; r2 = s["r2"]
        t = (pr[2] - s["z0"]) / h
        if t < 0.0: t = 0.0
        if t > 1.0: t = 1.0
        rc = r1 + (r2 - r1) * t
        dr = rad - rc
        dz = max(s["z0"] - pr[2], pr[2] - (s["z0"] + h))
        ox = dr if dr > 0.0 else 0.0; oz = dz if dz > 0.0 else 0.0
        return math.sqrt(ox * ox + oz * oz) + min(max(dr, dz), 0.0)
    if k == K_SPHERE:
        dx = pr[0] - s["x"]; dy = pr[1] - s["y"]; dz = pr[2] - s["z"]
        return math.sqrt(dx * dx + dy * dy + dz * dz) - s["r"]
    if k == K_ELLIPSOID:
        dx = (pr[0] - s["x"]) / s["rx"]; dy = (pr[1] - s["y"]) / s["ry"]; dz = (pr[2] - s["z"]) / s["rz"]
        k0 = math.sqrt(dx * dx + dy * dy + dz * dz)
        fx = dx / s["rx"]; fy = dy / s["ry"]; fz = dz / s["rz"]
        k1 = math.sqrt(fx * fx + fy * fy + fz * fz)
        if k1 < 1e-9:
            return -min(s["rx"], s["ry"], s["rz"])
        return k0 * (k0 - 1.0) / k1
    raise ValueError("unknown shape kind")


def bounds(s):
    k = s["kind"]
    if k == K_BOX:
        return s["lo"], s["hi"]
    if k == K_CYL:
        return (s["x"] - s["r"], s["y"] - s["r"], s["z0"]), (s["x"] + s["r"], s["y"] + s["r"], s["z0"] + s["h"])
    if k == K_CONE:
        r = max(s["r"], s["r2"])
        return (s["x"] - r, s["y"] - r, s["z0"]), (s["x"] + r, s["y"] + r, s["z0"] + s["h"])
    if k == K_SPHERE:
        return (s["x"] - s["r"], s["y"] - s["r"], s["z"] - s["r"]), (s["x"] + s["r"], s["y"] + s["r"], s["z"] + s["r"])
    if k == K_ELLIPSOID:
        return (s["x"] - s["rx"], s["y"] - s["ry"], s["z"] - s["rz"]), (s["x"] + s["rx"], s["y"] + s["ry"], s["z"] + s["rz"])
    raise ValueError("unknown shape kind")
