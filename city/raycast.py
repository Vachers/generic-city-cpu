"""Analytic ray casting against the shape kinds, accelerated by the BVH.

Each shape kind has an exact ray intersection and an analytic normal, so primary and shadow rays
are O(log n) instead of sphere-traced.  Shapes: 0 box, 1 cylinder (z axis), 2 cone frustum
(z axis), 3 sphere, 4 ellipsoid.
"""

import math
import numpy as np
from numba import njit

INF = 1e30


@njit(inline="always")
def _slab(ox, oy, oz, dx, dy, dz, b, tmax):
    """Entry t of ray into AABB b (minx,miny,minz,maxx,maxy,maxz), or INF."""
    t0 = 0.0; t1 = tmax
    # x
    if abs(dx) < 1e-12:
        if ox < b[0] or ox > b[3]:
            return INF
    else:
        inv = 1.0 / dx
        ta = (b[0] - ox) * inv; tb = (b[3] - ox) * inv
        if ta > tb:
            ta, tb = tb, ta
        if ta > t0: t0 = ta
        if tb < t1: t1 = tb
        if t0 > t1: return INF
    if abs(dy) < 1e-12:
        if oy < b[1] or oy > b[4]:
            return INF
    else:
        inv = 1.0 / dy
        ta = (b[1] - oy) * inv; tb = (b[4] - oy) * inv
        if ta > tb:
            ta, tb = tb, ta
        if ta > t0: t0 = ta
        if tb < t1: t1 = tb
        if t0 > t1: return INF
    if abs(dz) < 1e-12:
        if oz < b[2] or oz > b[5]:
            return INF
    else:
        inv = 1.0 / dz
        ta = (b[2] - oz) * inv; tb = (b[5] - oz) * inv
        if ta > tb:
            ta, tb = tb, ta
        if ta > t0: t0 = ta
        if tb < t1: t1 = tb
        if t0 > t1: return INF
    return t0


@njit(inline="always")
def _hit_shape(i, kinds, params, ox, oy, oz, dx, dy, dz, tmax):
    """Smallest t in (1e-4, tmax) hitting shape i, or INF."""
    k = kinds[i]
    q = params[i]
    best = INF
    if k == 0:
        t0 = 0.0; t1 = tmax
        for a in range(3):
            o = ox if a == 0 else (oy if a == 1 else oz)
            d = dx if a == 0 else (dy if a == 1 else dz)
            lo = q[a]; hi = q[a + 3]
            if abs(d) < 1e-12:
                if o < lo or o > hi:
                    t1 = -1.0
                    break
            else:
                inv = 1.0 / d
                ta = (lo - o) * inv; tb = (hi - o) * inv
                if ta > tb:
                    ta, tb = tb, ta
                if ta > t0: t0 = ta
                if tb < t1: t1 = tb
                if t0 > t1:
                    t1 = -1.0
                    break
        if t1 < t0:
            return INF
        if t0 > 1e-4 and t0 < tmax:
            return t0
        if t1 > 1e-4 and t1 <= tmax:
            return t1
        return INF
    if k == 1:      # cylinder x,y,z0,r,h
        x = ox - q[0]; y = oy - q[1]
        r = q[3]; z0 = q[2]; z1 = z0 + q[4]
        a = dx * dx + dy * dy
        if a > 1e-14:
            b = 2.0 * (x * dx + y * dy)
            c = x * x + y * y - r * r
            disc = b * b - 4.0 * a * c
            if disc >= 0.0:
                sq = math.sqrt(disc)
                t = (-b - sq) / (2.0 * a)
                if t > 1e-4 and t < best:
                    z = oz + dz * t
                    if z >= z0 and z <= z1:
                        best = t
                t = (-b + sq) / (2.0 * a)
                if t > 1e-4 and t < best:
                    z = oz + dz * t
                    if z >= z0 and z <= z1:
                        best = t
        # caps
        if abs(dz) > 1e-12:
            t = (z0 - oz) / dz
            if t > 1e-4 and t < best:
                xx = ox + dx * t - q[0]; yy = oy + dy * t - q[1]
                if xx * xx + yy * yy <= r * r:
                    best = t
            t = (z1 - oz) / dz
            if t > 1e-4 and t < best:
                xx = ox + dx * t - q[0]; yy = oy + dy * t - q[1]
                if xx * xx + yy * yy <= r * r:
                    best = t
        return best
    if k == 2:      # cone frustum x,y,z0,r,r2,h
        x = ox - q[0]; y = oy - q[1]
        z0 = q[2]; h = q[5]; r1 = q[3]; r2 = q[4]
        z1 = z0 + h
        kk = (r2 - r1) / h
        A = r1 + kk * (oz - z0)
        B = kk * dz
        a = dx * dx + dy * dy - B * B
        b = 2.0 * (x * dx + y * dy - A * B)
        c = x * x + y * y - A * A
        if abs(a) > 1e-12:
            disc = b * b - 4.0 * a * c
            if disc >= 0.0:
                sq = math.sqrt(disc)
                t = (-b - sq) / (2.0 * a)
                if t > 1e-4 and t < best:
                    z = oz + dz * t
                    if z >= z0 and z <= z1:
                        best = t
                t = (-b + sq) / (2.0 * a)
                if t > 1e-4 and t < best:
                    z = oz + dz * t
                    if z >= z0 and z <= z1:
                        best = t
        elif abs(b) > 1e-12:
            t = -c / b
            if t > 1e-4 and t < best:
                z = oz + dz * t
                if z >= z0 and z <= z1:
                    best = t
        # caps at z0 (radius r1) and z1 (radius r2)
        if abs(dz) > 1e-12:
            t = (z0 - oz) / dz
            if t > 1e-4 and t < best:
                xx = ox + dx * t - q[0]; yy = oy + dy * t - q[1]
                if xx * xx + yy * yy <= r1 * r1:
                    best = t
            t = (z1 - oz) / dz
            if t > 1e-4 and t < best:
                xx = ox + dx * t - q[0]; yy = oy + dy * t - q[1]
                if xx * xx + yy * yy <= r2 * r2:
                    best = t
        return best
    if k == 3:      # sphere x,y,z,r
        x = ox - q[0]; y = oy - q[1]; z = oz - q[2]
        a = dx * dx + dy * dy + dz * dz
        b = 2.0 * (x * dx + y * dy + z * dz)
        c = x * x + y * y + z * z - q[3] * q[3]
        disc = b * b - 4.0 * a * c
        if disc < 0.0:
            return INF
        sq = math.sqrt(disc)
        t = (-b - sq) / (2.0 * a)
        if t > 1e-4 and t < tmax:
            return t
        t = (-b + sq) / (2.0 * a)
        if t > 1e-4 and t < tmax:
            return t
        return INF
    # ellipsoid x,y,z,rx,ry,rz
    x = (ox - q[0]) / q[3]; y = (oy - q[1]) / q[4]; z = (oz - q[2]) / q[5]
    ex = dx / q[3]; ey = dy / q[4]; ez = dz / q[5]
    a = ex * ex + ey * ey + ez * ez
    b = 2.0 * (x * ex + y * ey + z * ez)
    c = x * x + y * y + z * z - 1.0
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return INF
    sq = math.sqrt(disc)
    t = (-b - sq) / (2.0 * a)
    if t > 1e-4 and t < tmax:
        return t
    t = (-b + sq) / (2.0 * a)
    if t > 1e-4 and t < tmax:
        return t
    return INF


@njit(inline="always")
def _normal(i, kinds, params, px, py, pz, out):
    k = kinds[i]
    q = params[i]
    if k == 0:      # box
        dx0 = px - q[0]; dx1 = q[3] - px
        dy0 = py - q[1]; dy1 = q[4] - py
        dz0 = pz - q[2]; dz1 = q[5] - pz
        m = min(min(min(dx0, dx1), min(dy0, dy1)), min(dz0, dz1))
        if m == dx0: out[0] = -1.0; out[1] = 0.0; out[2] = 0.0
        elif m == dx1: out[0] = 1.0; out[1] = 0.0; out[2] = 0.0
        elif m == dy0: out[0] = 0.0; out[1] = -1.0; out[2] = 0.0
        elif m == dy1: out[0] = 0.0; out[1] = 1.0; out[2] = 0.0
        elif m == dz0: out[0] = 0.0; out[1] = 0.0; out[2] = -1.0
        else: out[0] = 0.0; out[1] = 0.0; out[2] = 1.0
        return
    if k == 1:      # cylinder
        z0 = q[2]; z1 = z0 + q[4]
        if pz <= z0 + 1e-3: out[0] = 0.0; out[1] = 0.0; out[2] = -1.0; return
        if pz >= z1 - 1e-3: out[0] = 0.0; out[1] = 0.0; out[2] = 1.0; return
        dx = px - q[0]; dy = py - q[1]
        l = math.sqrt(dx * dx + dy * dy)
        if l < 1e-12: l = 1.0
        out[0] = dx / l; out[1] = dy / l; out[2] = 0.0
        return
    if k == 2:      # cone frustum
        z0 = q[2]; z1 = z0 + q[5]; r1 = q[3]; r2 = q[4]
        if pz <= z0 + 1e-3: out[0] = 0.0; out[1] = 0.0; out[2] = -1.0; return
        if pz >= z1 - 1e-3: out[0] = 0.0; out[1] = 0.0; out[2] = 1.0; return
        kk = (r2 - r1) / q[5]
        t = (pz - z0) / q[5]
        if t < 0.0: t = 0.0
        if t > 1.0: t = 1.0
        rc = r1 + (r2 - r1) * t
        nx = px - q[0]; ny = py - q[1]; nz = -kk * rc
        l = math.sqrt(nx * nx + ny * ny + nz * nz)
        if l < 1e-12: l = 1.0
        out[0] = nx / l; out[1] = ny / l; out[2] = nz / l
        return
    if k == 3:      # sphere
        dx = px - q[0]; dy = py - q[1]; dz = pz - q[2]
        l = math.sqrt(dx * dx + dy * dy + dz * dz)
        if l < 1e-12: l = 1.0
        out[0] = dx / l; out[1] = dy / l; out[2] = dz / l
        return
    # ellipsoid
    nx = (px - q[0]) / (q[3] * q[3]); ny = (py - q[1]) / (q[4] * q[4]); nz = (pz - q[2]) / (q[5] * q[5])
    l = math.sqrt(nx * nx + ny * ny + nz * nz)
    if l < 1e-12: l = 1.0
    out[0] = nx / l; out[1] = ny / l; out[2] = nz / l


@njit(cache=True)
def raycast(ox, oy, oz, dx, dy, dz, tmax,
            node_box, node_idx, kinds, params, ground_z, hit, stack):
    """Closest hit in front of the ray.  hit = [t, shape_idx, nx, ny, nz, px, py, pz].
    shape_idx == -2 means the ground plane; hit[0] < 0 on miss."""
    best_t = tmax + 1.0
    best_i = -1
    # ground plane
    if dz < -1e-9:
        tg = (ground_z - oz) / dz
        if tg > 1e-4 and tg < best_t:
            best_t = tg; best_i = -2
    # BVH traversal
    sp = 0
    stack[sp] = 0; sp += 1
    while sp > 0:
        sp -= 1
        ni = stack[sp]
        te = _slab(ox, oy, oz, dx, dy, dz, node_box[ni], best_t if best_i >= 0 else tmax)
        if te >= best_t:
            continue
        li = node_idx[ni, 0]; ri = node_idx[ni, 1]
        st = node_idx[ni, 2]; cnt = node_idx[ni, 3]
        if cnt >= 0:
            for j in range(st, st + cnt):
                t = _hit_shape(j, kinds, params, ox, oy, oz, dx, dy, dz, best_t if best_i >= 0 else tmax)
                if t < best_t:
                    best_t = t; best_i = j
        else:
            tl = _slab(ox, oy, oz, dx, dy, dz, node_box[li], best_t if best_i >= 0 else tmax)
            tr = _slab(ox, oy, oz, dx, dy, dz, node_box[ri], best_t if best_i >= 0 else tmax)
            if tl < best_t and tr < best_t:
                if sp < 124:
                    if tl <= tr:
                        stack[sp] = ri; sp += 1
                        stack[sp] = li; sp += 1
                    else:
                        stack[sp] = li; sp += 1
                        stack[sp] = ri; sp += 1
            elif tl < best_t and sp < 126:
                stack[sp] = li; sp += 1
            elif tr < best_t and sp < 126:
                stack[sp] = ri; sp += 1
    if best_i == -1:
        hit[0] = -1.0
        return
    px = ox + dx * best_t; py = oy + dy * best_t; pz = oz + dz * best_t
    hit[0] = best_t
    hit[1] = best_i
    if best_i == -2:
        hit[2] = 0.0; hit[3] = 0.0; hit[4] = 1.0
    else:
        nrm = np.empty(3, np.float64)
        _normal(best_i, kinds, params, px, py, pz, nrm)
        hit[2] = nrm[0]; hit[3] = nrm[1]; hit[4] = nrm[2]
    hit[5] = px; hit[6] = py; hit[7] = pz


@njit(cache=True)
def occluded(ox, oy, oz, dx, dy, dz, tmax, node_box, node_idx, kinds, params, stack):
    """Any-hit shadow query (no ground plane)."""
    sp = 0
    stack[sp] = 0; sp += 1
    while sp > 0:
        sp -= 1
        ni = stack[sp]
        te = _slab(ox, oy, oz, dx, dy, dz, node_box[ni], tmax)
        if te >= tmax:
            continue
        li = node_idx[ni, 0]; ri = node_idx[ni, 1]
        st = node_idx[ni, 2]; cnt = node_idx[ni, 3]
        if cnt >= 0:
            for j in range(st, st + cnt):
                t = _hit_shape(j, kinds, params, ox, oy, oz, dx, dy, dz, tmax)
                if t < tmax:
                    return True
        else:
            if sp < 124:
                stack[sp] = li; sp += 1
                stack[sp] = ri; sp += 1
    return False
