"""Numba kernels for the SDF scene: shape distances, nearest-shape query over the BVH, ray march."""

import math
import numpy as np
from numba import njit

INF = 1e30

K_BOX, K_CYL, K_CONE, K_SPHERE, K_ELL = 0, 1, 2, 3, 4


@njit(inline="always")
def sd_shape(i, px, py, pz, kinds, params):
    k = kinds[i]
    q = params[i]
    if k == 0:      # box: lo(0..2), hi(3..5)
        dx = max(q[0] - px, px - q[3]); dx = max(dx, 0.0)
        dy = max(q[1] - py, py - q[4]); dy = max(dy, 0.0)
        dz = max(q[2] - pz, pz - q[5]); dz = max(dz, 0.0)
        m = max(max(q[0] - px, px - q[3]), max(q[1] - py, py - q[4]))
        m = max(m, max(q[2] - pz, pz - q[5]))
        inside = min(m, 0.0)
        return math.sqrt(dx * dx + dy * dy + dz * dz) + inside
    if k == 1:      # cylinder on z0: x,y,z0,r,h
        dx = px - q[0]; dy = py - q[1]
        rr = math.sqrt(dx * dx + dy * dy) - q[3]
        dz = q[2] - pz
        dz2 = pz - (q[2] + q[4])
        dz2 = dz if dz > dz2 else dz2
        ox = rr if rr > 0.0 else 0.0
        oz = dz2 if dz2 > 0.0 else 0.0
        return math.sqrt(ox * ox + oz * oz) + min(max(rr, dz2), 0.0)
    if k == 2:      # cone frustum: x,y,z0,r,r2,h
        dx = px - q[0]; dy = py - q[1]
        rad = math.sqrt(dx * dx + dy * dy)
        h = q[5]; r1 = q[3]; r2 = q[4]
        t = (pz - q[2]) / h
        t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
        dr = rad - (r1 + (r2 - r1) * t)
        dz = q[2] - pz
        dz2 = pz - (q[2] + h)
        dz2 = dz if dz > dz2 else dz2
        ox = dr if dr > 0.0 else 0.0
        oz = dz2 if dz2 > 0.0 else 0.0
        return math.sqrt(ox * ox + oz * oz) + min(max(dr, dz2), 0.0)
    if k == 3:      # sphere: x,y,z,r
        dx = px - q[0]; dy = py - q[1]; dz = pz - q[2]
        return math.sqrt(dx * dx + dy * dy + dz * dz) - q[3]
    # ellipsoid: x,y,z,rx,ry,rz
    dx = (px - q[0]) / q[3]; dy = (py - q[1]) / q[4]; dz = (pz - q[2]) / q[5]
    k0 = math.sqrt(dx * dx + dy * dy + dz * dz)
    fx = dx / q[3]; fy = dy / q[4]; fz = dz / q[5]
    k1 = math.sqrt(fx * fx + fy * fy + fz * fz)
    if k1 < 1e-9:
        return -min(q[3], min(q[4], q[5]))
    return k0 * (k0 - 1.0) / k1


@njit(inline="always")
def atan2(y, x):
    return np.arctan2(y, x)


@njit(inline="always")
def _box_dist(px, py, pz, b):
    dx = max(max(b[0] - px, px - b[3]), 0.0)
    dy = max(max(b[1] - py, py - b[4]), 0.0)
    dz = max(max(b[2] - pz, pz - b[5]), 0.0)
    return math.sqrt(dx * dx + dy * dy + dz * dz)


@njit
def nearest(px, py, pz, node_box, node_idx, kinds, params, stack):
    """Nearest shape to a point. Returns (dist, shape_index)."""
    best = INF
    best_i = -1
    sp = 0
    stack[0] = 0; sp = 1
    while sp > 0:
        sp -= 1
        ni = stack[sp]
        b = node_box[ni]
        if _box_dist(px, py, pz, b) > best:
            continue
        li = node_idx[ni, 0]; ri = node_idx[ni, 1]
        st = node_idx[ni, 2]; cnt = node_idx[ni, 3]
        if cnt >= 0:
            for j in range(st, st + cnt):
                d = sd_shape(j, px, py, pz, kinds, params)
                if d < best:
                    best = d; best_i = j
        else:
            # visit the nearer child first (pushed last)
            dl = _box_dist(px, py, pz, node_box[li])
            dr = _box_dist(px, py, pz, node_box[ri])
            if sp < 124:
                if dl < dr:
                    stack[sp] = ri; sp += 1
                    stack[sp] = li; sp += 1
                else:
                    stack[sp] = li; sp += 1
                    stack[sp] = ri; sp += 1
    return best, best_i


@njit
def march(ox, oy, oz, dx, dy, dz, max_t,
          node_box, node_idx, kinds, params, ground_z,
          hit, stack):
    """Sphere-trace a ray.  hit = [t, shape_idx, nx, ny, nz, px, py, pz]; hit[0] < 0 on miss,
    hit[1] == -2 for the ground plane."""
    # ground plane distance along the ray
    tg = INF
    if dz < -1e-9:
        tg = (ground_z - oz) / dz
        if tg < 0.0:
            tg = INF
    t = 0.0
    hit_i = -1
    hit_t = -1.0
    for _step in range(300):
        if t >= max_t:
            break
        px = ox + dx * t; py = oy + dy * t; pz = oz + dz * t
        best, bi = nearest(px, py, pz, node_box, node_idx, kinds, params, stack)
        if bi >= 0 and best < 0.02:
            hit_i = bi; hit_t = t
            break
        adv = best * 0.85
        if adv < 0.02:
            adv = 0.02
        if t + adv >= tg:
            # ground is reached before the next sample
            px = ox + dx * tg; py = oy + dy * tg
            hit[0] = tg; hit[1] = -2
            hit[2] = 0.0; hit[3] = 0.0; hit[4] = 1.0
            hit[5] = px; hit[6] = py; hit[7] = ground_z
            return
        t += adv
        if best > max_t - t and bi < 0:
            break
    if hit_i < 0:
        if tg < max_t:
            px = ox + dx * tg; py = oy + dy * tg
            hit[0] = tg; hit[1] = -2
            hit[2] = 0.0; hit[3] = 0.0; hit[4] = 1.0
            hit[5] = px; hit[6] = py; hit[7] = ground_z
            return
        hit[0] = -1.0
        return
    px = ox + dx * hit_t; py = oy + dy * hit_t; pz = oz + dz * hit_t
    e = 0.03
    nx = (sd_shape(hit_i, px + e, py, pz, kinds, params) - sd_shape(hit_i, px - e, py, pz, kinds, params)) / (2 * e)
    ny = (sd_shape(hit_i, px, py + e, pz, kinds, params) - sd_shape(hit_i, px, py - e, pz, kinds, params)) / (2 * e)
    nz = (sd_shape(hit_i, px, py, pz + e, kinds, params) - sd_shape(hit_i, px, py, pz - e, kinds, params)) / (2 * e)
    nl = math.sqrt(nx * nx + ny * ny + nz * nz)
    if nl < 1e-9:
        nx, ny, nz = 0.0, 0.0, 1.0
    else:
        nx /= nl; ny /= nl; nz /= nl
    hit[0] = hit_t; hit[1] = hit_i
    hit[2] = nx; hit[3] = ny; hit[4] = nz
    hit[5] = px; hit[6] = py; hit[7] = pz
