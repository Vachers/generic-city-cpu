"""CPU renderer: sphere-traced SDF scene, direct sun + sky ambient + sampled lantern lights,
emissive windows, wet-ground reflections and distance fog.  Pure numpy + numba, no GPU.

Conventions: z up, colours linear RGB, camera rows top to bottom.
"""

import math
import numpy as np
from numba import njit, prange

from . import raycast
from .materials import (MAT_RGB, MAT_ROUGH, MAT_KIND, MAT_EMIT,
                        M_GROUND, M_WALL_A, M_WALL_B, M_WALL_C, M_WALL_D, M_WINDOW,
                        M_LAMP, M_BEACON, M_STONE, M_MARBLE, M_DOME, M_WATER, M_MOUNTAIN)

INF = 1e30


@njit(inline="always")
def _hash(a, b, c):
    h = math.sin(a * 127.1 + b * 311.7 + c * 74.7) * 43758.5453123
    return h - math.floor(h)


@njit(inline="always")
def _rnd(s):
    s = s ^ (s << np.uint64(13))
    s = s ^ (s >> np.uint64(7))
    s = s ^ (s << np.uint64(17))
    u = np.float64(s >> np.uint64(11)) * (1.0 / 9007199254740992.0)
    return s, u


@njit(inline="always")
def sky_rgb(dx, dy, dz, sky):
    """sky[24]: horizon rgb, zenith rgb, sun dir, sun col, sunpow, bandpow, stars,
    moon dir, moon col, moonpow, cloudiness."""
    t = 1.0 - abs(dz)
    if t < 0.0: t = 0.0
    band = t ** sky[13]
    up = dz if dz > 0.0 else 0.0
    zt = (up ** 0.5) * (1.0 - band)
    r = sky[0] * band + sky[3] * zt
    g = sky[1] * band + sky[4] * zt
    b = sky[2] * band + sky[5] * zt
    if dz < 0.0:
        k = (-dz) ** 0.7
        r = r * (1.0 - 0.75 * k) + 0.012 * k
        g = g * (1.0 - 0.75 * k) + 0.012 * k
        b = b * (1.0 - 0.75 * k) + 0.014 * k
    sd = dx * sky[6] + dy * sky[7] + dz * sky[8]
    if sd > 0.0:
        s = sd ** sky[12]
        r += sky[9] * s; g += sky[10] * s; b += sky[11] * s
        if sd > 0.9993:
            r += sky[9] * 8.0; g += sky[10] * 8.0; b += sky[11] * 8.0
    md = dx * sky[15] + dy * sky[16] + dz * sky[17]
    if md > 0.9990 and sky[21] > 0.0:
        r += sky[18] * sky[21]; g += sky[19] * sky[21]; b += sky[20] * sky[21]
    elif md > 0.9 and sky[21] > 0.0:
        m = md ** 40.0 * 0.12
        r += sky[18] * m; g += sky[19] * m; b += sky[20] * m
    # stars
    if sky[14] > 0.0 and dz > -0.05:
        sx = math.floor(math.atan2(dy, dx) * 300.0)
        sy = math.floor(math.asin(max(-1.0, min(1.0, dz))) * 300.0)
        h = _hash(sx, sy, 1.0)
        if h > 0.996:
            st = (h - 0.996) * 50.0 * sky[14] * min(1.0, dz * 4.0 + 0.25)
            r += st * 0.85; g += st * 0.9; b += st
    # thin cloud band near the horizon
    cl = sky[22]
    if cl > 0.0 and dz > 0.0:
        a = math.atan2(dy, dx)
        n = _hash(math.floor(a * 9.0 + 0.5 * math.sin(dz * 9.0)), math.floor(dz * 22.0), 5.0)
        n2 = _hash(math.floor(a * 23.0), math.floor(dz * 60.0), 3.0)
        m = (n * 0.7 + n2 * 0.3)
        m = max(0.0, m - 0.55) * 2.2 * cl * (1.0 - dz) ** 2.0
        r += m * (sky[0] + 0.05); g += m * (sky[1] + 0.04); b += m * (sky[2] + 0.05)
    return r, g, b


@njit(inline="always")
def _emit_power(mat):
    return MAT_EMIT[mat]


@njit(inline="always")
def _hemi(nx, ny, nz, s):
    """cosine-weighted hemisphere direction around n"""
    s, u1 = _rnd(s)
    s, u2 = _rnd(s)
    phi = 6.283185307179586 * u1
    ct = math.sqrt(u2)
    st = math.sqrt(1.0 - u2)
    # basis
    if abs(nz) < 0.99:
        ax = 0.0; ay = 0.0; az = 1.0
    else:
        ax = 1.0; ay = 0.0; az = 0.0
    # tangent = normalize(cross(a, n))
    tx = ay * nz - az * ny; ty = az * nx - ax * nz; tz = ax * ny - ay * nx
    tl = math.sqrt(tx * tx + ty * ty + tz * tz)
    tx /= tl; ty /= tl; tz /= tl
    bx = ny * tz - nz * ty; by = nz * tx - nx * tz; bz = nx * ty - ny * tx
    dx = tx * (st * math.cos(phi)) + bx * (st * math.sin(phi)) + nx * ct
    dy = ty * (st * math.cos(phi)) + by * (st * math.sin(phi)) + ny * ct
    dz = tz * (st * math.cos(phi)) + bz * (st * math.sin(phi)) + nz * ct
    return dx, dy, dz, s


@njit(fastmath=True)
def _row(py, W, H, spp, cam, node_box, node_idx, kinds, mats, params, ground_z,
         sky, sun_power, lights, light_cum, light_tot, win, env, out):
    """Render one image.

    cam  [13]: ox,oy,oz, fx,fy,fz, rx,ry,rz, ux,uy,uz, tan_half_fov
    win  [6]: lit_prob, r, g, b, power, tower_density
    env  [8]: wet(0..1), rain, fog_density, fog_r, fog_g, fog_b, ambient_k, exposure_unused
    out (H, W, 3) float32 linear radiance
    """
    ox = cam[0]; oy = cam[1]; oz = cam[2]
    fx = cam[3]; fy = cam[4]; fz = cam[5]
    rx = cam[6]; ry = cam[7]; rz = cam[8]
    ux = cam[9]; uy = cam[10]; uz = cam[11]
    th = cam[12]
    aspect = W / H
    lit_prob = win[0]; wr = win[1]; wg = win[2]; wb = win[3]; wpow = win[4]; td = win[5]
    wet = env[0]; rain = env[1]; fog = env[2]; fr = env[3]; fg = env[4]; fb = env[5]; ambk = env[6]
    nlights = lights.shape[0]

    stack = np.empty(128, np.int64)
    hit = np.empty(8, np.float64)
    hit2 = np.empty(8, np.float64)
    for px in range(W):
        s = np.uint64(px * 7919 + py * 104729 + 17) * np.uint64(2685821657736338717)
        if s == np.uint64(0): s = np.uint64(88172645463325252)
        accr = 0.0; accg = 0.0; accb = 0.0
        for _s in range(spp):
            s, jx = _rnd(s); s, jy = _rnd(s)
            u = (px + jx) / W * 2.0 - 1.0
            v = 1.0 - (py + jy) / H * 2.0
            dx = fx + rx * (u * th * aspect) + ux * (v * th)
            dy = fy + ry * (u * th * aspect) + uy * (v * th)
            dz = fz + rz * (u * th * aspect) + uz * (v * th)
            dl = math.sqrt(dx * dx + dy * dy + dz * dz)
            dx /= dl; dy /= dl; dz /= dl
            raycast.raycast(ox, oy, oz, dx, dy, dz, 4000.0, node_box, node_idx, kinds, params, ground_z, hit, stack)
            if hit[0] < 0.0:
                r, g, b = sky_rgb(dx, dy, dz, sky)
                if rain > 0.0:
                    k = 0.62 + 0.38 * (1.0 - abs(dz))
                    r *= k; g *= k; b *= k * 1.04
                accr += r; accg += g; accb += b
                continue
            t = hit[0]
            # fog
            fogk = 1.0 - math.exp(-fog * t)
            # material
            is_ground = hit[1] < -1.5
            if is_ground:
                mat = M_GROUND
                nx = 0.0; ny = 0.0; nz = 1.0
                idx = -1
            else:
                idx = int(hit[1])
                mat = mats[idx]
                nx = hit[2]; ny = hit[3]; nz = hit[4]
            hx = hit[5]; hy = hit[6]; hz = hit[7]
            colr = 0.0; colg = 0.0; colb = 0.0
            if _emit_power(mat) > 0.0:
                colr = MAT_RGB[mat, 0] * wpow; colg = MAT_RGB[mat, 1] * wpow; colb = MAT_RGB[mat, 2] * wpow
            else:
                ar = MAT_RGB[mat, 0]; ag = MAT_RGB[mat, 1]; ab = MAT_RGB[mat, 2]
                rough = MAT_ROUGH[mat]
                is_window = 0
                lit = 0
                if not is_ground:
                    hsh = _hash(idx * 0.731, mat * 1.37, 3.1)
                    ar *= 0.78 + 0.5 * hsh; ag *= 0.78 + 0.5 * hsh; ab *= 0.78 + 0.5 * hsh
                    is_wall = (mat >= M_WALL_A and mat <= M_WALL_D) or mat == M_WINDOW
                    if is_wall and kinds[idx] == 0 and abs(nz) < 0.6:
                        q = params[idx]
                        if abs(nx) > abs(ny):
                            wu = hy - q[1]; ax = 1
                        else:
                            wu = hx - q[0]; ax = 0
                        vv0 = hz - q[2]
                        if mat == M_WINDOW:
                            colw = 2.2; flh = 3.5; wlo = 0.30; whi = 0.86; vlo = 0.22; vhi = 0.84
                        else:
                            colw = 3.0; flh = 3.5; wlo = 0.28; whi = 0.72; vlo = 0.30; vhi = 0.78
                        fl = math.floor(vv0 / flh)
                        vv = vv0 - fl * flh
                        col = math.floor(wu / colw)
                        uu = wu - col * colw
                        if vv > vlo * flh and vv < vhi * flh and uu > wlo * colw and uu < whi * colw:
                            is_window = 1
                            hp = _hash(col + idx * 0.17 + ax * 7.0, fl, idx * 0.31)
                            lp = lit_prob
                            if mat == M_WINDOW:
                                lp = lit_prob * (0.55 + 0.6 * _hash(idx * 0.7, fl * 0.3, 1.0))
                            lit = 1 if hp < lp else 0
                            # a few windows are brighter / cooler
                            tint = _hash(col * 1.3 + ax, fl * 2.1, idx * 0.91)
                            if is_window == 1 and lit == 1:
                                k = 0.25 + 0.85 * tint
                                colr = (wr * (0.85 + 0.35 * tint)) * wpow * k
                                colg = (wg * (0.80 + 0.25 * tint)) * wpow * k
                                colb = (wb * (0.70 + 0.2 * tint)) * wpow * k
                            else:
                                ar = 0.012; ag = 0.016; ab = 0.022; rough = 0.08
                if lit == 0:
                    # ---- diffuse lighting ----
                    # sun (or moon) direct
                    sdx = sky[6]; sdy = sky[7]; sdz = sky[8]
                    ndl = nx * sdx + ny * sdy + nz * sdz
                    if ndl > 0.0 and sun_power > 0.0:
                        occ = raycast.occluded(hx + nx * 0.08, hy + ny * 0.08, hz + nz * 0.08, sdx, sdy, sdz, 900.0,
                                  node_box, node_idx, kinds, params, stack)
                        if not occ:
                            colr += ar * sky[9] * ndl * sun_power
                            colg += ag * sky[10] * ndl * sun_power
                            colb += ab * sky[11] * ndl * sun_power
                    # ambient: sky dome as a surround.  Walls see the horizon (at night that is the
                    # city's glow); roofs and the street see more of the zenith.
                    az = nz if nz > 0.0 else 0.0
                    wh = 1.0 - 0.5 * az
                    sr = (sky[0] * wh + sky[3] * (1.0 - wh)) * ambk
                    sg = (sky[1] * wh + sky[4] * (1.0 - wh)) * ambk
                    sb = (sky[2] * wh + sky[5] * (1.0 - wh)) * ambk
                    colr += ar * sr; colg += ag * sg; colb += ab * sb
                    # lanterns: next event estimation
                    if nlights > 0 and light_tot > 0.0:
                        s, u = _rnd(s)
                        target = u * light_tot
                        lo = 0; hi = nlights - 1
                        while lo < hi:
                            mid = (lo + hi) >> 1
                            if light_cum[mid] < target: lo = mid + 1
                            else: hi = mid
                        li = lo
                        lx = lights[li, 0]; ly = lights[li, 1]; lz = lights[li, 2]; lrad = lights[li, 3]
                        # point on sphere
                        s, a1 = _rnd(s); s, a2 = _rnd(s)
                        zz = 2.0 * a1 - 1.0
                        rr = math.sqrt(max(0.0, 1.0 - zz * zz))
                        ph = 6.283185307179586 * a2
                        qx = lx + lrad * math.sin(ph) * rr
                        qy = ly + lrad * math.cos(ph) * rr
                        qz = lz + lrad * zz
                        vx = qx - hx; vy = qy - hy; vz = qz - hz
                        d2 = vx * vx + vy * vy + vz * vz
                        dl2 = math.sqrt(d2)
                        if dl2 > 1e-6:
                            vx /= dl2; vy /= dl2; vz /= dl2
                            ndl2 = nx * vx + ny * vy + nz * vz
                            if ndl2 > 0.0:
                                occ2 = raycast.occluded(hx + nx * 0.08, hy + ny * 0.08, hz + nz * 0.08, vx, vy, vz, dl2 - lrad - 0.2,
                                          node_box, node_idx, kinds, params, stack)
                                if not occ2:
                                    # radiance from sphere: Le * (r^2 / d^2) * cos * pi ... folded into power
                                    gform = ndl2 * (lrad * lrad) / d2 * 3.14159265
                                    wsel = light_tot / lights[li, 7] if lights[li, 7] > 0.0 else 0.0
                                    colr += ar * lights[li, 4] * gform * wsel * env[7]
                                    colg += ag * lights[li, 5] * gform * wsel * env[7]
                                    colb += ab * lights[li, 6] * gform * wsel * env[7]
                # ---- wet ground / water reflection ----
                if (is_ground and wet > 0.0) or mat == M_WATER:
                    s, uu = _rnd(s)
                    f0 = 0.02 + 0.30 * wet
                    if mat == M_WATER:
                        f0 = 0.06 + 0.5 * wet
                    # glancing angle fresnel
                    c = -dz if dz < 0.0 else 0.0
                    fres = f0 + (1.0 - f0) * ((1.0 - c) ** 5)
                    if uu < 0.75:
                        rdx = dx; rdy = dy; rdz = -dz
                        raycast.raycast(hx, hy, hz + 0.02, rdx, rdy, rdz, 1200.0,
                                  node_box, node_idx, kinds, params, ground_z, hit2, stack)
                        if hit2[0] < 0.0:
                            sr, sg, sb = sky_rgb(rdx, rdy, rdz, sky)
                            colr += sr * fres * 0.9; colg += sg * fres * 0.9; colb += sb * fres * 0.9
                        elif hit2[1] >= -1.5:
                            m2 = mats[int(hit2[1])]
                            if _emit_power(m2) > 0.0:
                                colr += MAT_RGB[m2, 0] * wpow * fres * 0.9
                                colg += MAT_RGB[m2, 1] * wpow * fres * 0.9
                                colb += MAT_RGB[m2, 2] * wpow * fres * 0.9
            # end non-emissive
            # fog composite
            if fogk > 0.0:
                colr = colr * (1.0 - fogk) + fr * fogk
                colg = colg * (1.0 - fogk) + fg * fogk
                colb = colb * (1.0 - fogk) + fb * fogk
            accr += colr; accg += colg; accb += colb
        inv = 1.0 / spp
        out[py, px, 0] = accr * inv
        out[py, px, 1] = accg * inv
        out[py, px, 2] = accb * inv


@njit(parallel=True, fastmath=True, cache=True)
def render(W, H, spp, cam, node_box, node_idx, kinds, mats, params, ground_z,
           sky, sun_power, lights, light_cum, light_tot, win, env, out):
    for py in prange(H):
        _row(py, W, H, spp, cam, node_box, node_idx, kinds, mats, params, ground_z,
             sky, sun_power, lights, light_cum, light_tot, win, env, out)
