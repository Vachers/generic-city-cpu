"""The film: shots of the same procedural city.  Every shot is a function of its own time u
(seconds), so any frame can be rendered alone.

A shot: mood name, camera key poses (pos, look), fov (or fov0..fov1), lighting/film look,
and the duration used when the shot is rendered as motion.
"""

import numpy as np

SHOTS = {
    # crimson evening behind the skyline, looking north-east over the roofs
    "S01": dict(
        title="Skyline at dusk", dur=6.0, mood="dusk",
        pos=[(-185.0, -470.0, 60.0), (-150.0, -440.0, 64.0)],
        look=[(60.0, 160.0, 46.0), (55.0, 165.0, 47.0)],
        fov=33.0,
        env=[0.0, 0.0, 0.00080, (0.30, 0.135, 0.085), 0.75],   # wet, rain, fog, fogrgb, ambient
        sun=1.0, lit=0.42, wpow=4.2, lantern=1.6,
        post=dict(exposure=1.00, gain=(1.0, 0.98, 0.97), saturation=1.08, contrast=1.04, bloom_k=0.40)),
    # violet dusk down the river toward the old town and mosque
    "S02": dict(
        title="River at violet dusk", dur=6.5, mood="violet",
        pos=[(300.0, 104.0, 10.0), (255.0, 110.0, 11.0)],
        look=[(30.0, 138.0, 16.0), (20.0, 136.0, 17.0)],
        fov=42.0,
        env=[0.25, 0.0, 0.00070, (0.13, 0.075, 0.13), 0.80],
        sun=1.0, lit=0.46, wpow=4.0, lantern=1.8,
        post=dict(exposure=1.10, gain=(0.98, 0.97, 1.04), saturation=1.08, contrast=1.03, bloom_k=0.42)),
    # night down the boulevard: lanterns, headlights, lit windows in the wet
    "S03": dict(
        title="Boulevard at night", dur=6.5, mood="night",
        pos=[(-105.0, -172.5, 2.1), (-55.0, -171.0, 2.3)],
        look=[(70.0, -167.0, 13.0), (75.0, -167.0, 13.5)],
        fov=50.0,
        env=[0.55, 0.0, 0.00090, (0.020, 0.026, 0.040), 1.00],
        sun=1.0, lit=0.50, wpow=4.2, lantern=2.6,
        post=dict(exposure=1.05, gain=(0.96, 1.0, 1.08), saturation=1.05, contrast=1.06, bloom_k=0.46)),
    # night on the waterfront across the river: reflections, mosque, mountain wall
    "S04": dict(
        title="Waterfront at night", dur=6.5, mood="night",
        pos=[(-40.0, 150.0, 3.2), (-15.0, 150.0, 3.5)],
        look=[(60.0, -60.0, 40.0), (65.0, -60.0, 42.0)],
        fov=42.0,
        env=[0.35, 0.0, 0.00060, (0.018, 0.024, 0.038), 1.25],
        sun=1.0, lit=0.50, wpow=4.2, lantern=2.6,
        post=dict(exposure=1.05, gain=(0.95, 1.0, 1.10), saturation=1.06, contrast=1.05, bloom_k=0.46)),
    # rain on the boulevard: wet cobbles, umbrella-less hurry
    "S05": dict(
        title="Boulevard in the rain", dur=7.0, mood="night_rain",
        pos=[(-60.0, -166.0, 1.9), (-20.0, -164.5, 2.1)],
        look=[(90.0, -170.0, 15.0), (95.0, -170.0, 15.5)],
        fov=50.0,
        env=[0.95, 1.0, 0.00130, (0.030, 0.034, 0.042), 0.80],
        sun=1.0, lit=0.44, wpow=4.0, lantern=3.0,
        post=dict(exposure=1.10, gain=(0.90, 0.98, 1.14), saturation=0.98, contrast=1.08, bloom_k=0.50)),
    # the moon over the river, city mostly asleep
    "S06": dict(
        title="Moon over the river", dur=6.5, mood="night",
        pos=[(-240.0, 102.0, 11.0), (-210.0, 104.0, 12.0)],
        look=[(40.0, 152.0, 52.0), (45.0, 152.0, 53.0)],
        fov=42.0,
        env=[0.30, 0.0, 0.00045, (0.016, 0.022, 0.036), 1.00],
        sun=1.0, lit=0.34, wpow=4.2, lantern=2.4,
        post=dict(exposure=1.05, gain=(0.95, 1.0, 1.10), saturation=1.05, contrast=1.04, bloom_k=0.44)),
    # pale gold morning: Uludag behind, mist still in the streets
    "S07": dict(
        title="Morning over the city", dur=7.0, mood="morning",
        pos=[(150.0, -440.0, 92.0), (120.0, -400.0, 84.0)],
        look=[(40.0, 160.0, 40.0), (40.0, 165.0, 42.0)],
        fov=35.0,
        env=[0.10, 0.0, 0.00050, (0.50, 0.43, 0.37), 0.70],
        sun=1.0, lit=0.04, wpow=2.0, lantern=0.4,
        post=dict(exposure=0.95, gain=(1.02, 1.0, 0.97), saturation=1.08, contrast=1.05, bloom_k=0.28)),
}

ORDER = list(SHOTS.keys())


def _catmull(p0, p1, p2, p3, t):
    t2 = t * t; t3 = t2 * t
    return 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)


def pose(shot, u):
    """Camera (pos, look, fov) at u seconds into shot; slow eased dolly along the key poses."""
    dur = shot["dur"]
    x = float(np.clip(u / dur, 0.0, 1.0))
    x = x * x * (3.0 - 2.0 * x) * 0.6 + x * 0.4
    P = np.array(shot["pos"], float); L = np.array(shot["look"], float)
    if len(P) == 2:
        pos = P[0] + (P[1] - P[0]) * x
        look = L[0] + (L[1] - L[0]) * x
    else:
        n = len(P) - 1
        q = min(x * n, n - 1e-6); i = int(q); t = q - i
        def seg(A):
            a = A[max(i - 1, 0)]; b = A[i]; c = A[i + 1]; d = A[min(i + 2, n)]
            return _catmull(a, b, c, d, t)
        pos = seg(P); look = seg(L)
    return pos, look, float(shot["fov"])


def make_cam(shot, u, aspect):
    pos, look, fov = pose(shot, u)
    f = look - pos
    f = f / np.linalg.norm(f)
    up0 = np.array([0.0, 0.0, 1.0])
    r = np.cross(f, up0)
    r = r / np.linalg.norm(r)
    uu = np.cross(r, f)
    th = float(np.tan(np.radians(fov) * 0.5))
    cam = np.zeros(13, np.float64)
    cam[0:3] = pos
    cam[3:6] = f
    cam[6:9] = r
    cam[9:12] = uu
    cam[12] = th
    return cam


def render_params(shot):
    env = shot["env"]
    env_arr = np.zeros(8, np.float64)
    env_arr[0] = env[0]; env_arr[1] = env[1]; env_arr[2] = env[2]
    env_arr[3] = env[3][0]; env_arr[4] = env[3][1]; env_arr[5] = env[3][2]
    env_arr[6] = env[4]
    env_arr[7] = shot.get("lantern", 1.0)
    win = np.array([shot["lit"], 1.0, 0.66, 0.34, shot["wpow"], 0.0], np.float64)
    return env_arr, win
