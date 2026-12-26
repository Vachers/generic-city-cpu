"""Film look: exposure, bloom, ACES filmic tone map, vignette, grain."""

import numpy as np
from scipy.ndimage import gaussian_filter


def _aces(x):
    # Narkowicz ACES fit
    a = 2.51; b = 0.03; c = 2.43; d = 0.59; e = 0.14
    return np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)


def bloom(img, threshold=1.0, strength=0.35, radius=6.0):
    bright = np.maximum(img - threshold, 0.0)
    out = img.copy()
    for k, sig in enumerate((radius * 0.5, radius, radius * 2.0)):
        if sig <= 0:
            continue
        bl = np.stack([gaussian_filter(bright[..., c], sigma=sig, mode="nearest") for c in range(3)], -1)
        out += bl * strength * (0.5, 0.3, 0.2)[k]
    return out


def tonemap(img, exposure=1.0, gain=(1.0, 1.0, 1.0), saturation=1.0, contrast=1.0, bloom_k=0.35):
    x = img * exposure
    if bloom_k > 0:
        x = bloom(x, threshold=0.9, strength=bloom_k)
    x = x * np.array(gain, np.float64)
    # saturation before curve
    if saturation != 1.0:
        l = (0.2126 * x[..., 0:1] + 0.7152 * x[..., 1:2] + 0.0722 * x[..., 2:3])
        x = np.maximum(l + (x - l) * saturation, 0.0)
    x = _aces(x * 1.0)
    if contrast != 1.0:
        x = np.clip((x - 0.5) * contrast + 0.5, 0.0, 1.0)
    x = np.clip(x, 0.0, 1.0) ** (1.0 / 2.2)
    return x


def rain_streaks(img, seed=0, amount=1.0):
    """Falling rain: short, slightly slanted translucent streaks over the frame."""
    h, w, _ = img.shape
    rng = np.random.default_rng(seed * 7 + 13)
    n = int(h * w * 0.0011 * amount)
    ov = np.zeros((h, w), np.float64)
    ys = rng.integers(0, h, n); xs = rng.integers(0, w, n)
    ln = rng.integers(max(4, h // 90), max(6, h // 28), n)
    br = rng.uniform(0.05, 0.22, n)
    for i in range(n):
        y0 = ys[i]; x0 = xs[i]; L = ln[i]; b = br[i]
        for k in range(L):
            yy = y0 - k; xx = x0 - k // 3
            if 0 <= yy < h and 0 <= xx < w:
                ov[yy, xx] += b * (1.0 - k / L)
    ov = gaussian_filter(ov, sigma=(0.7, 0.7))
    return np.clip(img + ov[..., None] * 0.9, 0.0, 1.0)


def finish(img, seed=0, exposure=1.0, gain=(1.0, 1.0, 1.0), saturation=1.0, contrast=1.0,
           bloom_k=0.35, vignette=0.28, grain=0.02, rain=0.0):
    x = tonemap(img.astype(np.float64), exposure, gain, saturation, contrast, bloom_k)
    h, w, _ = x.shape
    if rain > 0:
        x = rain_streaks(x, seed, rain)
    if vignette > 0:
        yy, xx = np.mgrid[0:h, 0:w]
        r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) / 1.4142
        v = 1.0 - vignette * r ** 2.2
        x *= v[..., None]
    if grain > 0:
        rng = np.random.default_rng(seed)
        n = rng.normal(0.0, grain, (h, w, 1))
        x = np.clip(x + n * (0.35 + 0.65 * (1.0 - x)), 0.0, 1.0)
    return np.clip(x * 255.0 + 0.5, 0, 255).astype(np.uint8)
