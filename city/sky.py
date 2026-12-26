"""Sky moods as flat arrays consumed by render.sky_rgb.

Layout (24 floats):
 0..2 horizon rgb, 3..5 zenith rgb, 6..8 sun direction, 9..11 sun colour (glow + disc),
 12 sunpow, 13 bandpow, 14 stars, 15..17 moon direction, 18..20 moon colour, 21 moonpow,
 22 cloudiness, 23 unused.
"""

import math
import numpy as np


def _norm(v):
    l = math.sqrt(sum(x * x for x in v))
    return [x / l for x in v]


_MOODS = {
    # burning evening sky behind the skyline (linear RGB, calibrated for ACES @ exposure ~1)
    "dusk": dict(
        horizon=(0.26, 0.085, 0.038), zenith=(0.020, 0.022, 0.055),
        sun=_norm((0.22, 0.92, 0.10)), suncol=(0.60, 0.24, 0.09),
        sunpow=3.2, bandpow=4.5, stars=0.0,
        moon=(0.0, 0.0, -1.0), mooncol=(0.0, 0.0, 0.0), moonpow=0.0, cloud=0.42),
    # violet afterglow
    "violet": dict(
        horizon=(0.085, 0.040, 0.10), zenith=(0.008, 0.010, 0.030),
        sun=_norm((-0.35, 0.9, 0.05)), suncol=(0.25, 0.10, 0.14),
        sunpow=2.6, bandpow=6.0, stars=0.12,
        moon=(0.0, 0.0, -1.0), mooncol=(0.0, 0.0, 0.0), moonpow=0.0, cloud=0.35),
    # clear night: moon and stars, city light does the rest
    "night": dict(
        horizon=(0.050, 0.056, 0.080), zenith=(0.004, 0.006, 0.016),
        sun=_norm((0.28, 0.80, 0.42)), suncol=(0.070, 0.090, 0.145),
        sunpow=3.0, bandpow=7.0, stars=1.0,
        moon=_norm((0.28, 0.80, 0.36)), mooncol=(0.55, 0.62, 0.80), moonpow=1.6, cloud=0.12),
    "night_rain": dict(
        horizon=(0.045, 0.050, 0.062), zenith=(0.008, 0.010, 0.018),
        sun=_norm((0.1, 0.9, 0.3)), suncol=(0.012, 0.015, 0.024),
        sunpow=2.0, bandpow=5.0, stars=0.0,
        moon=(0.0, 0.0, -1.0), mooncol=(0.0, 0.0, 0.0), moonpow=0.0, cloud=0.9),
    # pale gold morning, mist in the valley
    "morning": dict(
        horizon=(0.55, 0.40, 0.26), zenith=(0.10, 0.18, 0.34),
        sun=_norm((0.52, 0.62, 0.26)), suncol=(0.90, 0.58, 0.34),
        sunpow=4.0, bandpow=5.5, stars=0.0,
        moon=(0.0, 0.0, -1.0), mooncol=(0.0, 0.0, 0.0), moonpow=0.0, cloud=0.55),
}


def mood(name):
    m = _MOODS[name]
    a = np.zeros(24, np.float64)
    a[0:3] = m["horizon"]; a[3:6] = m["zenith"]
    a[6:9] = m["sun"]; a[9:12] = m["suncol"]
    a[12] = m["sunpow"]; a[13] = m["bandpow"]; a[14] = m["stars"]
    a[15:18] = m["moon"]; a[18:21] = m["mooncol"]; a[21] = m["moonpow"]; a[22] = m["cloud"]
    return a


def names():
    return list(_MOODS.keys())
