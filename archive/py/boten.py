"""boten.py: moored house boats, ships and sloops by hand (the city data has none) -> sets/boten.mset"""

import sys
from shots import *
from mset import Set as S_
import kits, math

S = S_()
yN = float(np.arctan2(T[0], T[2]))  # along the canal
E = np.array([0.6709, 0.7416])
Q = np.array([0.7416, -0.6709])
path = lambda t: np.array([(C0.carpose(t)[1] - W0) @ N, (C0.carpose(t)[1] - W0) @ T])
yE = float(np.arctan2(*(lambda v: (v[0], v[2]))(E[0] * N + E[1] * T)))


def side(t, off):
    p = path(t) + Q * off
    return p[0], p[1]


L = [
    ("ark-1", 21.5, -64.0, yN, 0x3F5A4A),
    ("schip-1", 21.8, 33.0, yN + math.pi, 0x202022),
    ("ark-3", 21.8, 57.0, yN, 0x5A3A2C),
    ("ark-5", 21.6, -84 - 26.0, yN, 0x44506A),
    ("ark-4", 3.0, -66.0, yN + math.pi, 0x6A6454),
    ("bootje-3", 1.75, -51.5, yN, 0x1C244A),
    ("sloep", 1.7, -45.6, yN + math.pi, 0x631B1D),
    ("schip-2", 2.95, 44.0, yN, 0x1B3C24),
    ("bootje-1", 22.9, 28.5, yN, 0x1B3C24),
    ("sloep", 22.9, 11.2, yN + 0.04, 0x1C244A),
    ("sloep", *side(0.55, 4.75), yE, 0x1B3C24),
    ("bootje-1", *side(0.18, 4.95), yE + math.pi, 0x631B1D),
    ("bootje-4", *side(-0.35, 5.2), yE, 0x202022),
    ("schip-3", *side(-1.35, 6.6), yE, 0x1C244A),
    ("bootje-6", *side(0.95, 13.3), yE + math.pi, 0x1C244A),
    ("bootje-2", *side(0.45, 13.8), yE, 0x202022),
    ("sloep", *side(-0.05, 14.1), yE + math.pi, 0x44321E),
    ("ark-2", *side(-1.1, 14.2), yE, 0x4A5A6A),
]
g = np.random.default_rng(4)
for k, n, t, yaw, c in L:
    d = math.hypot(n, t)
    lod = 0 if d < 62 else 1
    p = w(n, WATER, t)
    kits.add(
        S,
        k,
        p[0],
        p[1] - 0.01,
        p[2],
        yaw + g.normal(0, 0.012),
        1.0,
        c,
        min(lod, len(kits.kit_(k)[1]["lods"]) - 1),
        1,
    )
S.save(sys.argv[1] if len(sys.argv) > 1 else ROOT + "sets/boten.mset")
