"""watervlak.py out.mset : calm canal, one plane with a tiling ripple normal (for scouting)"""

import sys
from crash import *
from mset import Set
import numpy as np


def ripples(S=1024, size=6.0, seed=4, lo=0.05, hi=1.2, slope=0.035, wind=(1.0, 0.25), spread=2):
    """periodic patch of short waves -> slopes x,y with the given rms"""
    r = np.random.default_rng(seed)
    k = np.fft.fftfreq(S, size / S)
    KX, KY = np.meshgrid(k, k)
    K = np.hypot(KX, KY)
    w = np.zeros_like(K)
    m = (K > 1 / hi) & (K < 1 / lo)
    d = np.abs((KX * wind[0] + KY * wind[1]) / np.maximum(K, 1e-9) / np.hypot(*wind))
    w[m] = (K[m] ** -2.6) * np.exp(-((lo * K[m] / 1.6) ** 2)) * (0.25 + 0.75 * d[m] ** spread)
    H = w * (r.normal(size=K.shape) + 1j * r.normal(size=K.shape))
    gx = np.fft.ifft2(1j * 2 * np.pi * KX * H).real
    gy = np.fft.ifft2(1j * 2 * np.pi * KY * H).real
    q = np.sqrt((gx**2 + gy**2).mean())
    return gx / q * slope, gy / q * slope


def quads(hole=None):
    """the canal as one plane, with a rectangular hole (n0,n1,t0,t1) where simulated water lies"""
    W = E0 + O
    n0, n1, t0, t1 = -140.0, 60.0, -300.0, 200.0
    R = [(n0, n1, t0, t1)]
    if hole is not None:
        a, b, c, d = hole
        R = [(n0, a, t0, t1), (b, n1, t0, t1), (a, b, t0, c), (a, b, d, t1)]
    P = []
    U = []
    Tt = []
    for a, b, c, d in R:
        o = len(P)
        q = [(a, c), (b, c), (b, d), (a, d)]
        P += [W + n * N + t * T + UP * WATER for n, t in q]
        U += [(n / 6.0, t / 6.0) for n, t in q]
        f = np.cross(P[o + 1] - P[o], P[o + 2] - P[o])
        Tt += (
            [[o, o + 1, o + 2], [o, o + 2, o + 3]]
            if f[1] > 0
            else [[o, o + 2, o + 1], [o, o + 3, o + 2]]
        )
    return np.array(P), np.tile(UP, (len(P), 1)), np.array(U), np.array(Tt)


def plane(S, hole=None, slope=0.035):
    import rimpel

    S.put(
        S.mesh(*quads(hole)),
        S.mat(
            a=[0.010, 0.013, 0.009],
            r=0.0,
            bior=1.333,
            tn=S.image(rimpel.picture(), key="rimpel"),
            **rimpel.mat(slope),
        ),
    )


GAT = (0.30, 17.55, -3.05, 18.05)  # the water run's box, with some overlap
if __name__ == "__main__":
    k = dict(x.split("=") for x in sys.argv[2:])
    S = Set()
    plane(S, GAT if k.get("gat") == "1" else None, float(k.get("slope", ".035")))
    S.save(sys.argv[1])
