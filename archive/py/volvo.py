"""volvo.py: the car as film asset. parts() -> named groups in car space with finish; wheels apart. Preview: volvo.py out.mset"""

import sys
import numpy as np, auto
from mset import *

AX, TR, RW = 1.38, 0.752, 0.311  # axles at z=+-AX, wheel centre x=+-TR, wheel radius
PAINT = [54, 53, 12, 108]
DROP = {
    36,
    37,
    38,
    31,
    32,
    27,
    2,
    8,
    9,
    67,
    68,
    69,
    70,
    71,
    16,
    15,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    34,
    35,
    39,
    50,
    51,
    52,
    73,
    74,
    75,
    77,
    78,
    79,
    80,
    86,
    87,
    90,
    91,
    92,
    93,
    94,
    95,
    99,
    100,
    101,
    102,
    103,
    104,
    105,
    14,
    0,
    1,
    33,
}
WHEEL = [40, 41, 42, 43, 44, 45, 46, 47, 66, 97, 98]
FIN = dict(
    paint=dict(a=lin([0.50, 0.045, 0.050]), r=0.38, cc=1.0, cr=0.035, cior=1.5),
    plastic=dict(a=lin([0.17, 0.17, 0.175]), r=0.52),
    black=dict(a=lin([0.07, 0.07, 0.075]), r=0.45),
    rubber=dict(a=[0.0068, 0.0068, 0.0072], r=0.78),
    chrome=dict(a=[0.80, 0.80, 0.79], m=1.0, r=0.09),
    alloy=dict(a=[0.62, 0.62, 0.61], m=1.0, r=0.26),
    steel=dict(a=[0.35, 0.34, 0.33], m=1.0, r=0.45),
    under=dict(a=lin([0.12, 0.11, 0.10]), r=0.85),
    cloth=dict(a=lin([0.20, 0.19, 0.18]), r=0.9),
    trim=dict(a=lin([0.30, 0.28, 0.26]), r=0.75),
    glass=dict(a=[1, 1, 1], r=0.02, ior=1.5, tr=1.0, thin=0.004, sa=[9.0, 6.0, 7.0]),
    lens=dict(a=[1, 1, 1], r=0.03, ior=1.5, tr=1.0, thin=0.004),
    amber=dict(a=lin([1.0, 0.36, 0.02]), r=0.10, cc=1.0, cr=0.04),
    red=dict(
        a=lin([0.40, 0.0, 0.010]), r=0.12, cc=1.0, cr=0.04, e=[0.80, 0.0125, 0.0080]
    ),  # times the lens picture: two bulbs behind ribbed plastic
    white=dict(a=[0.75, 0.75, 0.73], r=0.12, cc=1.0, cr=0.04),
    logo=dict(a=[0.6, 0.6, 0.6], m=1.0, r=0.2),
    plate=dict(a=lin([0.98, 0.74, 0.05]), r=0.35, cc=0.6, cr=0.1),
)
SORT = {
    12: "paint",
    54: "paint",
    53: "paint",
    108: "paint",
    106: "plastic",
    107: "black",
    61: "plastic",
    62: "plastic",
    85: "glass",
    10: "black",
    11: "black",
    3: "red",
    4: "amber",
    5: "white",
    6: "white",
    59: "lens",
    96: "chrome",
    63: "black",
    64: "black",
    7: "black",
    26: "chrome",
    13: "logo",
    65: "trim",
    48: "under",
    49: "alloy",
    60: "black",
    28: "cloth",
    29: "cloth",
    30: "cloth",
    82: "black",
    83: "black",
    84: "black",
    81: "black",
    88: "black",
    89: "black",
    72: "under",
    76: "steel",
    55: "steel",
    56: "steel",
    57: "steel",
    58: "steel",
}


def car(q):
    return np.stack(
        [-(q[:, 0] * 1.72787 + 0.05), q[:, 1] * 1.72787 - 0.2, -(q[:, 2] * 1.72787 - 0.15)], 1
    )


def lens_uv(p):
    """rear lamps: u from the middle outwards and round the corner, v from the top down (undeformed car space)"""
    return np.stack(
        [
            (np.abs(p[:, 0]) - 0.388 + np.clip(p[:, 2] + 2.392, 0, 0.12)) / 0.56,
            (0.765 - p[:, 1]) / 0.18,
        ],
        1,
    )


def lens_maps(W=896, H=288):
    """rear lamp glass: what the bulbs light up, and the moulded prisms -> (glow, tint) as sRGB pictures, BGR"""
    u, v = np.meshgrid((np.arange(W) + 0.5) / W, (np.arange(H) + 0.5) / H)
    g = lambda a, b, x, y: np.exp(-(((u - a) / x) ** 2) - ((v - b) / y) ** 2)
    rib = (0.34 + 0.66 * np.abs(np.cos(np.pi * u * 34)) ** 0.8) * (
        0.45 + 0.55 * np.abs(np.cos(np.pi * v * 11)) ** 0.8
    )
    glow = np.clip(
        (
            0.055
            + 1.0 * g(0.60, 0.74, 0.13, 0.20)
            + 0.20 * g(0.52, 0.74, 0.40, 0.26)
            + 0.60 * g(0.20, 0.27, 0.11, 0.18)
            + 0.10 * g(0.18, 0.74, 0.16, 0.2)
        )
        * rib,
        0,
        1,
    )
    edge = np.minimum(1, np.minimum(np.abs(v - 0.47) / 0.02, 1))
    glow = glow * edge
    s = lambda x: np.clip(
        np.where(x <= 0.0031308, x * 12.92, 1.055 * np.maximum(x, 1e-6) ** (1 / 2.4) - 0.055) * 255
        + 0.5,
        0,
        255,
    ).astype("u1")
    return np.repeat(s(glow)[..., None], 3, 2), np.repeat(s(0.30 + 0.70 * rib)[..., None], 3, 2)


def smooth(p, tri, deg=32):
    """weld by place, split at creases: smooth normals per corner -> new vertex list"""
    k = np.round(p * 2e4).astype("i8")
    _, first, inv = np.unique(k, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    t = inv[tri]
    q = p[first]
    n = np.cross(q[t[:, 1]] - q[t[:, 0]], q[t[:, 2]] - q[t[:, 0]])
    a = np.linalg.norm(n, axis=1)
    ok = a > 1e-12
    t, n, a, tri = t[ok], n[ok], a[ok], tri[ok]
    u = n / a[:, None]
    c = np.cos(np.radians(deg))
    corner = t.ravel()
    fac = np.repeat(np.arange(len(t)), 3)
    o = np.argsort(corner, kind="stable")
    cs, fs = corner[o], fac[o]
    st = np.r_[0, np.nonzero(np.diff(cs))[0] + 1, len(cs)]
    N = np.zeros((len(corner), 3))
    for i in range(len(st) - 1):
        s = slice(st[i], st[i + 1])
        f = fs[s]
        U = u[f]
        W = (U @ U.T > c) * a[f][None]
        N[o[s]] = W @ U
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    key = np.concatenate([corner[:, None], np.round(N * 200).astype("i8")], 1)
    _, f2, i2 = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return q[corner[f2]], N[f2], i2.ravel().reshape(-1, 3), tri.ravel()[f2]


def pn(p, n, t, k=4):
    """curved triangles from the normals (PN): a pipe of ten sides becomes round; at a crease both sides follow the rounder one"""
    _, w = np.unique(np.round(p * 2e4).astype("i8"), axis=0, return_inverse=True)
    w = w.ravel()
    P, N_ = p[t], n[t]
    m = len(t)
    C = np.zeros((m, 3, 2, 3))  # per edge i->i+1 two control points
    for i in range(3):
        j = (i + 1) % 3
        d = P[:, j] - P[:, i]
        C[:, i, 0] = P[:, i] + d / 3 - ((d * N_[:, i]).sum(1) / 3)[:, None] * N_[:, i]
        C[:, i, 1] = P[:, j] - d / 3 + ((d * N_[:, j]).sum(1) / 3)[:, None] * N_[:, j]
    a = w[t]
    b = np.roll(a, -1, 1)
    flip = a > b
    key = np.stack([np.minimum(a, b), np.maximum(a, b)], -1).reshape(-1, 2)
    _, e = np.unique(key, axis=0, return_inverse=True)
    e = e.ravel()
    D = C.reshape(-1, 2, 3).copy()
    fl = flip.ravel()
    D[fl] = D[fl][:, ::-1]
    S = P.reshape(-1, 3)
    E_ = np.roll(P, -1, 1).reshape(-1, 3)
    dev = np.linalg.norm(D.sum(1) - S - E_, axis=1)
    o = np.lexsort((dev, e))
    last = np.r_[np.nonzero(np.diff(e[o]))[0], len(o) - 1]
    best = o[last]
    D = D[best][e]
    D[fl] = D[fl][:, ::-1]
    C = D.reshape(m, 3, 2, 3)
    V = P.mean(1)
    E = C.reshape(m, 6, 3).mean(1)
    M = E + (E - V) / 2
    U = [(i / k, j / k) for i in range(k + 1) for j in range(k + 1 - i)]
    ix = {
        (i, j): q for q, (i, j) in enumerate((i, j) for i in range(k + 1) for j in range(k + 1 - i))
    }
    out = []
    no = []
    for v, w_ in U:
        u = 1 - v - w_
        out.append(
            P[:, 0] * u**3
            + P[:, 1] * v**3
            + P[:, 2] * w_**3
            + 3
            * (
                C[:, 0, 0] * u * u * v
                + C[:, 0, 1] * u * v * v
                + C[:, 1, 0] * v * v * w_
                + C[:, 1, 1] * v * w_ * w_
                + C[:, 2, 0] * w_ * w_ * u
                + C[:, 2, 1] * w_ * u * u
            )
            + 6 * M * u * v * w_
        )
        q = N_[:, 0] * u + N_[:, 1] * v + N_[:, 2] * w_
        no.append(q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12))
    T_ = [(ix[i, j], ix[i + 1, j], ix[i, j + 1]) for i in range(k) for j in range(k - i)] + [
        (ix[i + 1, j], ix[i + 1, j + 1], ix[i, j + 1]) for i in range(k) for j in range(k - i - 1)
    ]
    c = len(U)
    return (
        np.stack(out, 1).reshape(-1, 3),
        np.stack(no, 1).reshape(-1, 3),
        (np.array(T_)[None] + c * np.arange(m)[:, None, None]).reshape(-1, 3),
    )


def parts():
    """-> body: [(name,finish,p,n,tri)], wheels: {0..3: [(finish,p rel. hub,n,tri)]} order FL FR RL RR"""
    g, L = auto.load()
    body = []
    wheels = {k: [] for k in range(4)}
    for k, q in enumerate(L):
        if k in DROP:
            continue
        p = car(q["p"])
        p, n, t, _ = smooth(p, q["tri"])
        if k == 76:  # the exhaust, close to the camera in s03 and seen from below in s10 and v6
            p, n, t = pn(*smooth(car(q["p"]), q["tri"], 50)[:3])
        if k in WHEEL:
            c = p[t].mean(1)
            w = (c[:, 2] < 0) * 2 + (c[:, 0] < 0) * 1
            f = "rubber" if k < 48 else "alloy"
            for j in range(4):
                s = t[w == j]
                if not len(s):
                    continue
                v, i = np.unique(s, return_inverse=True)
                hub = np.array([TR * (1 if j % 2 == 0 else -1), RW, AX * (1 if j < 2 else -1)])
                wheels[j].append((f, p[v] - hub, n[v], i.reshape(-1, 3)))
        else:
            body.append((k, SORT.get(k, "plastic"), p, n, t))
    return body, wheels


if __name__ == "__main__":
    S = Set()
    B, W = parts()
    M = {k: S.mat(**v) for k, v in FIN.items()}
    for k, f, p, n, t in B:
        S.put(S.mesh(p, n, None, t), M[f])
    for j in W:
        hub = [TR * (1 if j % 2 == 0 else -1), RW, AX * (1 if j < 2 else -1)]
        for f, p, n, t in W[j]:
            S.put(S.mesh(p, n, None, t), M[f], [1, 0, 0, 0, 1, 0, 0, 0, 1, *hub])
    q = np.array([[-40, 0, -40], [40, 0, -40], [40, 0, 40], [-40, 0, 40.0]])
    S.put(
        S.mesh(q, np.tile([0, 1, 0], (4, 1)), None, [[0, 2, 1], [0, 3, 2]]),
        S.mat(a=[0.12, 0.11, 0.10], r=0.3),
    )
    A = np.vstack([p for _, _, p, _, _ in B])
    print("car box", A.min(0).round(2), A.max(0).round(2))
    S.save(sys.argv[1])
