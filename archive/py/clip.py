"""clip.py: moving things for the film player. A Clip is a Set with a record list per frame; poses are 3x3 + origin at
shutter open and close. World metres."""

import sys
from crash import *
from mset import Set, lin
import mset, volvo, deuk, kits

W0 = E0 + O
AFF, TURN, STILL, LAMP, MIST = 1, 3, 0, 8, 9


class Clip(Set):
    def __init__(s, n):
        super().__init__()
        s.fr = [[] for _ in range(n)]

    def rec(s, f, mesh, mat, A, B=None, kind=None, group=1):
        """A,B: (R 3x3 columns, origin)"""
        a = np.concatenate([np.asarray(A[0]).T.ravel(), A[1]])
        b = a if B is None else np.concatenate([np.asarray(B[0]).T.ravel(), B[1]])
        s.fr[f].append(
            (
                mesh,
                mat,
                (STILL if B is None or np.abs(a - b).max() < 1e-7 else TURN)
                if kind is None
                else kind,
                group,
                a,
                b,
            )
        )

    def lamp(s, f, pos, dir_, radiance, size, inner, outer, haze=1.0):
        s.fr[f].append(
            (
                0,
                0,
                LAMP,
                1,
                np.concatenate([radiance, [size, inner, outer], dir_, pos]),
                np.r_[1.0 - haze, np.zeros(11)],
            )
        )

    def mist(s, f, pos, radii, ext, source, travel=(0, 0, 0), roll=0.0, folds=0.0, seed=0):
        """a pocket of fine spray or silt; ext per metre at the core, source = its own colour when thick"""
        radii = np.broadcast_to(np.asarray(radii, float), 3)
        ext = np.broadcast_to(np.asarray(ext, float), 3)
        s.fr[f].append(
            (
                0,
                0,
                MIST,
                1,
                np.concatenate([radii, ext, source, pos]),
                np.concatenate([travel, [roll, folds, float(seed)], np.zeros(6)]),
            )
        )

    def save(s, path):
        T_ = np.zeros((len(s.fr), 2), "<u4")
        o = 0
        for i, q in enumerate(s.fr):
            T_[i] = (o, len(q))
            o += len(q)
        r = np.zeros((o, 28), "<u4")
        g = r.view("<f4")
        k = 0
        for q in s.fr:
            for m, a, kd, gr, A, B in q:
                r[k, :4] = (m, a, kd, gr)
                g[k, 4:16] = A
                g[k, 16:28] = B
                k += 1
        at = s._put(T_.tobytes() + r.tobytes())
        s.head_extra = dict(frames=dict(o=at, n=len(s.fr)))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        super().save(path)


import os

I3 = np.eye(3)


def mul(A, B):
    return A[0] @ B[0], A[0] @ B[1] + A[1]


def Rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def Ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class Crash:
    """the crash run with a car path that may be replaced after the water contact"""

    def __init__(s, name="lang"):
        s.tr = Track(name)
        s.car = None

    def body(s, i, t):
        p, q = s.tr.at(i, max(t, 0.0))
        return qmat(q), p + O

    def carpose(s, t):
        """car space (ground origin) -> world"""
        if s.car is not None and t >= s.car[0]:
            return s.car[1](t)
        R, p = s.body(0, t)
        return R, p - R @ CG + s.lift(t)

    def lift(s, t):
        return np.zeros(3)

    def wheel(s, j, t):
        f = np.clip(t / s.tr.dt, 0, s.tr.nf - 1.001)
        i = int(f)
        u = f - i
        a, b = s.tr.wh[i, j].astype(float), s.tr.wh[i + 1, j].astype(float)
        c = a[1] * (1 - u) + b[1] * u
        sp = a[6] * (1 - u) + b[6] * u
        st = a[8] * (1 - u) + b[8] * u
        x = volvo.TR * (1 if j % 2 == 0 else -1)
        z = volvo.AX * (1 if j < 2 else -1)
        return Ry(st) @ Rx(sp), np.array([x, np.clip(0.221 + c, 0.19, 0.40), z])


FINISH = dict(volvo.FIN)


def put_car(C, crash, times, group=4, lights=1.0, parts=None):
    """times: [(open,close)] per frame. Shell states are shared while nothing bends."""
    S = deuk.shell()
    H = deuk.hits()
    ev = [h["t"] for h in H]
    ends = sorted(set([0.0] + [t for h in H for t in (h["t"], h["t"] + h["ease"])]))

    def state(t):  # identical shape between events
        if t <= ev[0]:
            return 0.0
        done = [h for h in H if h["t"] < t]
        if all(t >= h["t"] + h["ease"] + 0.001 for h in done) and not any(
            h["t"] < t < h["t"] + h["ease"] for h in H
        ):
            return max(h["t"] + h["ease"] for h in done) + 0.002
        return round(t, 5)

    st = [(state(a), state(b)) for a, b in times]
    uniq = sorted({x for q in st for x in q})
    D = dict(zip(uniq, deuk.dent(uniq, H)))
    M = {k: C.mat(**v) for k, v in FINISH.items()}
    byf = {}
    glow, tint = volvo.lens_maps()
    C.mats[M["red"]].update(
        te=C.image(glow, 95, key="lamp-glow"), ta=C.image(tint, 92, key="lamp-tint"), clamp=True
    )
    for i, (k, fn, p, n, t) in enumerate(S):
        if k == 13 or (parts and not parts(k)):
            continue
        byf.setdefault(fn, []).append(i)
    cache = {}

    def left_(
        i, a
    ):  # the glass of the right headlight and its indicator are gone after the first post
        t = S[i][4]
        if a < 3.2995 or S[i][0] not in (59, 5, 4):
            return t
        c = S[i][2][t].mean(1)
        return t[~((c[:, 0] < 0) & (c[:, 2] > 1.5))]

    def mesh(fn, a, b):
        if (fn, a, b) not in cache:
            P = []
            N_ = []
            Q = []
            M_ = []
            T_ = []
            o = 0
            C_ = []
            for i in byf[fn]:
                x, y = D[a][i], D[b][i]
                P.append(x[0])
                N_.append(x[1])
                Q.append(y[0])
                M_.append(y[1])
                T_.append(left_(i, a) + o)
                o += len(x[0])
                C_.append(x[4])
            P, N_, Q, M_, T_ = map(np.concatenate, (P, N_, Q, M_, T_))
            cache[(fn, a, b)] = C.mesh(
                P,
                N_,
                np.concatenate([volvo.lens_uv(S[i][2]) for i in byf[fn]]) if fn == "red" else None,
                T_,
                p2=None if a == b else Q,
                n2=None if a == b else M_,
            )
        return cache[(fn, a, b)]

    _, W = volvo.parts()
    wm = [[(C.mesh(p, n, None, t), M[f]) for f, p, n, t in W[j]] for j in range(4)]
    for f, (a, b) in enumerate(times):
        A, B = crash.carpose(a), crash.carpose(b)
        for fn in byf:
            C.rec(f, mesh(fn, *st[f]), M[fn], A, B, group=group)
        for j in range(4):
            X, Y = mul(A, crash.wheel(j, a)), mul(B, crash.wheel(j, b))
            for m, k in wm[j]:
                C.rec(f, m, k, X, Y, group=group)
    if not parts:
        from scipy.spatial import cKDTree
        import stuk

        I = [i for i, q in enumerate(S) if q[0] in (61, 54)]
        B0 = np.concatenate([S[i][2] for i in I])
        tr = cKDTree(B0)

        def disp(P, t):
            k = state(t)
            if k == 0.0:
                return P
            d, j = tr.query(P, k=10)
            w_ = 1 / (d + 0.01)
            U = np.concatenate([D[k][i][0] for i in I]) - B0
            return P + (U[j] * w_[..., None]).sum(1) / w_.sum(1, keepdims=True)

        stuk.plates(C, crash, times, disp, group)


def tube(P, r, sides=10, close=True):
    """smooth round bar through the points P (n,3) -> p,n,tri"""
    P = np.asarray(P, float)
    d = np.gradient(P, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    u = np.cross(d[0], [0, 1.0, 0]) if abs(d[0, 1]) < 0.9 else np.cross(d[0], [1.0, 0, 0])
    u /= np.linalg.norm(u)
    U = []
    for k in range(len(P)):
        u = u - d[k] * (u @ d[k])
        u /= np.linalg.norm(u)
        U.append(u)
    U = np.array(U)
    V = np.cross(d, U)
    a = np.arange(sides) / sides * 2 * np.pi
    n = U[:, None] * np.cos(a)[None, :, None] + V[:, None] * np.sin(a)[None, :, None]
    p = P[:, None] + n * r
    i = np.arange(len(P) * sides).reshape(len(P), sides)
    j = np.roll(i, -1, 1)
    t = np.stack([i[:-1], j[:-1], j[1:], i[:-1], j[1:], i[1:]], -1).reshape(-1, 3)
    p = p.reshape(-1, 3)
    n = n.reshape(-1, 3)
    if close:
        o = len(p)
        p = np.concatenate([p, P[:1], P[-1:]])
        n = np.concatenate([n, -d[:1], d[-1:]])
        e = np.arange(sides)
        t = np.concatenate(
            [
                t,
                np.stack([np.full(sides, o), (e + 1) % sides, e], 1),
                np.stack([np.full(sides, o + 1), i[-1][e], i[-1][(e + 1) % sides]], 1),
            ]
        )
    f = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    s = np.einsum("ij,ij->i", f, n[t[:, 0]]) < 0
    t[s] = t[s][:, ::-1]
    return p, n, t


def lathe(prof, sides=20):
    """profile [(radius,y)] turned about y"""
    prof = np.array(prof, float)
    a = np.arange(sides) / sides * 2 * np.pi
    p = np.stack(
        [
            prof[:, None, 0] * np.cos(a),
            np.repeat(prof[:, None, 1], sides, 1),
            prof[:, None, 0] * np.sin(a),
        ],
        -1,
    ).reshape(-1, 3)
    i = np.arange(len(p)).reshape(len(prof), sides)
    j = np.roll(i, -1, 1)
    t = np.stack([i[:-1], i[1:], j[1:], i[:-1], j[1:], j[:-1]], -1).reshape(-1, 3)
    return p, None, t


IRON = dict(a=lin([0.075, 0.135, 0.095]), r=0.42, cc=0.7, cr=0.16, cior=1.4)


def spline(P, k=5):
    P = np.asarray(P, float)
    Q = np.concatenate([2 * P[:1] - P[1:2], P, 2 * P[-1:] - P[-2:-1]])
    u = np.arange(k) / k
    out = []
    for i in range(1, len(Q) - 2):
        a, b, c, d = Q[i - 1 : i + 3]
        out.append(
            0.5
            * (
                (2 * b)
                + (c - a) * u[:, None]
                + (2 * a - 5 * b + 4 * c - d) * u[:, None] ** 2
                + (3 * b - a - 3 * c + d) * u[:, None] ** 3
            )
        )
    return np.concatenate(out + [P[-1:]])


def put_rail(C, crash, times, group=1, seg=5, skip=()):
    """posts and bars; bars are redrawn as bent tubes, broken where a joint broke"""
    tr = crash.tr
    m = C.mat(**IRON)
    R0 = qmat(tr.q[0, tr.ix["post0"]])
    pf = lathe(
        [
            (0, 0.545),
            (0.022, 0.540),
            (0.034, 0.522),
            (0.036, 0.505),
            (0.030, 0.487),
            (0.022, 0.480),
            (0.030, 0.470),
            (0.030, 0.40),
            (0.027, 0.38),
            (0.027, -0.36),
            (0.034, -0.40),
            (0.040, -0.44),
            (0.040, -0.468),
            (0.075, -0.478),
            (0.080, -0.5),
            (0, -0.5),
        ],
        22,
    )
    pm = C.mesh(pf[0], mset.normals(pf[0], pf[2]), None, pf[2])
    moved = np.abs(tr.p[-1] - tr.p[0]).max(1) > 0.004
    posts = [i for i, n in enumerate(tr.names) if n.startswith("post")]
    chains = {}
    for i, n in enumerate(tr.names):
        if n.startswith("bar"):
            k, j, s = map(int, n[3:].split("."))
            chains.setdefault((k, j), {})[s] = i
    brk = {int(b[1]): b[0] for b in tr.brk}
    J = tr.scene["joints"]
    cut = {}
    for q, t in brk.items():
        cut[(J[q]["a"], J[q]["b"])] = t

    def line(k, j, t):
        """points of one bar at time t, pieces split at breaks"""
        ids = [chains[(k, j)][s] for s in range(seg)]
        L = POST / seg
        E = []
        for i in ids:
            R, p = crash.body(i, t)
            z = R[:, 2]
            E.append((p + z * L / 2, p - z * L / 2))  # local z = -T
        pieces = []
        cur = [E[0][0]]
        for s in range(1, seg):
            c = cut.get((ids[s], ids[s - 1]))
            if c is not None and t >= c:
                cur.append(E[s - 1][1])
                pieces.append(cur)
                cur = [E[s][0]]
            else:
                cur.append((E[s - 1][1] + E[s][0]) / 2)
        cur.append(E[-1][1])
        pieces.append(cur)
        return pieces

    rad = [b[1] for b in BARS]
    stat = [], [], []
    o = 0
    live = []
    for (k, j), c in chains.items():
        if any(moved[i] for i in c.values()):
            live.append((k, j))
            continue
        p, n, t = tube(np.array(line(k, j, 0.0)[0])[[0, -1]], rad[j])
        stat[0].append(p)
        stat[1].append(n)
        stat[2].append(t + o)
        o += len(p)
    prev = None
    sm = C.mesh(np.concatenate(stat[0]), np.concatenate(stat[1]), None, np.concatenate(stat[2]))
    key = None
    for f, (a, b) in enumerate(times):
        C.rec(f, sm, m, (I3, np.zeros(3)), group=group)
        for i in posts:
            C.rec(f, pm, m, crash.body(i, a), crash.body(i, b) if moved[i] else None, group=group)
        rest = b < 3.2
        if f and times[f] == times[f - 1] and a == b and prev is not None:
            C.rec(f, prev, m, (I3, np.zeros(3)), group=group)
            continue
        if rest and key is not None:
            C.rec(f, key, m, (I3, np.zeros(3)), group=group)
            continue
        P = []
        N_ = []
        Q = []
        M_ = []
        T_ = []
        o = 0
        for k, j in live:
            if (k, j) in skip:
                continue
            A, B = line(k, j, a), line(k, j, b)
            if len(A) != len(B):
                A = B
            for x, y in zip(A, B):
                p, n, t = tube(spline(x, 4), rad[j])
                p2, n2, _ = tube(spline(y, 4), rad[j])
                P.append(p)
                N_.append(n)
                Q.append(p2)
                M_.append(n2)
                T_.append(t + o)
                o += len(p)
        if not P:
            continue
        still = np.abs(np.concatenate(P) - np.concatenate(Q)).max() < 1e-5
        me = C.mesh(
            np.concatenate(P),
            np.concatenate(N_),
            None,
            np.concatenate(T_),
            p2=None if still else np.concatenate(Q),
            n2=None if still else np.concatenate(M_),
        )
        C.rec(f, me, m, (I3, np.zeros(3)), group=group)
        prev = me
        if rest:
            key = me


BIKES = [
    ("fiets-1", 0x1C1C1E),
    ("fiets-3", 0x2A3A4A),
    ("fiets-2", 0x5A1A16),
    ("fiets-5", 0x222222),
    ("fiets-6", 0x3B4B33),
    ("fiets-4", 0x16243C),
    ("fiets-7", 0x202020),
    ("fiets-8", 0x6B5A2A),
    ("fiets-3", 0x1B1B1B),
    ("fiets-1", 0x7A2018),
]


def put_bikes(C, crash, times, group=8):
    tr = crash.tr
    wheel = lambda w: lambda d, t: d["part"][t[:, 0]] == w
    fr = lambda d, t: ~np.isin(d["part"][t[:, 0]], (1, 3))
    fr.__name__ = "fr"
    wf = wheel(1)
    wf.__name__ = "wf"
    wr = wheel(3)
    wr.__name__ = "wr"
    for b in range(10):
        if f"fiets{b}" not in tr.ix:
            continue
        nm, c = BIKES[b]
        for suf, keep, off in (
            ("", fr, np.array([0, 0.58, 0.05])),
            ("F", wf, np.array([0, 0.36, -0.58])),
            ("R", wr, np.array([0, 0.36, 0.58])),
        ):
            i = tr.ix[f"fiets{b}{suf}"]
            pr = kits.parts(C, nm, 0, c, keep=keep)
            for f, (t0, t1) in enumerate(times):
                A, B = crash.body(i, t0), crash.body(i, t1)
                A = (A[0], A[1] - A[0] @ off)
                B = (B[0], B[1] - B[0] @ off)
                still = np.abs(A[1] - B[1]).max() < 1e-6 and np.abs(A[0] - B[0]).max() < 1e-6
                for m, k in pr:
                    C.rec(f, m, k, A, None if still else B, group=group)
