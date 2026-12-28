"""fles.py: a crate of empties on the red bicycle. 6 x 4 bottles stand in the crate (bicycle 2 of the crash run), are thrown out when it
is knocked away, fly, meet the car (bonnet, windscreen, roof) or the stone, and break where the blow is hard enough. Used by glas.py."""

import sys, os

os.environ.setdefault("LO", "0")
from clip import *
import cv2, glas
from shots import Drive, D, LEFT, w

OFF = np.array([0, 0.58, 0.05])
FLOOR = 0.829
H = 0.207
HC = 0.095  # frame of the bicycle body; floor of the crate; height of a bottle and of its centre
CELL = np.array(
    [
        (x, FLOOR + HC, z)
        for z in (-0.681, -0.612, -0.542, -0.473)
        for x in np.arange(6) * 0.0655 - 0.16375
    ]
)
PROF = [
    (0, 0.0045),
    (0.020, 0.0035),
    (0.0275, 0),
    (0.0300, 0.0025),
    (0.0303, 0.007),
    (0.0303, 0.118),
    (0.0296, 0.128),
    (0.0268, 0.139),
    (0.0215, 0.150),
    (0.0170, 0.160),
    (0.0145, 0.172),
    (0.0136, 0.186),
    (0.0135, 0.1945),
    (0.0152, 0.1955),
    (0.0152, 0.2035),
    (0.0140, 0.207),
    (0.0118, 0.207),
    (0.0112, 0.200),
]


def label(W=1024, H_=300):
    """our own beer: cream paper, a red band, the three crosses of the city"""
    im = np.zeros((H_, W, 3), "u1")
    im[:] = (209, 236, 248)
    R = (70, 104, 237)
    K = (19, 23, 17)
    cv2.rectangle(im, (0, 0), (W, 26), R, -1)
    cv2.rectangle(im, (0, H_ - 26), (W, H_), R, -1)
    for c in (W // 4, 3 * W // 4):
        cv2.ellipse(im, (c, H_ // 2), (190, 112), 0, 0, 360, K, -1, 16)
        for k in (-1, 0, 1):
            x, y, s = c + k * 104, H_ // 2, 34
            cv2.line(im, (x - s, y - s), (x + s, y + s), (209, 236, 248), 19, 16)
            cv2.line(im, (x - s, y + s), (x + s, y - s), (209, 236, 248), 19, 16)
    g = np.random.default_rng(2)
    d = cv2.resize(cv2.GaussianBlur(g.random((38, 128)).astype("f4"), (0, 0), 3), (W, H_))
    d = (d - d.min()) / (d.max() - d.min())
    return (im * (1 - 0.22 * d[..., None])).astype("u1")


def hull(z):
    return np.interp(z, glas.TOP[:, 0], glas.TOP[:, 1])


class Empties:
    h = 1 / 2400.0
    A0 = 3.25
    A1 = 5.7

    def __init__(s, seed=24):
        g = np.random.default_rng(seed)
        cr = Drive("lang")
        s.cr = cr
        tr = cr.tr
        i = tr.ix["fiets2"]
        n = len(CELL)
        m = int((s.A1 - s.A0) / s.h)
        every = 5
        s.HZ = 1 / (s.h * every)
        T_ = s.A0 + np.arange(m + 2) * s.h
        B = [cr.body(i, t) for t in T_]
        BR = np.array([b[0] for b in B])
        BP = np.array([b[1] for b in B])
        Q = [cr.carpose(t) for t in T_]
        CR = np.array([q[0] for q in Q])
        CP = np.array([q[1] for q in Q])
        k = 7
        ker = np.ones(k) / k
        sm_ = lambda x: np.stack(
            [np.convolve(np.pad(x[:, j], k // 2, "edge"), ker, "valid") for j in range(3)], 1
        )
        BV = sm_(np.gradient(BP, s.h, axis=0))
        CV = sm_(np.gradient(CP, s.h, axis=0))
        l = CELL - OFF
        p = np.einsum("ij,nj->ni", BR[0], l) + BP[0]
        v = np.zeros((n, 3))
        up = np.zeros(n)
        free = np.zeros(n, bool)
        dead = np.full(n, 99.0)
        Rm = np.repeat(np.eye(3)[None], n, 0)
        om = np.zeros((n, 3))
        s.P = []
        s.R = []
        s.hit = []
        hold = np.where(g.random(n) < 0.55, g.uniform(0.0, 0.030, n), g.uniform(0.085, 0.16, n))
        smash = g.choice(n, 9, replace=False)
        when = np.full(n, 99.0)
        when[smash] = 3.291 + g.uniform(0, 0.020, 9)
        born = np.full(n, 99.0)
        cool = np.zeros(n)
        for q in range(m):
            t = T_[q]
            if q % every == 0:
                s.P.append(p.copy())
                s.R.append(Rm.copy())
            R, o = BR[q], BP[q]
            w_ = (BR[q + 1] @ R.T - R @ BR[q + 1].T) / (2 * s.h)
            wv = np.array([w_[2, 1], w_[0, 2], w_[1, 0]])
            u = R[:, 1]
            c = ~free  # in the crate: carried sideways by its wall, free along it
            if c.any():
                place = np.einsum("ij,nj->ni", R, l) + o + u * up[:, None]
                cv = BV[q] + np.cross(np.broadcast_to(wv, place.shape), place - o)
                vu = v @ u - (cv @ u)
                vu = vu - 9.81 * u[1] * s.h
                vu = np.where((up <= 0) & (vu < 0), 0.0, vu)
                if t < 3.283:
                    vu *= 0
                vu *= 1 - s.h * np.where(t < 3.29 + hold, 350.0, 2.0)
                up = np.where(c, np.maximum(0, up + vu * s.h), up)
                nv = cv + u * vu[:, None]
                place = np.einsum("ij,nj->ni", R, l) + o + u * up[:, None]
                p[c] = place[c]
                v[c] = nv[c]
                Rm[c] = R
                om[c] = wv
                out = c & (up > 0.150)
                if out.any():
                    free |= out
                    born[out] = t
                    om[out] = wv * 0.5 + g.normal(size=(out.sum(), 3)) * 7.0
                    v[out] += g.normal(size=(out.sum(), 3)) * [0.9, 0.7, 0.9]
            for j in np.flatnonzero(
                (when <= t) & (dead > 90)
            ):  # crushed in the crate by the first blow
                dead[j] = t
                vb = (BP[q + 24] - BP[q]) / (24 * s.h)
                s.hit.append(
                    (
                        round(t, 4),
                        int(j),
                        "crate",
                        round(float(np.linalg.norm(vb)), 1),
                        True,
                        p[j].copy(),
                        vb,
                        u.copy(),
                    )
                )
            f = free & (dead > t)
            if f.any():
                v[f] += (
                    np.array([0, -9.81, 0]) - v[f] * 0.012 * np.linalg.norm(v[f], axis=1)[:, None]
                ) * s.h
                p[f] += v[f] * s.h
                a = om * s.h
                an = np.linalg.norm(a, axis=1)
                j = np.flatnonzero(f & (an > 1e-9))
                Rm[j] = glas.rot(a[j] / an[j, None], an[j]) @ Rm[j]
                x = (p - CP[q]) @ CR[q]
                top = hull(x[:, 2])
                h_ = (
                    f
                    & (t > cool)
                    & (np.abs(x[:, 0]) < 0.84)
                    & (x[:, 2] < 2.30)
                    & (x[:, 2] > -2.35)
                    & (x[:, 1] < top + 0.035)
                    & (x[:, 1] > top - 0.45)
                )
                for j in np.flatnonzero(h_):
                    z = x[j, 2]
                    sl = (hull(z + 0.05) - hull(z - 0.05)) / 0.1
                    e = np.array([0, 1.0, -sl])
                    e /= np.linalg.norm(e)
                    if z > 2.05:
                        e = np.array([0, 0.35, 1.0])
                        e /= np.linalg.norm(e)
                    r = (v[j] - CV[q]) @ CR[q]
                    un = r @ e
                    if un >= 0:
                        continue
                    tn = r - un * e
                    brk = -un > 3.2 and g.random() < 0.72
                    r = tn * 0.72 - un * e * g.uniform(0.18, 0.42)
                    v[j] = CR[q] @ (r + g.normal(size=3) * 0.6) + CV[q]
                    p[j] += CR[q] @ e * 0.02
                    om[j] = g.normal(size=3) * 14
                    cool[j] = t + 0.02
                    s.hit.append(
                        (
                            round(t, 4),
                            int(j),
                            "car",
                            round(float(-un), 1),
                            bool(brk),
                            p[j].copy(),
                            v[j].copy(),
                            CR[q] @ e,
                        )
                    )
                    if brk:
                        dead[j] = t
                nn = (p - W0) @ N
                gy = np.where(nn < -1.62, ROAD, STRIP) + 0.03
                for j in np.flatnonzero(f & (dead > t) & (nn < 0.02) & (p[:, 1] < gy)):
                    if v[j, 1] >= 0:
                        continue
                    vy = -v[j, 1]
                    brk = vy > 2.2
                    p[j, 1] = gy[j]
                    v[j] *= [0.7, -0.3, 0.7]
                    om[j] = g.normal(size=3) * 10
                    if vy > 0.4:
                        s.hit.append(
                            (
                                round(t, 4),
                                int(j),
                                "stone",
                                round(float(vy), 1),
                                bool(brk),
                                p[j].copy(),
                                v[j].copy(),
                                UP.copy(),
                            )
                        )
                    if brk:
                        dead[j] = t
        s.P = np.array(s.P, "f4")
        s.R = np.array(s.R, "f4")
        s.dead = dead
        s.born = born
        # what is left of the broken ones: neck, bottom, splinters
        L = []
        for t, j, where, un, brk, p0, v0, e in s.hit:
            if not brk:
                continue
            lo, hi, sp = (0.30, 1.12, 3.1) if where == "crate" else (0.6, 1.15, 2.6)
            for kd in ("neck", "base"):
                L.append(
                    (
                        t,
                        p0,
                        v0 * g.uniform(0.6, 1.0) + g.normal(size=3) * 2.0 + e * g.uniform(0.3, 1.6),
                        1.0,
                        kd,
                    )
                )
            for _ in range(95):
                L.append(
                    (
                        t + g.random() * 0.004,
                        p0 + g.normal(size=3) * 0.035,
                        v0 * g.uniform(lo, hi)
                        + g.normal(size=3) * sp * g.lognormal(0, 0.35)
                        + e * abs(g.normal()) * 2.2,
                        g.lognormal(np.log(0.0115), 0.62),
                        "green",
                    )
                )
        s.n = len(L)
        k = len(L)
        s.t0 = np.array([x[0] for x in L])
        q = np.array([x[1] for x in L]).reshape(-1, 3)
        v = np.array([x[2] for x in L]).reshape(-1, 3)
        s.size = np.array([x[3] for x in L])
        s.size = np.where(s.size == 1.0, 1.0, s.size.clip(0.0025, 0.045))
        s.kind = np.array([x[4] for x in L])
        s.axis = g.normal(size=(k, 3))
        s.axis /= np.linalg.norm(s.axis, axis=1, keepdims=True)
        om = g.uniform(8, 55, k) * np.where(s.size == 1.0, 0.5, 1.0)
        a = g.random(k) * 6.28
        s.shape = g.integers(0, 8, k)
        drag = np.where(s.size == 1.0, 0.02, (0.05 + 0.00015 / s.size)) * g.uniform(0.7, 1.3, k)
        HZ = 480.0
        M = int((6.0 - s.A0) * HZ)
        s.sP = np.zeros((M, k, 3), "f4")
        s.sA = np.zeros((M, k), "f4")
        s.sH = HZ
        h = 1 / HZ
        rest = np.where(s.size == 1.0, 0.02, s.size * 0.1)
        for i_ in range(M):
            t = s.A0 + i_ * h
            on = t >= s.t0
            s.sP[i_] = q
            s.sA[i_] = a
            R, o = cr.carpose(t)
            vc = (cr.carpose(t + 0.003)[1] - cr.carpose(t - 0.003)[1]) / 0.006
            v[on] += (
                np.array([0, -9.81, 0])
                - v[on] * (drag[on] * np.linalg.norm(v[on], axis=1))[:, None]
            ) * h
            q[on] += v[on] * h
            a[on] += om[on] * h
            x = (q - o) @ R
            top = hull(x[:, 2])
            ins = (
                on
                & (np.abs(x[:, 0]) < 0.85)
                & (x[:, 1] < top)
                & (x[:, 1] > top - 0.4)
                & (x[:, 2] < 2.3)
                & (x[:, 2] > -2.35)
            )
            if ins.any():
                z = x[ins, 2]
                sl = (hull(z + 0.05) - hull(z - 0.05)) / 0.1
                e = np.stack([0 * z, 1 + 0 * z, -sl], 1)
                e /= np.linalg.norm(e, axis=1, keepdims=True)
                r = (v[ins] - vc) @ R
                un = (r * e).sum(1)
                r += e * np.where(un < 0, -1.3 * un + 0.1, 0)[:, None]
                r *= 0.97
                x[ins, 1] = top[ins] + 0.004
                v[ins] = r @ R.T + vc
                q[ins] = x[ins] @ R.T + o
            nn = (q - W0) @ N
            gy = np.where(nn < -1.62, ROAD, STRIP) + rest
            hit = on & (nn < 0.03) & (q[:, 1] < gy) & (q[:, 1] > gy - 0.12)
            q[hit, 1] = gy[hit]
            b = np.abs(v[hit, 1]) > 0.3
            v[hit, 1] = np.where(b, -v[hit, 1] * g.uniform(0.15, 0.4, hit.sum()), 0.0)
            v[hit, 0] *= np.where(b, 0.7, 0.9)
            v[hit, 2] *= np.where(b, 0.7, 0.9)
            om[hit] *= 0.8
            wall = on & (nn > -0.02) & (nn < 0.02) & (q[:, 1] < -0.03)
            q[wall] += N * 0.05

    def bottles(s, t):
        x = np.clip((t - s.A0) * s.HZ, 0, len(s.P) - 1.001)
        i = int(x)
        u = x - i
        p = (s.P[i] * (1 - u) + s.P[i + 1] * u).astype(float)
        R = (s.R[i] if u < 0.5 else s.R[i + 1]).astype(float)
        # the turn between two steps, so that open and close of the shutter differ smoothly
        d = s.R[i + 1].astype(float) @ s.R[i].astype(float).transpose(0, 2, 1)
        c = np.clip((np.trace(d, axis1=1, axis2=2) - 1) / 2, -1, 1)
        an = np.arccos(c)
        ax = np.stack(
            [d[:, 2, 1] - d[:, 1, 2], d[:, 0, 2] - d[:, 2, 0], d[:, 1, 0] - d[:, 0, 1]], 1
        )
        k = np.linalg.norm(ax, axis=1)
        ok = k > 1e-9
        ax[ok] /= k[ok, None]
        ax[~ok] = [0, 1, 0]
        R = glas.rot(ax, an * u) @ s.R[i].astype(float)
        return p, R, (t < s.dead) & (p[:, 1] > WATER + 0.02)

    def bits(s, t):
        x = np.clip((t - s.A0) * s.sH, 0, len(s.sP) - 1.001)
        i = int(x)
        u = x - i
        p = (s.sP[i] * (1 - u) + s.sP[i + 1] * u).astype(float)
        return (
            p,
            (s.sA[i] * (1 - u) + s.sA[i + 1] * u).astype(float),
            (t >= s.t0) & (p[:, 1] > WATER + 0.004),
        )


_e = []


def empties():
    if not _e:
        _e.append(Empties())
    return _e[0]


GREEN = dict(
    a=[1, 1, 1], r=0.07, ior=1.52, tr=1.0, thin=0.003, sa=[536.0, 360.0, 655.0]
)  # one wall lets through (.20,.34,.14), a bottle has two


def part(C, prof, sides=28):
    p, _, t = lathe([(r, y - HC) for r, y in prof], sides)
    return p, mset.normals(p, t), None, t


def put(C, tt, group=1):
    E = empties()
    g = np.random.default_rng(6)
    sh = C.mat(a=[1, 1, 1], r=0.10, ior=1.52, tr=1.0, thin=0.003, sa=[268.0, 180.0, 328.0])
    B, m, L, pap = meshes(C)
    neck = C.mesh(*part(C, [(0.0290, 0.122)] + PROF[6:]))
    base = C.mesh(*part(C, PROF[:5] + [(0.0303, 0.036)]))
    S = [
        C.mesh(a, b, None, c)
        for a, b, c in (glas.shard(g, f, 0.13) for f in (2, 2, 3, 3, 2, 3, 2, 4))
    ]
    turn = [Ry(x) for x in np.random.default_rng(1).random(len(CELL)) * 6.28]
    for f, (a, b) in enumerate(tt):
        p, R, ok = E.bottles(a)
        p2, R2, ok2 = E.bottles(b)
        for i in np.flatnonzero(ok & ok2 & (a != b)):
            X, Y = (R[i] @ turn[i], p[i]), (R2[i] @ turn[i], p2[i])
            C.rec(f, B, m, X, Y, group=group)
            C.rec(f, L, pap, X, Y, group=group)
        if b < 3.28:
            continue
        q, x, on = E.bits(a)
        q2, x2, on2 = E.bits(b)
        I = np.flatnonzero(
            on & on2 & ((q[:, 1] < STRIP + 0.04) if a == b else True)
        )  # a still moment: only what lies down
        if not len(I):
            continue
        R, R2 = glas.rot(E.axis[I], x[I]), glas.rot(E.axis[I], x2[I])
        for k, i in enumerate(I):
            kd = E.kind[i]
            C.rec(
                f,
                S[E.shape[i]] if kd == "green" else neck if kd == "neck" else base,
                sh if kd == "green" else m,
                (R[k] * E.size[i], q[i]),
                (R2[k] * E.size[i], q2[i]),
                kind=AFF if kd == "green" else None,
                group=group,
            )


def meshes(C):
    n = 28
    an = np.arange(n + 1) / n * 2 * np.pi
    P = np.concatenate(
        [
            np.stack([0.0306 * np.cos(an), 0 * an + y - HC, 0.0306 * np.sin(an)], 1)
            for y in (0.040, 0.098)
        ]
    )
    Nn = np.concatenate([np.stack([np.cos(an), 0 * an, np.sin(an)], 1)] * 2)
    uv = np.concatenate([np.stack([1 - an / 6.2832, 0 * an + v], 1) for v in (1.0, 0.0)])
    j = np.arange(n)
    t = np.concatenate([np.stack([j, j + n + 1, j + n + 2], 1), np.stack([j, j + n + 2, j + 1], 1)])
    return (
        C.mesh(*part(C, PROF)),
        C.mat(**GREEN),
        C.mesh(P, Nn, uv, t),
        C.mat(a=[1, 1, 1], r=0.55, ta=C.image(label(), 94, key="etiket")),
    )


AFLOAT = [
    (7.73, 14.37, (0.95, 0.30), 79.0, 0.013, 0.7),
    (10.44, 15.56, (-0.92, 0.38), 81.0, 0.010, 2.9),
]  # n, t, which way the neck points (n,t), lean from upright, drift m/s, phase
AFLOAT15 = [
    AFLOAT[0],
    (10.2, 12.9, (-0.92, 0.38), 81.0, 0.010, 2.9),
]  # in the wide closing shot the second one covered the mirrored head of the heron (proef/flesplek.py)


def afloat(C, tt, ev=(), group=1, where=None):
    """the closing shot: two that did not sink, on their side in the water, rocking"""
    import golf

    B, m, L, pap = meshes(C)

    def at(q, t):
        n, z, g, lean, v, ph = q
        g = (N * g[0] + T * g[1]) / np.hypot(*g)
        h = np.arctan2(g[2], -g[0])
        n = n + v * t * 0.6
        z = z - v * t
        y = float(golf.rings(np.array([n]), np.array([z]), t, ev)[0][0]) if ev else 0.0
        a = 2 * np.pi * (t * 0.74 + ph)
        return Ry(h + 0.05 * np.sin(a * 0.31)) @ Rz(
            np.radians(lean + 2.6 * np.sin(a) + 1.1 * np.sin(a * 1.73 + 1))
        ) @ Ry(ph * 2 + 0.10 * np.sin(a * 0.5)), w(
            n, WATER + y - 0.004 + 0.006 * np.sin(a * 0.9 + 0.5), z
        )

    for f, (a, b) in enumerate(tt):
        for q in where or AFLOAT:
            X, Y = at(q, a), at(q, b)
            for me, ma in ((B, m), (L, pap)):
                C.rec(f, me, ma, X, Y, group=group)


if __name__ == "__main__":
    import collections

    E = empties()
    print("leave the crate at", np.sort(E.born).round(3))
    print("blows", collections.Counter((h[2], h[4]) for h in E.hit))
    print([(h[0], h[1], h[2], h[3], h[4]) for h in E.hit][:40])
    print("broken", int((E.dead < 9).sum()), "pieces", E.n)
    cv2.imwrite(ROOT + "views/etiket.jpg", label())
    for t in (3.30, 3.33, 3.36, 3.4, 3.45, 3.52, 3.6, 3.7, 3.85, 4.0):
        p, R, ok = E.bottles(t)
        r, o = E.cr.carpose(t)
        q = (p[ok] - o) @ r
        print(
            "%.2f" % t,
            int(ok.sum()),
            "whole; car space x",
            q[:, 0].min().round(2),
            q[:, 0].max().round(2),
            "y",
            np.percentile(q[:, 1], [5, 50, 95]).round(2),
            "z",
            np.percentile(q[:, 2], [5, 50, 95]).round(2),
            "| world n",
            np.percentile((p[ok] - W0) @ N, [5, 50, 95]).round(1),
        )
