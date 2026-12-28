"""spat.py: water thrown up by the tyres on the wet street, the splash through the puddle by the heron, and leaves in the wake.
Every drop is a closed formula of its age, so any moment can be drawn on its own."""

import sys
from shots import *
import plens, json, os

SUNI = np.array([7.0, 4.35, 2.2])
AMB = np.array([0.36, 0.39, 0.43])


def hg(m, g):
    return (1 - g * g) / (4 * np.pi * np.maximum(1 + g * g - 2 * g * m, 1e-6) ** 1.5)


_lit = {}


def sunlit(p):
    import zonlicht

    return zonlicht.lit(np.atleast_2d(p))


def haze(p, eye, vis=None):
    """colour of a thick cloud of fine drops at p seen from eye: sky light plus sunlight, strongest against the sun"""
    p = np.atleast_2d(np.asarray(p, float))
    d = np.asarray(eye, float) - p
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    m = -(d @ SUN)
    f = 0.6 * hg(m, 0.6) + 0.4 * hg(m, 0.88)
    v = sunlit(p) if vis is None else vis
    return (
        AMB
        + np.minimum(SUNI * (f * v)[:, None], np.array([12.0, 7.6, 3.9]))
        + 0.045 * SUNI * np.asarray(v)[:, None]
    )


PLAS = None
SPRAY = 2.1  # thickness of the tyre spray


class Spray:
    def __init__(s, t0=-6.0, t1=3.36, rate=8000, seed=31):
        g = np.random.default_rng(seed)
        B = []

        def birth(t, j, kind, n):
            return np.c_[t, np.full(n, j), np.full(n, kind)]

        for j in range(4):
            n = int(rate * (t1 - t0))
            B.append(
                np.c_[
                    np.sort(g.uniform(t0, t1, n)), np.full(n, j), (g.random(n) < 0.42).astype(int)
                ]
            )
        for j in range(4):
            n = int(rate * 1.6 * 0.55)
            B.append(
                np.c_[g.uniform(2.72, 3.30, n), np.full(n, j), np.ones(n)]
            )  # sliding, wheels locked
        B = np.concatenate(B)
        n = len(B)
        tt = B[:, 0]
        jj = B[:, 1].astype(int)
        kind = B[:, 2].astype(int)
        K = np.linspace(t0, t1, int((t1 - t0) * 120) + 1)
        PR = [C0.carpose(x) for x in K]
        Rk = np.array([q[0] for q in PR])
        pk = np.array([q[1] for q in PR])
        i = np.clip(np.searchsorted(K, tt) - 1, 0, len(K) - 2)
        u = (tt - K[i]) / (K[1] - K[0])
        R = Rk[i]
        p = pk[i] * (1 - u)[:, None] + pk[i + 1] * u[:, None]
        V = (pk[i + 1] - pk[i]) / (K[1] - K[0])
        V[:, 1] = 0
        x = np.where(jj % 2 == 0, 0.752, -0.752) + g.uniform(-0.085, 0.085, n)
        z = np.where(jj < 2, 1.38, -1.38) - 0.10 - g.random(n) * 0.10
        P = np.einsum("nij,nj->ni", R, np.stack([x, 0 * x, z], 1)) + p
        P[:, 1] = ROAD + 0.02
        sp = np.linalg.norm(V, axis=1)
        f = V / np.maximum(sp, 1e-6)[:, None]
        side = np.stack([f[:, 2], 0 * sp, -f[:, 0]], 1)
        th = np.radians(g.uniform(4, 34, n))
        w_ = np.where(jj % 2 == 0, 1, -1)
        a = (
            f * (sp * (1 - np.cos(th)) + g.normal(0, 0.6, n))[:, None]
            + UP * (sp * np.sin(th) * g.uniform(0.12, 0.80, n))[:, None]
            + side * g.normal(0, 0.9, n)[:, None]
        )
        b = (
            f * (sp * g.uniform(0.10, 0.48, n))[:, None]
            + UP * np.abs(g.normal(1.1, 0.9, n))[:, None]
            + side * (np.where(g.random(n) < 0.7, w_, -w_) * np.abs(g.normal(2.5, 1.2, n)))[:, None]
        )
        s.t = tt
        s.p = P
        s.v = np.where(kind[:, None] == 0, a, b)
        s.r = np.clip(g.lognormal(np.log(0.00075), 0.50, n), 0.0002, 0.0035)
        s.wind = f * g.uniform(2, 8, n)[:, None]
        # the puddle next to the heron
        import held

        Q_ = []
        for k, (a_, b_, la, lb, dp) in enumerate(held.WELLS):
            for j in range(4):
                X = (
                    np.array(
                        [
                            Rk[m]
                            @ np.array(
                                [0.752 if j % 2 == 0 else -0.752, 0, 1.38 if j < 2 else -1.38]
                            )
                            + pk[m]
                            for m in range(len(K))
                        ]
                    )
                    - W0
                )
                inside = (held.well_r(X @ N, X @ T, k) < 0.92) & (K > 1.2)
                for m in np.flatnonzero(inside):
                    Q_.append((K[m], j, W0 + X[m]))
        s.pools = Q_
        if Q_:
            c = 520
            q = np.array([(x[0], x[1], *x[2]) for x in Q_]).repeat(c, 0)
            n = len(q)
            i = np.clip(np.searchsorted(K, q[:, 0]) - 1, 0, len(K) - 2)
            V = (pk[i + 1] - pk[i]) / (K[1] - K[0])
            V[:, 1] = 0
            sp = np.linalg.norm(V, axis=1)
            f = V / sp[:, None]
            side = np.stack([f[:, 2], 0 * sp, -f[:, 0]], 1)
            w_ = np.where(q[:, 1] % 2 == 0, 1, -1)
            out = np.where(g.random(n) < 0.72, w_, -w_)
            lat = g.gamma(4.0, 1.15, n)
            el = g.uniform(0.10, 0.62, n)
            P = (
                q[:, 2:5]
                + side * (out * 0.10 + g.normal(0, 0.05, n))[:, None]
                + f * g.uniform(-0.1, 0.12, n)[:, None]
            )
            P[:, 1] = ROAD + 0.01
            v = (
                side * (out * lat)[:, None]
                + f * (sp * g.uniform(0.22, 0.60, n))[:, None]
                + UP * (lat * el + g.uniform(0, 0.7, n))[:, None]
            )
            s.t = np.r_[s.t, q[:, 0] + g.random(n) / 120]
            s.p = np.r_[s.p, P]
            s.v = np.r_[s.v, v]
            s.r = np.r_[s.r, np.clip(g.lognormal(np.log(0.0013), 0.55, n), 0.0003, 0.006)]
            s.wind = np.r_[s.wind, f * 1.5]
        s.k = np.clip(1.15 * (0.001 / s.r) ** 1.25, 0.35, 9.0)
        o = np.argsort(s.t)
        s.t, s.p, s.v, s.r, s.wind, s.k = s.t[o], s.p[o], s.v[o], s.r[o], s.wind[o], s.k[o]
        # fine mist: every tyre throws a fan backwards from where it leaves the road; the air behind the car takes it along
        M = []
        gm = np.random.default_rng(7)
        for sx, zz, rate, k in (
            (1, -1.38, 95, 1.0),
            (-1, -1.38, 95, 1.0),
            (1, 1.38, 55, 0.40),
            (-1, 1.38, 55, 0.40),
        ):
            for x in (
                np.arange(t0, t1, 1 / rate) + gm.random(len(np.arange(t0, t1, 1 / rate))) / rate
            ):
                R, p = C0.carpose(x)
                R2, p2 = C0.carpose(x + 0.01)
                v = (p2 - p) / 0.01
                v[1] = 0
                sp = np.linalg.norm(v)
                th = np.radians(gm.triangular(2, 8, 30))
                M.append(
                    (
                        x,
                        R
                        @ np.array(
                            [
                                sx * 0.752 + gm.uniform(-0.09, 0.09),
                                0.045,
                                zz - 0.17 - 0.05 * gm.random(),
                            ]
                        )
                        + p,
                        v * (1 - np.cos(th))
                        + UP * sp * np.sin(th) * 0.72
                        + LEFT * sx * gm.normal(0.4, 0.6),
                        v * gm.uniform(0.20, 0.46)
                        + UP * gm.uniform(0, 0.5)
                        + LEFT * (sx * 0.5 + gm.normal(0, 0.5)),
                        k * gm.uniform(0.45, 1.0),
                        gm.random(),
                    )
                )
        for x, j, q in Q_[::3]:
            M.append(
                (
                    x,
                    q + UP * 0.10,
                    LEFT * (3.2 if j % 2 == 0 else -3.2) + D * 5,
                    None,
                    1.5,
                    gm.random(),
                )
            )
        s.m = M

    def at(s, t, tmax=1.3):
        a, b = np.searchsorted(s.t, [t - tmax, t])
        sl = slice(a, b)
        age = (t - s.t[sl])[:, None]
        k = s.k[sl][:, None]
        vi = s.wind[sl] * np.exp(-0 * age) + np.array([0, -9.81, 0]) / k
        e = np.exp(-k * age)
        p = s.p[sl] + vi * age + (s.v[sl] - vi) * (1 - e) / k
        v = vi + (s.v[sl] - vi) * e
        ok = p[:, 1] > ROAD + 0.004
        return p[ok], v[ok], s.r[sl][ok]


_S = []


def spray():
    if not _S:
        _S.append(Spray())
    return _S[0]


WHITE = dict(a=[0.93, 0.95, 0.97], r=0.45, dt=0.60, cc=1.0, cr=0.08, cior=1.333)


def put_spray(C, tt, eye, fov, H=1080, mist=1.0, cap=120000, group=1):
    """eye(f) -> camera place"""
    if min(a for a, _ in tt) > 3.9:
        return
    s = spray()
    m = C.mat(**WHITE)
    g = np.random.default_rng(2)
    tot = 0
    pos = s.m
    vis = (
        dict(
            zip(
                range(len(pos)),
                sunlit(
                    np.array(
                        [q + (v if W is None else W) * 0.35 + UP * 0.3 for _, q, v, W, _, _ in pos]
                    )
                ),
            )
        )
        if mist
        else {}
    )
    for f, (a, b) in enumerate(tt):
        p, v, r = s.at(a)
        e = eye(f)
        if len(p):
            d = np.linalg.norm(p - e, axis=1)
            near = d < 70
            p, v, r = plens.lod(p[near], v[near], r[near], e, fov, H, g, 0.42, 0.01)
            if len(p) > cap:
                k = cap / len(p)
                ok = g.random(len(p)) < k
                p, v, r = p[ok], v[ok], r[ok] / np.sqrt(k)
        if len(p):
            A, n, t_, B = plens.octa(C, p, v, r, 0, b - a, 1)
            C.rec(f, C.mesh(A, n, None, t_, p2=B, n2=n), m, (I3, np.zeros(3)), group=group)
            tot += len(p)
        if not mist:
            continue
        for i, (x, q, v0, W, k, u) in enumerate(pos):
            g_ = a - x
            if g_ <= 0 or g_ > 1.15:
                continue
            if W is None:  # the splash through a puddle
                w_ = 1 - np.exp(-g_ * 2.6)
                c = q + v0 * w_ / 2.6 + UP * (0.05 + 0.42 * w_ * (0.4 + u))
                v_ = v0 * np.exp(-g_ * 2.6)
                R_ = (0.07 + 0.44 * w_) * (0.55 + 0.9 * u) * 1.7
                ext = k * 0.62 * np.exp(-g_ * 2.6) * min(1, g_ / 0.05) * (0.22 / R_) ** 0.9
            else:
                K_ = 7.0
                h_ = np.exp(-K_ * g_)
                c = q + W * g_ + (v0 - W) * (1 - h_) / K_
                v_ = W + (v0 - W) * h_
                R_ = (0.045 + 0.40 * (1 - np.exp(-g_ * 2.2))) * (0.6 + 0.8 * u)
                ext = k * SPRAY * np.exp(-g_ * 3.2) * min(1, g_ / 0.012) * (0.10 / R_) ** 1.1
            d = np.linalg.norm(c - e)
            if d < R_ * 0.9 or ext * R_ < 0.004:
                continue
            C.mist(
                f,
                c,
                [R_ * 1.35, R_ * 0.60, R_ * 1.35] if W is None else [R_ * 1.2, R_ * 0.85, R_ * 1.2],
                mist * ext,
                haze(c, e, np.array([vis[i]]))[0] * 0.8,
                travel=v_ * (b - a),
                roll=g_ * 2.2 + u * 6,
                folds=0.80,
                seed=i,
            )
    print("spray: drops per frame", tot // max(1, len(tt)), flush=True)


class Leaves:
    """autumn leaves on the street that the car drags up"""

    def __init__(s, n=520, seed=5):
        g = np.random.default_rng(seed)
        x = g.uniform(-4.6, 3.1, n)
        R = [C0.carpose(q) for q in x]
        lat = g.normal(0, 1.25, n)
        s.p = np.array([p + LEFT * l + D * g.normal(0, 0.6) for (_, p), l in zip(R, lat)])
        s.p[:, 1] = ROAD + 0.018
        s.t = x + 0.11 + g.random(n) * 0.10 + np.abs(lat) * 0.05
        k = np.exp(-((lat / 1.5) ** 2))
        s.v = (
            D * (g.uniform(2, 10, n) * k)[:, None]
            + UP * (g.uniform(0.8, 5.2, n) * k)[:, None]
            + LEFT * (np.sign(lat) * g.uniform(0, 2.2, n) + g.normal(0, 0.8, n))[:, None]
        )
        s.k = g.uniform(3.6, 6.5, n)
        s.ph = g.random((n, 3)) * 6.28
        s.w = g.uniform(5, 13, (n, 3))
        s.j = g.integers(0, 3, n)
        s.sz = g.uniform(0.8, 1.15, n)

    def at(s, t):
        a = np.maximum(t - s.t, 0)[:, None]
        k = s.k[:, None]
        vi = np.array([0, -9.81, 0]) / k * 0.55 + D * 1.2
        e = np.exp(-k * a)
        p = s.p + np.where(a > 0, vi * a + (s.v - vi) * (1 - e) / k, 0)
        fl = np.minimum(a * 3, 1)
        p[:, 0] += (
            0.05 * np.sin(a[:, 0] * s.w[:, 0] * 1.3 + s.ph[:, 0]) - 0.05 * np.sin(s.ph[:, 0])
        ) * fl[:, 0]
        p[:, 2] += (
            0.05 * np.sin(a[:, 0] * s.w[:, 1] * 1.1 + s.ph[:, 1]) - 0.05 * np.sin(s.ph[:, 1])
        ) * fl[:, 0]
        low = p[:, 1] <= s.p[:, 1]
        p[:, 1] = np.maximum(p[:, 1], s.p[:, 1])
        spin = np.minimum(a[:, 0], 1.4) * (~low | (a[:, 0] < 0.2))
        return p, np.stack(
            [
                0.12 * np.sin(s.ph[:, 0]) + spin * s.w[:, 0],
                s.ph[:, 1] + spin * s.w[:, 1] * 0.6,
                0.12 * np.sin(s.ph[:, 2]) + spin * s.w[:, 2] * 0.5,
            ],
            1,
        )


_L = []


def put_leaves(C, tt, near=None, group=1):
    from clips import leaves

    if not _L:
        _L.append(Leaves())
    s = _L[0]
    M, m = leaves(C)
    E = lambda q: Ry(q[1]) @ Rx(q[0]) @ Rz(q[2])
    for f, (a, b) in enumerate(tt):
        p, r = s.at(a)
        p2, r2 = s.at(b)
        e = near(f) if near else None
        for i in range(len(p)):
            if e is not None and np.linalg.norm(p[i] - e) < 0.45:
                continue
            still = np.abs(p2[i] - p[i]).max() < 1e-6 and np.abs(r2[i] - r[i]).max() < 1e-6
            A = (E(r[i]) * s.sz[i], p[i])
            C.rec(
                f,
                M[s.j[i]],
                m,
                A,
                None if still else (E(r2[i]) * s.sz[i], p2[i]),
                kind=STILL if still else AFF,
                group=group,
            )


# ---- what comes down again round the heron ------------------------------------------------------------------------------------
TIKKEN = [
    4.35 + 0.20833 * b for b in (0, 0.5, 1, 2, 2.5, 3, 4, 5)
]  # the big ones fall on the notes of the music


def pool_y(k=0):
    """the water level of a puddle of the road"""
    f = ROOT + "cache/plas.json"
    if not os.path.exists(f):
        import held

        G = held.gameground()
        json.dump(
            [float(G.at(*(W0 + a * N + b * T)[[0, 2]])) - 0.0082 for a, b, *_ in held.WELLS],
            open(f, "w"),
        )
    return json.load(open(f))[k]


class Rain:
    def __init__(s, n=1500, t0=4.42, t1=6.1, seed=9):
        g = np.random.default_rng(seed)
        import held

        t = t0 + (t1 - t0) * g.beta(1.5, 1.7, n)
        l = g.uniform(-4.8, 4.8, n)
        d = g.uniform(-2.3, 8.5, n)
        r = np.clip(g.lognormal(np.log(0.00125), 0.42, n), 0.0005, 0.0036)
        big = [
            (0.42, 0.55),
            (-0.55, 1.5),
            (0.95, 0.95),
            (-0.18, 0.62),
            (-0.95, 2.2),
            (0.35, 1.9),
            (-0.50, 0.75),
            (0.25, 1.15),
        ]
        t = np.r_[t, TIKKEN]
        l = np.r_[l, [q[0] for q in big]]
        d = np.r_[d, [q[1] for q in big]]
        r = np.r_[r, g.uniform(0.0040, 0.0052, len(big))]
        s.p = HER + LEFT * l[:, None] + D * d[:, None]
        a, b = (s.p - W0) @ N, (s.p - W0) @ T
        s.pool = held.well_r(a, b, 0) < 1.0
        s.p[:, 1] = np.where(s.pool, pool_y(), ROAD + 0.004)
        keep = np.hypot(l, d) > 0.16
        s.n, s.k = a, b
        s.t, s.r = t, r
        s.v = (
            -N * g.uniform(0.9, 2.6, len(t))[:, None]
            - UP * np.clip(5.2 + r * 900, 5, 9.3)[:, None]
            + T * g.normal(0, 0.35, len(t))[:, None]
        )
        s.ok = keep
        m = 12
        s.cv = np.stack(
            [
                (
                    lambda an: (
                        (LEFT * np.cos(an)[:, None] + D * np.sin(an)[:, None])
                        * g.uniform(0.25, 1.15, len(t))[:, None]
                    )
                )(g.random(len(t)) * 6.28)
                + UP * (g.uniform(0.7, 1.9, len(t)) * np.clip(r / 0.0022, 0.6, 1.7))[:, None]
                for _ in range(m)
            ],
            1,
        )
        s.cr = r[:, None] * g.uniform(0.16, 0.42, (len(t), m))
        s.ev = [
            (x, y, z, 0.009, 0.00085 * (q / 0.0016) ** 1.25)
            for x, y, z, q, w in zip(t, a, b, r, s.pool)
            if w
        ]

    def at(s, t):
        f = (s.t > t) & (s.t - t < 0.45) & s.ok
        p = s.p[f] + s.v[f] * (t - s.t[f])[:, None]
        a = t - s.t
        c = (a > 0) & (a < 0.30) & s.ok
        q = (
            s.p[c][:, None]
            + s.cv[c] * a[c][:, None, None]
            - UP * (4.905 * a[c] ** 2)[:, None, None]
        )
        up = q[..., 1] > s.p[c][:, None, 1] + 0.001
        v = s.cv[c] - UP * (9.81 * a[c])[:, None, None]
        return (
            np.concatenate([p, q[up]]),
            np.concatenate([s.v[f], v[up]]),
            np.concatenate([s.r[f], s.cr[c][up]]),
        )


def put_rain(C, tt, group=1):
    import golf, held

    s = Rain()
    m = C.mat(a=[0.9, 0.94, 0.95], r=0.02, cc=1.0, cr=0.0, cior=1.333, dt=0.5)
    w = C.mat(a=[0.016, 0.014, 0.012], r=0.0, bior=1.33)
    a_, b_, la, lb, _ = held.WELLS[0]
    R_ = max(la, lb) + 0.35
    x = np.arange(-R_, R_, 0.0145)
    A, B = np.meshgrid(a_ + x, b_ + x, indexing="ij")
    on = held.well_r(A, B, 0) < 1.10
    i = np.cumsum(on.ravel()).reshape(on.shape) - 1
    q = on[:-1, :-1] & on[1:, :-1] & on[1:, 1:] & on[:-1, 1:]
    t = np.concatenate(
        [
            np.stack([i[:-1, :-1][q], i[1:, :-1][q], i[1:, 1:][q]], 1),
            np.stack([i[:-1, :-1][q], i[1:, 1:][q], i[:-1, 1:][q]], 1),
        ]
    )
    n, k = A[on], B[on]
    P0 = W0 + n[:, None] * N + k[:, None] * T
    f = np.cross(P0[t[0, 1]] - P0[t[0, 0]], P0[t[0, 2]] - P0[t[0, 0]])
    t = t if f[1] > 0 else t[:, ::-1]
    y = pool_y() + 0.0007
    for f, (a, b) in enumerate(tt):
        p, v, r = s.at(a)
        if len(p):
            V, nn, tr, V2 = plens.octa(C, p, v, r, 0, b - a, 1)
            C.rec(f, C.mesh(V, nn, None, tr, p2=V2, n2=nn), m, (I3, np.zeros(3)), group=group)
        ev = [e for e in s.ev if a - 1.3 < e[0] < a]
        H, gx, gy = golf.rings(n, k, a, ev) if ev else (0 * n, 0 * n, 0 * n)
        P = P0 + UP * (y + H)[:, None] * 1.0
        nn = UP - gx[:, None] * N - gy[:, None] * T
        C.rec(
            f,
            C.mesh(P, nn / np.linalg.norm(nn, axis=1, keepdims=True), None, t),
            w,
            (I3, np.zeros(3)),
            group=group,
        )
    print("rain: drops on the last frame", len(p), "rings", len(ev), flush=True)


if __name__ == "__main__":
    s = spray()
    print(
        "drops",
        len(s.t),
        "pool hits",
        len(s.pools),
        [round(x[0], 2) for x in s.pools[:3]],
        "mist",
        len(s.m),
    )
    for t in (-1.0, 1.0, 2.7, 3.2):
        p, v, r = s.at(t)
        print(t, len(p), "top", p[:, 1].max().round(2), "lit", sunlit(p[:200]).mean().round(2))
