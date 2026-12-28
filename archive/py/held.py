"""held.py out.mset : the ground, kerb, quay strip, coping and canal wall around the crash. Quay frame (n,T), see crash.py"""

import sys
from crash import *
from steen import *
from mset import Set, place

W0 = E0 + O  # world origin of the quay frame


def wq(n, y, t):
    return (
        W0
        + np.asarray(n, float)[..., None] * N
        + np.asarray(t, float)[..., None] * T
        + np.asarray(y, float)[..., None] * UP
    )


NR, TR = (-9.6, -1.62), (-13.2, 8.2)  # road patch in bricks
SR = (-17.6, 18.0)  # own quay strip and wall
XR, XT = (-24.0, -1.62), (-24.0, -4.6)  # bricks go on over the junction, on the city's own ground
import shots

_l = lambda p: ((p - W0) @ N, (p - W0) @ T)
WELLS = [
    (*_l(shots.HER + shots.D * 2.1 - shots.LEFT * 0.55), 2.3, 0.95, 0.026),
    (*_l(shots.C0.carpose(2.66)[1] + shots.LEFT * 0.80), 1.5, 0.55, 0.030),
    (*_l(shots.HER + shots.D * 6.4 - shots.LEFT * 0.9), 1.5, 1.05, 0.022),
    (*_l(shots.HER - shots.D * 5.5 + shots.LEFT * 0.6), 2.6, 0.9, 0.024),
]  # n, t, half length along the road, half width, depth


def well_r(n, t, k):
    a = np.asarray(n) - WELLS[k][0]
    b = np.asarray(t) - WELLS[k][1]
    d, l = shots.D, shots.LEFT
    return np.hypot(
        (a * (d @ N) + b * (d @ T)) / WELLS[k][2], (a * (l @ N) + b * (l @ T)) / WELLS[k][3]
    ) + 0.30 * fbm(n * 1.15, t * 1.15, 90 + k, 3)


KLINKER = lin(
    np.array(
        [
            [96, 70, 64],
            [86, 64, 64],
            [108, 78, 66],
            [78, 64, 65],
            [92, 74, 70],
            [116, 84, 70],
            [70, 58, 60],
            [100, 66, 58],
        ]
    )
    / 255.0
)


def gameground():
    import hoogte

    c = np.array([wq(n, 0, t)[[0, 2]] for n in (-26, 2) for t in (-26, 20)])
    return hoogte.Ground(
        c[:, 0].min() - 1,
        c[:, 1].min() - 1,
        c[:, 0].max() + 1,
        c[:, 1].max() + 1,
        cell=0.05,
        folders=("grond", "stoepen"),
    )


def bump(n, t):
    """the simulated road (crash.bumps) plus settling, ruts and dips a wheel never notices"""
    return bumps(n, t) * np.clip((-KERB - n) / 0.6, 0, 1) + 0.0035 * fbm(n * 1.3, t * 1.3, 3, 3)


def dips(n, t):
    """where water stands: depth of the pool above the road, metres"""
    a = fbm(n * 0.42 + 3.1, t * 0.30 - 1.7, 11, 3)
    b = fbm(n * 0.9, t * 0.9, 5, 2)
    return 0.020 * np.clip(a - 0.16, 0, 1) + 0.004 * b * np.clip(a, 0, 1)


def road_y(n, t, G=None):
    y = ROAD + bump(n, t)
    if G is not None:  # meet the rest of the street at the north and west ends
        W = wq(n, 0 * n, t)
        g = G.at(W[..., 0], W[..., 2])
        g = np.where(np.isnan(g) | (g > -0.02), ROAD, g)
        k = np.clip((t - 4.5) / 3.2, 0, 1)
        k = np.maximum(k, np.clip((-7.6 - n) / 1.8, 0, 1))
        k = np.maximum(k, np.clip((-10.8 - t) / 2.2, 0, 1))
        k = k * k * (3 - 2 * k)
        y = y * (1 - k) + (g - 0.004) * k
    if G is not None:
        ext = ~core(n, t)
        W = wq(n, 0 * n, t)
        g = G.at(W[..., 0], W[..., 2])
        y = np.where(
            ext, np.nan_to_num(g, nan=ROAD) - 0.004 + 0.0022 * fbm(n * 1.3, t * 1.3, 3, 3), y
        )
        for k, (a, b, _, _, dp) in enumerate(WELLS):
            r = well_r(n, t, k)
            m = np.clip((1.55 - r) / 0.5, 0, 1)
            m = m * m * (3 - 2 * m)
            q = wq(np.array([a]), np.zeros(1), np.array([b]))
            pl = float(G.at(q[0, 0], q[0, 2])) - 0.004
            y = y * (1 - m) + pl * m - dp * np.clip(1 - r * r, 0, 1)
    return y


def core(n, t):
    return (np.asarray(n) > NR[0]) & (np.asarray(t) > TR[0])


_tracks = []


def tracks():
    """per tyre: the times, and the ground points under it while the wheels are locked"""
    if not _tracks:
        for j, x in enumerate((0.752, -0.752, 0.752, -0.752)):
            z = 1.38 if j < 2 else -1.38
            K = np.arange(2.66 if j > 1 else 2.60, 3.46, 0.004)
            P = np.array(
                [(lambda R, p: R @ np.array([x, 0, z]) + p - W0)(*shots.C0.carpose(k)) for k in K]
            )
            _tracks.append((K, P @ N, P @ T))
    return _tracks


def marks(n, t, when=False):
    """0..1 where the locked tyres slid, for points (n,t); and when they came by"""
    n = np.asarray(n, float)
    t = np.asarray(t, float)
    m = np.zeros(n.shape)
    T0_ = np.full(n.shape, 99.0)
    S_ = np.zeros(n.shape)
    for j, (K, a, b) in enumerate(tracks()):
        s = 0.0
        near = (n > a.min() - 0.3) & (n < a.max() + 0.3) & (t > b.min() - 0.3) & (t < b.max() + 0.3)
        for i in range(len(K) - 1):
            d = np.array([a[i + 1] - a[i], b[i + 1] - b[i]])
            l = np.hypot(*d)
            if l < 1e-6:
                continue
            q = near & (np.abs(n - a[i]) < 0.3) & (np.abs(t - b[i]) < 0.3)
            if q.any():
                u = ((n[q] - a[i]) * d[0] + (t[q] - b[i]) * d[1]) / l
                v = ((n[q] - a[i]) * -d[1] + (t[q] - b[i]) * d[0]) / l
                av = np.abs(v)
                rib = 0.74 + 0.26 * np.cos(av * 2 * np.pi / 0.052)
                w_ = np.clip((0.108 - av) / 0.016, 0, 1) * np.maximum(
                    rib, np.clip((av - 0.066) / 0.02, 0, 1)
                )  # three grooves, heavy shoulders
                f = (
                    min(1.0, (K[i] - K[0]) / 0.22)
                    * (0.90 if j < 2 else 1.0)
                    * (0.86 + 0.14 * np.sin(s * 7.0 + j))
                )
                on = (u >= -0.012) & (u <= l + 0.012)
                o = m[q]
                m[q] = np.where(on, np.maximum(o, w_ * f), o)
                o = T0_[q]
                T0_[q] = np.where(on & (av < 0.12), np.minimum(o, K[i]), o)
            s += l
    m = m * (0.86 + 0.34 * fbm(n * 5, t * 5, 97, 2) + 0.20 * fbm(n * 31, t * 31, 98, 2))
    return (np.clip(m, 0, 1), T0_) if when else np.clip(m, 0, 1)


NA = False
CATCH = None


def fine(P, k, mu=9, mv=7, ku=5, kv=3):
    """bricks k with a finer grid on top, so that a mark can cross a brick; same surface. X: (vertices, anything)"""
    a = np.r_[0, 1, np.linspace(2, mu - 3, (mu - 5) * ku + 1), mu - 2, mu - 1]
    b = np.r_[0, 1, np.linspace(2, mv - 3, (mv - 5) * kv + 1), mv - 2, mv - 1]
    G = P.reshape(-1, mu, mv, P.shape[1])[k]
    i = np.minimum(a.astype(int), mu - 2)
    u = (a - i)[None, :, None, None]
    G = G[:, i] * (1 - u) + G[:, i + 1] * u
    i = np.minimum(b.astype(int), mv - 2)
    u = (b - i)[None, None, :, None]
    G = G[:, :, i] * (1 - u) + G[:, :, i + 1] * u
    return G.reshape(-1, P.shape[1]), len(a), len(b)


def lay_(S, P, uv, tr, ix, paint, m, BR):
    """bricks; where the locked tyres went the film of water is gone and rubber lies on the stone"""
    if not NA:
        S.put(S.mesh(P, None, uv, tr, paint=paint), m)
        return
    q = P - W0
    mk, _ = marks(q @ N, q @ T, True)
    nb = ix.max() + 1
    top = np.zeros(nb)
    np.maximum.at(top, ix, mk)
    hot = np.flatnonzero(top > 0.03)
    b = ix[tr[:, 0]]
    t = tr[top[b] <= 0.03]
    v, i = np.unique(t, return_inverse=True)
    S.put(S.mesh(P[v], None, uv[v], i.reshape(-1, 3), paint=paint[v]), m)
    if not len(hot):
        return
    X, mu, mv = fine(np.c_[P, uv, paint], hot)
    p, w_, c = X[:, :3], X[:, 3:5], X[:, 5:].copy()
    g = np.arange(mu * mv).reshape(mu, mv)
    f = np.stack(
        [g[:-1, :-1], g[1:, :-1], g[1:, 1:], g[:-1, :-1], g[1:, 1:], g[:-1, 1:]], -1
    ).reshape(-1, 3)
    a, b_, c_ = (p[f[len(f) // 2]][k] for k in range(3))
    f = f if np.cross(b_ - a, c_ - a)[1] > 0 else f[:, ::-1]
    tri = (f[None] + (np.arange(len(hot)) * mu * mv)[:, None, None]).reshape(-1, 3)
    q = p - W0
    mk, wh = marks(q @ N, q @ T, True)
    u = (0.95 * mk**0.55)[:, None]
    g_ = c[:, :3].mean(1, keepdims=True) * np.array([0.96, 1.0, 1.05])
    z = np.clip(mk * 4, 0, 1)[:, None] * 0.95
    c[:, :3] = (c[:, :3] * (1 - z) + g_ * z) * (1 - u) + np.array([0.017, 0.018, 0.0195]) * u
    c[:, 3] = c[:, 3] * 0.6 + 0.80 * mk**0.65
    nn = vnormals(p, tri)
    cl = np.digitize(mk[tri].mean(1), (0.22, 0.52))
    wb = wh.reshape(len(hot), -1).min(1)[np.repeat(np.arange(len(hot)), len(f))]
    for k in range(3):
        if (cl == k).any():
            v, i = np.unique(tri[cl == k], return_inverse=True)
            S.put(
                S.mesh(p[v], nn[v], w_[v], i.reshape(-1, 3), paint=c[v]), BR(**RUBBER, sw=GLOSS[k])
            )
    if CATCH is not None:
        CATCH.append(dict(p=p, n=nn, uv=w_, tri=tri, c=c, cl=cl, when=wb))
    print("bricks with rubber", len(hot), "most %.2f" % mk.max(), flush=True)


RUBBER = dict(cc=0.0, r=0.15, bior=1.33, ns=0.25)
GLOSS = (1.0, 0.38, 0.07)  # how much a stone still shines under a trace, a film, a layer of rubber


def build(S, full=True):
    rng = np.random.default_rng(7)
    G = gameground()
    klei_c, klei_h = klei(rng)
    nx, ny = nrm(klei_h, 1.5)
    ta = S.image((klei_c * 255).astype("u1"), 92, key="klei", lo=512)
    tn = S.normal(nx, ny, key="klein") if full else 0
    BR = lambda **k: S.mat(
        **{
            **dict(a=[1, 1, 1], r=0.62, ta=ta, tn=tn, uv=2.0, ns=0.8, cc=1.0, cr=0.16, cior=1.33),
            **k,
        }
    )
    m_road = BR(cr=0.13)
    m_wall = BR(cr=0.34, cc=0.55, r=0.78)
    # ---- road bricks
    c, a = herring(XR[0], NR[1], XT[0], TR[1])
    W = wq(c[:, 0], 0 * c[:, 0], c[:, 1])
    l = G.l[
        np.clip(((W[:, 2] - G.z0) / G.cell).astype(int), 0, G.h - 1),
        np.clip(((W[:, 0] - G.x0) / G.cell).astype(int), 0, G.w - 1),
    ]
    co = core(*c.T)
    west = c[:, 0] < -5.3
    gy = G.at(W[:, 0], W[:, 2])
    ok = np.where(co, ~west | (l == 0), (l == 0) & (gy < -0.045) & (c[:, 1] < XT[1]))
    c, a = c[ok], a[ok]
    # worn edge of the patch: drop bricks one by one so no straight cut shows
    n, t = c.T
    y = road_y(n, t, G)
    e = 1e-2
    gn = (road_y(n + e, t, G) - road_y(n - e, t, G)) / (2 * e)
    gt = (road_y(n, t + e, G) - road_y(n, t - e, G)) / (2 * e)
    up = UP - gn[:, None] * N - gt[:, None] * T
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    ax = np.cos(a)[:, None] * N + np.sin(a)[:, None] * T
    ax -= np.einsum("ij,ij->i", ax, up)[:, None] * up
    ax /= np.linalg.norm(ax, axis=1, keepdims=True)
    ay = np.cross(up, ax)
    L = 0.218 - 0.0065 + rng.normal(0, 0.0012, len(c))
    B = 0.0545 - 0.0050 + rng.normal(0, 0.0007, len(c))
    P, uv, tr, ix = bricks(wq(n, y, t), ax, ay, up, L, B, rng)
    k = rng.integers(0, len(KLINKER), len(c))
    col = KLINKER[k] * (1 + rng.normal(0, 0.11, len(c)))[:, None]
    patch = 1 + 0.22 * fbm(n * 0.7, t * 0.7, 21, 3)
    col = col * patch[:, None] * 1.02
    dark = np.exp(-(((np.abs(n + 4.0 + 0.35 * t * 0) - 0.78) / 0.33) ** 2)) * 0.18
    col *= (1 - dark)[:, None]
    ro = 0.10 * fbm(n * 1.1, t * 1.1, 31, 3) + rng.normal(0, 0.05, len(c))
    CV = col[ix]
    RV = ro[ix]
    lay_(S, P, uv, tr, ix, np.c_[np.clip(CV, 0, 1), RV], m_road, BR)
    print("road bricks", len(c), "tris", len(tr))

    # bed between the bricks, and the pools: horizontal water that the higher bricks stick out of
    def sheet(n0, n1, t0, t1, s, f):
        A = np.arange(n0, n1 + s / 2, s)
        B_ = np.arange(t0, t1 + s / 2, s)
        X, Y = np.meshgrid(A, B_, indexing="ij")
        y, keep = f(X, Y)
        i = np.arange(X.size).reshape(X.shape)
        q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, :-1], i[1:, 1:], i[:-1, 1:]], -1)
        k = keep[:-1, :-1] | keep[1:, :-1] | keep[1:, 1:] | keep[:-1, 1:]
        q = q[k].reshape(-1, 3)
        P = wq(X, y, Y).reshape(-1, 3)
        f_ = np.cross(P[q[0, 1]] - P[q[0, 0]], P[q[0, 2]] - P[q[0, 0]])
        q = q if f_[1] > 0 else q[:, ::-1]
        u, inv = np.unique(q, return_inverse=True)
        return P[u], np.stack([X, Y], -1).reshape(-1, 2)[u], inv.reshape(-1, 3)

    def lay(X, Y):
        W = wq(X, 0 * X, Y)
        return G.l[
            np.clip(((W[..., 2] - G.z0) / G.cell).astype(int), 0, G.h - 1),
            np.clip(((W[..., 0] - G.x0) / G.cell).astype(int), 0, G.w - 1),
        ]

    def gh(X, Y):
        W = wq(X, 0 * X, Y)
        return np.nan_to_num(G.at(W[..., 0], W[..., 2]), nan=9.0)

    def bed(X, Y):
        return road_y(X, Y, G) - 0.0085, np.where(
            core(X, Y),
            (X > -5.3) | (lay(X, Y) == 0),
            (lay(X, Y) == 0) & (gh(X, Y) < -0.045) & (Y < XT[1] + 0.1),
        )

    P, uv, tr = sheet(XR[0] - 0.05, NR[1] + 0.08, XT[0] - 0.05, TR[1] + 0.05, 0.10, bed)
    S.put(
        S.mesh(P, None, uv, tr),
        S.mat(a=[0.030, 0.025, 0.020], r=0.75, tn=tn, uv=2.0, cc=0.7, cr=0.25, cior=1.33),
    )

    def pool(X, Y):
        d = dips(X, Y)
        y0 = ROAD + 0.0035 * fbm(X * 0.25, Y * 0.25, 2, 1)
        y = y0 + d - 0.0135
        e = np.minimum(np.minimum(X - NR[0], NR[1] + 0.1 - X), np.minimum(Y - TR[0], 3.9 - Y))
        return y, (d > 0.0012) & (e > 0.4) & ((X > -5.3) | (lay(X, Y) == 0))

    P, uv, tr = sheet(NR[0], NR[1] + 0.1, TR[0], TR[1], 0.05, pool)
    S.put(S.mesh(P, None, uv, tr), S.mat(a=[0.016, 0.014, 0.012], r=0.0, bior=1.33))
    for k, (a_, b_, la, lb, dp) in enumerate(WELLS):
        q = wq(np.array([a_]), np.zeros(1), np.array([b_]))
        pl = float(G.at(q[0, 0], q[0, 2])) - 0.004 - 0.0042
        R_ = max(la, lb) + 0.5
        P, uv, tr = sheet(
            a_ - R_,
            a_ + R_,
            b_ - R_,
            b_ + R_,
            0.04,
            lambda X, Y: (pl + 0 * X, (well_r(X, Y, k) < 1.12) & (lay(X, Y) == 0)),
        )
        S.put(S.mesh(P, None, uv, tr), S.mat(a=[0.016, 0.014, 0.012], r=0.0, bior=1.33))

    # ---- kerb stones along the road, strip of bricks, coping stones
    def stones(t0, t1, n0, n1, y, l0, l1, face, seed, tone, down, dn=0.0):
        r = np.random.default_rng(seed)
        P = []
        U = []
        Tt = []
        C = []
        o = 0
        t = t0
        W = n1 - n0
        while t < t1:
            Ls = min(r.uniform(l0, l1), t1 - t + 0.01)
            nu_, nv_ = 26, 12
            u = np.linspace(0, 1, nu_)
            v = np.linspace(0, 1, nv_)
            u = np.r_[0, 0, 0.006 / Ls, u[1:-1], 1 - 0.006 / Ls, 1, 1]
            v = np.r_[0, 0, 0.010 / W, v[1:-1], 1 - 0.010 / W, 1, 1]
            A, B_ = np.meshgrid(u, v, indexing="ij")
            Z = np.zeros_like(A)
            R_ = 0.008
            Z[1], Z[-2], Z[:, 1], Z[:, -2] = -R_, -R_, -R_, -R_
            Z[0] = Z[-1] = -down
            Z[:, 0] = -down
            Z[:, -1] = -down
            edge = (Z < 0) & (Z > -down * 0.9)
            X = n0 + B_ * W
            Y = t + 0.003 + A * (Ls - 0.006)
            w = 0.004 * fbm(X * 7, Y * 7, seed, 3) + 0.0016 * fbm(X * 40, Y * 40, seed + 1, 2)
            bite = np.clip(fbm(X * 9 + 3, Y * 9, seed + 2, 3) - 0.28, 0, 1) * 0.045 * edge
            Z = np.where(Z > -down * 0.9, Z + w - bite, Z)
            X = X + np.where(B_ > 0.98, -1, np.where(B_ < 0.02, 1, 0)) * (
                bite * 0.9 + 0.0015 * fbm(Y * 18, Z * 0 + 1, seed, 3)
            )
            Y = Y + np.where(A > 0.99, -1, np.where(A < 0.01, 1, 0)) * bite * 0.4
            tl = r.normal(0, 0.004, 2)
            Z = Z + (B_ - 0.5) * W * tl[0] + (A - 0.5) * Ls * tl[1] * 0.6 + r.normal(0, 0.0025)
            P.append(wq(X + dn, y + Z, Y).reshape(-1, 3))
            U.append(
                np.stack(
                    [Y + r.random() * 5, X + np.where(B_ > 0.5, -1, 1) * Z + r.random() * 5], -1
                ).reshape(-1, 2)
            )
            i = np.arange(A.size).reshape(A.shape) + o
            q = np.stack(
                [i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, :-1], i[1:, 1:], i[:-1, 1:]], -1
            ).reshape(-1, 3)
            Tt.append(q)
            o += A.size
            g = (
                tone
                * (1 + r.normal(0, 0.09))
                * (1 + 0.16 * fbm(X * 5, Y * 5, seed + 3, 4))[..., None]
            )
            moss = (
                np.clip(
                    fbm(X * 3, Y * 3, seed + 5, 3) * 1.6 - 0.35 + np.clip(-Z * 9, 0, 0.6), 0, 1
                )[..., None]
                * 0.75
            )
            C.append((g * (1 - moss) + np.array([0.030, 0.042, 0.012]) * moss).reshape(-1, 3))
            t += Ls
        P, U, Tt, C = map(np.concatenate, (P, U, Tt, C))
        f = np.cross(P[Tt[0][1]] - P[Tt[0][0]], P[Tt[0][2]] - P[Tt[0][0]])
        Tt = Tt if f[1] > 0 else Tt[:, ::-1]
        return P, U, Tt, C

    m_st = S.mat(a=[1, 1, 1], r=0.55, ta=ta, tn=tn, uv=1.6, ns=0.6, cc=1.0, cr=0.15, cior=1.33)
    P, U, Tt, C = stones(
        *SR,
        -KERB - 0.17,
        -KERB + 0.02,
        STRIP,
        0.75,
        1.15,
        0,
        41,
        lin(np.array([128, 126, 122]) / 255.0),
        0.17,
    )
    S.put(S.mesh(P, None, U, Tt, paint=C), m_st)
    P, U, Tt, C = stones(
        *SR,
        -0.50,
        0.045,
        STRIP + 0.004,
        0.85,
        1.45,
        0,
        43,
        lin(np.array([112, 114, 117]) / 255.0),
        0.215,
    )
    S.put(S.mesh(P, None, U, Tt, paint=C), m_st)
    # strip: half-brick bond along the quay
    p = 0.0545
    rows = np.arange(-KERB + 0.02 + p / 2, -0.50, p)
    cc = []
    for i, n_ in enumerate(rows):
        q = np.arange(SR[0] + (i % 2) * 0.109, SR[1], 0.218)
        cc.append(np.stack([np.full(len(q), n_), q], 1))
    c = np.concatenate(cc)
    n, t = c.T
    y = STRIP + 0.004 * fbm(n * 1.7, t * 1.1, 51, 3) - 0.003
    up = np.tile(UP, (len(c), 1))
    ax = np.tile(T, (len(c), 1))
    ay = np.cross(up, ax)
    P, uv, tr, ix = bricks(
        wq(n, y, t), ax, ay, up, 0.2115 + rng.normal(0, 0.001, len(c)), 0.0495, rng, tilt=0.016
    )
    col = (
        KLINKER[rng.integers(0, len(KLINKER), len(c))]
        * (1.12 + rng.normal(0, 0.12, len(c)))[:, None]
    )
    mo = np.clip(fbm(n * 2.2, t * 1.3, 61, 3) * 1.7 - 0.45, 0, 0.8)[:, None]
    col = col * (1 - mo) + np.array([0.035, 0.045, 0.016]) * mo
    lay_(
        S,
        P,
        uv,
        tr,
        ix,
        np.c_[np.clip(col[ix], 0, 1), (rng.normal(0, 0.06, len(c)))[ix]],
        BR(cr=0.2, cc=0.8),
        BR,
    )
    P, uv, tr = sheet(
        -KERB, -0.48, *SR, 0.12, lambda X, Y: (STRIP - 0.010 + 0 * X, np.ones_like(X, bool))
    )
    S.put(S.mesh(P, None, uv, tr), S.mat(a=[0.032, 0.030, 0.018], r=0.8, tn=tn, uv=2.0))
    # ---- canal wall: cross bond, leaning out a little, older towards the water
    h = 0.0615
    ys = np.arange(-0.232, -3.1, -h)
    cc = []
    ln = []
    for i, y in enumerate(ys):
        if i % 2:
            q = np.arange(SR[0], SR[1], 0.112)
            cc.append(np.stack([np.full(len(q), y - h / 2), q + 0.028], 1))
            ln.append(np.full(len(q), 0.1035))
        else:
            q = np.arange(SR[0] + (0.112 if i % 4 else 0), SR[1], 0.224)
            cc.append(np.stack([np.full(len(q), y - h / 2), q], 1))
            ln.append(np.full(len(q), 0.2145))
    c = np.concatenate(cc)
    ln = np.concatenate(ln)
    y, t = c.T
    d = 0.018 * fbm(t * 0.35, y * 0.8, 71, 2) + 0.010 * fbm(t * 1.7, y * 2.2, 72, 2)
    miss = (fbm(t * 1.1, y * 3.0, 73, 3) > 0.50) | (rng.random(len(c)) < 0.004)
    d = d - miss * rng.uniform(0.03, 0.09, len(c))
    up = np.tile(N, (len(c), 1))
    ax = np.tile(T, (len(c), 1))
    ay = np.tile(UP, (len(c), 1))
    P, uv, tr, ix = bricks(
        wq(d, y, t),
        ax,
        ay,
        up,
        ln + rng.normal(0, 0.0015, len(c)),
        0.0505 + rng.normal(0, 0.0008, len(c)),
        rng,
        depth=0.030,
        round_=0.0050,
        chip=0.0036,
        tilt=0.014,
        lift=0.0028,
        warp=0.0016,
    )
    ORG = lin(
        np.array(
            [
                [118, 74, 60],
                [102, 64, 56],
                [128, 86, 68],
                [92, 62, 58],
                [110, 82, 70],
                [84, 58, 54],
                [134, 98, 78],
            ]
        )
        / 255.0
    )
    col = ORG[rng.integers(0, len(ORG), len(c))] * (1.0 + rng.normal(0, 0.13, len(c)))[:, None]
    # weather: soot and damp streaks, lime, moss, and the green-black band of the waterline
    st = np.clip(fbm(t * 2.6, y * 0.35, 81, 4) * 1.5 - 0.1, 0, 1) * 0.45
    col *= (1 - st)[:, None]
    li = np.clip(fbm(t * 1.9 + 5, y * 0.8, 82, 4) * 2.1 - 0.85, 0, 0.75)[:, None]
    col = col * (1 - li) + np.array([0.36, 0.34, 0.30]) * li
    mo = np.clip(
        fbm(t * 1.5, y * 1.6, 83, 4) * 1.8
        - 0.35
        + np.clip((y + 0.75) * 0.5, 0, 0.3)
        + np.clip((-1.55 - y) * 0.9, 0, 0.7),
        0,
        0.92,
    )[:, None]
    mc = np.array([0.036, 0.052, 0.013]) * (1 + 0.6 * fbm(t * 9, y * 9, 84, 2))[:, None]
    col = col * (1 - mo) + mc * mo
    wl = np.clip((WATER + 0.34 + 0.07 * fbm(t * 1.3, 0 * t, 85, 3) - y) / 0.10, 0, 1)[:, None]
    col = col * (1 - wl) + np.array([0.010, 0.013, 0.006]) * wl
    ro = -0.25 * wl[:, 0] + 0.05 * fbm(t * 3, y * 3, 86, 2)
    S.put(S.mesh(P, None, uv, tr, paint=np.c_[np.clip(col[ix], 0, 1), ro[ix]]), m_wall)
    print("wall bricks", len(c))
    tt = np.arange(SR[0], SR[1] + 0.11, 0.22)
    yy = np.arange(-0.20, -3.2, -0.12)
    X, Y = np.meshgrid(tt, yy, indexing="ij")
    dd = (
        0.018 * fbm(X * 0.35, Y * 0.8, 71, 2)
        + 0.010 * fbm(X * 1.7, Y * 2.2, 72, 2)
        - 0.0105
        - 0.01 * np.clip(fbm(X * 1.1, Y * 3.0, 73, 3) - 0.45, 0, 1)
    )
    P = wq(dd, Y, X).reshape(-1, 3)
    i = np.arange(X.size).reshape(X.shape)
    q = np.stack(
        [i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, :-1], i[1:, 1:], i[:-1, 1:]], -1
    ).reshape(-1, 3)
    f = np.cross(P[q[0, 1]] - P[q[0, 0]], P[q[0, 2]] - P[q[0, 0]])
    q = q if f @ N > 0 else q[:, ::-1]
    mc = (
        lin(np.array([128, 120, 108]) / 255.0) * (0.55 + 0.25 * fbm(X * 2, Y * 2, 91, 4))[..., None]
    )
    wl = np.clip((WATER + 0.32 - Y) / 0.1, 0, 1)[..., None]
    mo = np.clip(
        fbm(X * 1.5, Y * 1.6, 83, 4) * 1.8 - 0.2 + np.clip((-1.55 - Y) * 0.9, 0, 0.7), 0, 0.95
    )[..., None]
    mc = mc * (1 - mo) + np.array([0.030, 0.045, 0.012]) * mo
    mc = mc * (1 - wl) + np.array([0.008, 0.010, 0.005]) * wl
    S.put(
        S.mesh(P, None, np.stack([X, Y], -1).reshape(-1, 2), q, paint=mc.reshape(-1, 3)),
        S.mat(a=[1, 1, 1], r=0.9, ta=ta, tn=tn, uv=1.7),
    )


if __name__ == "__main__":
    NA = "na" in sys.argv[2:]
    S = Set()
    build(S)
    S.save(sys.argv[1])
