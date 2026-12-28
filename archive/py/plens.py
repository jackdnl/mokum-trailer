"""plens.py: the simulated water as render data: surface (dark body, thin sheets, aerated white), spray, foam. World metres."""

import sys
from clip import *
import plons
from scipy.spatial import cKDTree


def wd(X):
    return W0 + X[:, :1] * N + X[:, 1:2] * UP - X[:, 2:3] * T


def vd(V):
    return V[:, :1] * N + V[:, 1:2] * UP - V[:, 2:3] * T


class Splash:
    def __init__(s, run="w05"):
        s.dir = f"{ROOT}sim/{run}/"
        s.k = sorted(
            int(x[1:5]) for x in os.listdir(s.dir) if x.startswith("w") and x.endswith(".bin")
        )
        s.c = {}
        s.t0 = float(open(s.dir + "t0.txt").read())
        s.car_t = []
        s.car = []
        for k in s.k:
            b = open(f"{s.dir}w{k:04d}.bin", "rb").read(24 + 112)
            c = np.frombuffer(b, "<f8", 14, 24)
            s.car_t.append(c[0])
            s.car.append(c[1:14])
        s.car_t = np.array(s.car_t)
        s.car = np.array(s.car)

    def at(s, t):
        """the output nearest to car time t"""
        k = int(np.argmin(np.abs(s.car_t - (t - s.t0))))
        if k not in s.c:
            s.c = (
                {k: plons.Water(f"{s.dir}w{s.k[k]:04d}.bin")}
                if len(s.c) > 3
                else {**s.c, k: plons.Water(f"{s.dir}w{s.k[k]:04d}.bin")}
            )
        return s.c[k]

    def carpose(s, t):
        """car space (ground origin) -> world, from the water run; Hermite between outputs"""
        u = np.clip(t - s.t0, s.car_t[0], s.car_t[-1])
        i = int(np.clip(np.searchsorted(s.car_t, u) - 1, 0, len(s.car_t) - 2))
        h = s.car_t[i + 1] - s.car_t[i]
        x = (u - s.car_t[i]) / h
        a, b = s.car[i], s.car[i + 1]
        X = (
            a[:3] * (2 * x**3 - 3 * x * x + 1)
            + b[:3] * (3 * x * x - 2 * x**3)
            + a[7:10] * h * (x**3 - 2 * x * x + x)
            + b[7:10] * h * (x**3 - x * x)
        )
        q = b[3:7] * np.sign(a[3:7] @ b[3:7])
        Q = slerp(a[3:7], q, x)
        R = plons.M.T @ qmat(Q)
        p = plons.M.T @ X + W0
        return R, p - R @ CG


def slerp(a, b, x):
    d = min(1.0, float(a @ b))
    o = np.arccos(d)
    return a if o < 1e-6 else (np.sin((1 - x) * o) * a + np.sin(x * o) * b) / np.sin(o)


def thickness(p, n, d=(0.02, 0.04, 0.06, 0.09, 0.12, 0.16, 0.20, 0.26, 0.32)):
    """how much water lies under each vertex, metres (far = more than the last step)"""
    tr = cKDTree(p)
    out = np.full(len(p), 1.0, "f4")
    todo = np.arange(len(p))
    for i, q in enumerate(d):
        r = max(0.03, 0.45 * (q - (d[i - 1] if i else 0)) + 0.012)
        dist, j = tr.query(p[todo] - n[todo] * q, distance_upper_bound=r, workers=2)
        ok = np.isfinite(dist)
        hit = np.zeros(len(todo), bool)
        hit[ok] = np.einsum("ij,ij->i", n[j[ok]], n[todo[ok]]) < -0.25
        out[todo[hit]] = q
        todo = todo[~hit]
    return out


OCT_T = np.array(
    [[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]]
)
OCT_V = np.array([[1, 0, 0], [-1, 0, 0], [0, 0, -1], [0, 0, 1], [0, 1, 0], [0, -1, 0]], float)


def octa(C, p, v, r, dt0, dt1, seed=0):
    """droplets as small octahedra with ball normals and two poses; streaks stay round"""
    g = np.random.default_rng(seed)
    n = len(p)
    ax = g.normal(size=(n, 3))
    ax /= np.linalg.norm(ax, axis=1, keepdims=True)
    an = g.random(n) * 6.28
    K = np.zeros((n, 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = (
        -ax[:, 2],
        ax[:, 1],
        ax[:, 2],
        -ax[:, 0],
        -ax[:, 1],
        ax[:, 0],
    )
    R = np.eye(3) + np.sin(an)[:, None, None] * K + (1 - np.cos(an))[:, None, None] * (K @ K)
    q = np.einsum("nij,kj->nki", R, OCT_V)
    P = p[:, None] + q * (r * 1.25)[:, None, None]
    a = (P + v[:, None] * dt0).reshape(-1, 3)
    b = (P + v[:, None] * dt1).reshape(-1, 3)
    t = (OCT_T[None] + 6 * np.arange(n)[:, None, None]).reshape(-1, 3)
    return a, q.reshape(-1, 3), t, b


TINT = [1.25, 0.55, 0.85]  # absorption per metre: green-brown canal


def lod(p, v, r, eye, fov, H, g, px0=0.45, low=0.02):
    """small far droplets: fewer and bigger, same total area"""
    d = np.linalg.norm(p - eye, axis=1)
    px = r * H / (2 * np.tan(np.radians(fov) / 2) * np.maximum(d, 0.2))
    keep = np.clip((px / px0) ** 2, low, 1)
    ok = g.random(len(p)) < keep
    return p[ok], v[ok], np.maximum(r[ok], r[ok] * px0 / np.maximum(px[ok], 1e-6))


SUNI = np.array([7.0, 4.35, 2.2])


def inside(p, cam, H, k=1.12, rest=0.12, g=None):
    """what the camera can see, plus a part of the rest for reflections"""
    e, a, fov, asp = cam
    f = np.asarray(a, float) - e
    f /= np.linalg.norm(f)
    r = np.cross(f, UP)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    d = p - e
    z = d @ f
    h = np.tan(np.radians(fov / 2)) * k
    return ((z > 0.15) & (np.abs(d @ r) < h * asp * z) & (np.abs(d @ u) < h * z)) | (
        g.random(len(p)) < rest
    )


GLOW = (4, 9, 15, 23, 34, 50)
GAIN = 0.34  # degrees from the sun; how much of the bent sunlight we keep, so that the water keeps its colour


def balls(C, f, p, v, r, dt0, dt1, group, seed):
    import onder

    g = np.random.default_rng(seed + 5)
    V, F_ = onder.ico(2)
    n = len(p)
    q = 1 + 0.16 * g.normal(size=(n, 1, 3))
    P = p[:, None] + V[None] * q * r[:, None, None]
    sp = v[:, None] * np.array([dt0, dt1])[None, :, None]
    nn = np.broadcast_to(V[None], P.shape).reshape(-1, 3)
    t = (F_[None] + len(V) * np.arange(n)[:, None, None]).reshape(-1, 3)
    C.rec(
        f,
        C.mesh(
            (P + sp[:, :1]).reshape(-1, 3), nn, None, t, p2=(P + sp[:, 1:]).reshape(-1, 3), n2=nn
        ),
        C.mat(a=[1, 1, 1], r=0.0, ior=1.333, tr=1.0, sa=[0.05, 0.02, 0.03]),
        (I3, np.zeros(3)),
        group=group,
    )


def put_drops(C, f, p, v, r, dt0, dt1, eye, group=1, seed=0, vis=1.0, big=None):
    """drops: sky and sun as a pale ball, and the sunlight they bend forward, which makes them flare up close to the sun"""
    import spat

    if not len(p):
        return
    g = np.random.default_rng(seed + 91)
    d = p - eye
    far = np.linalg.norm(d, axis=1)
    if big is not None:  # close to the lens a drop is a ball of clear water
        px = r * big[1] / (2 * np.tan(np.radians(big[0]) / 2) * np.maximum(far, 0.05))
        m = px > 3.2
        if m.any():
            balls(
                C, f, p[m], v[m], np.minimum(r[m], r[m] * 14 / px[m]) * 0.8, dt0, dt1, group, seed
            )
            p, v, r, d, far = p[~m], v[~m], r[~m], d[~m], far[~m]
        if not len(p):
            return
    d = d / far[:, None]
    th = np.degrees(np.arccos(np.clip(d @ spat.SUN, -1, 1)))
    k = np.searchsorted(GLOW, th)
    hot = g.random(len(p)) < 0.22
    for b in range(len(GLOW) + 1):
        for h in (0, 1):
            m = (k == b) & (hot == bool(h))
            if not m.any():
                continue
            c = np.cos(np.radians((2.5, 6.5, 12, 19, 28, 42, 75)[b]))
            e = (
                SUNI
                * (0.6 * spat.hg(c, 0.6) + 0.4 * spat.hg(c, 0.88))
                * vis
                * GAIN
                * (2.6 if h else 0.55)
                if b < len(GLOW)
                else np.zeros(3)
            )
            mat = C.mat(
                a=[0.80, 0.82, 0.84],
                r=0.5,
                dt=0.5,
                cc=1.0,
                cr=0.10,
                cior=1.333,
                e=[round(float(x), 3) for x in np.minimum(e, [8.0, 4.7, 2.0])],
            )
            A, n, t, B = octa(C, p[m], v[m], r[m], dt0, dt1, seed + b * 2 + h)
            C.rec(f, C.mesh(A, n, None, t, p2=B, n2=n), mat, (I3, np.zeros(3)), group=group)


EARLY = ()  # extra pockets in the first instants


class Haze:
    """the finest spray: pockets that leave the crown with the drops, brake in the air, grow and thin out. Fixed paths, so nothing flickers"""

    def __init__(s, spl, seed=6):
        from scipy.cluster.vq import kmeans2

        g = np.random.default_rng(seed)
        s.L = []
        for t0, k in EARLY + (
            (4.13, 5),
            (4.18, 7),
            (4.24, 9),
            (4.31, 10),
            (4.39, 11),
            (4.48, 11),
            (4.60, 10),
            (4.74, 8),
            (4.90, 7),
            (5.08, 6),
        ):
            w_ = spl.at(t0)
            q = w_.spray
            P = wd(q[:, :3])
            V = vd(q[:, 3:6])
            new = np.flatnonzero(P[:, 1] > WATER + 0.15)
            new = new[g.permutation(len(new))[:6000]]
            c, l = kmeans2(P[new], k, seed=int(g.integers(1e6)), minit="++")
            for j in range(k):
                m = new[l == j]
                if len(m) > 25:
                    sp = P[m].std(0).mean()
                    s.L.append(
                        (
                            t0,
                            P[m].mean(0),
                            V[m].mean(0),
                            sp,
                            len(m) / 6000 * k,
                            int(g.integers(1000)),
                            g.uniform(-0.8, 0.8),
                        )
                    )
        print("haze pockets", len(s.L), flush=True)

    def put(s, C, f, a, b, eye, k=1.0):
        import spat

        for t0, p, v, sp, n, sd, ro in s.L:
            u = a - t0
            if u <= 0:
                continue
            tau = 0.30
            q = (
                p
                + v * tau * (1 - np.exp(-u / tau))
                - UP * 0.35 * max(0, u - 0.25) ** 1.4
                + (N * 0.25 - T * 0.10) * u
            )
            r = (0.35 * sp + 0.10) + 0.75 * (1 - np.exp(-u * 2.1)) * (0.6 + 0.4 * sp)
            ext = (
                k
                * min(1, u / 0.07)
                * 0.50
                * min(1.6, n) ** 0.5
                * np.exp(-u * 1.75)
                * (0.45 / r) ** 1.2
            )
            if q[1] < WATER + r * 0.25 or ext < 0.012:
                q = np.array([q[0], max(q[1], WATER + r * 0.25), q[2]])
            if ext >= 0.012:
                C.mist(
                    f,
                    q,
                    [r * 1.05, r * 0.9, r * 1.05],
                    ext,
                    np.minimum(spat.haze(q, eye)[0], [4.2, 2.75, 1.5])
                    * np.array([0.58, 0.66, 0.80]),
                    travel=v * np.exp(-u / tau) * (b - a),
                    roll=ro + u * 0.4,
                    folds=0.50,
                    seed=sd,
                )


def pieces_of(P, tri):
    """loose lumps of the surface: label per vertex, litres and lowest point per lump"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(P)
    k, l = connected_components(
        coo_matrix(
            (
                np.ones(len(tri) * 2, "i1"),
                (np.r_[tri[:, 0], tri[:, 1]], np.r_[tri[:, 1], tri[:, 2]]),
            ),
            (n, n),
        ),
        directed=False,
    )
    o = P.mean(0)
    a, b, c = (P[tri[:, i]] - o for i in range(3))
    vol = np.abs(np.bincount(l[tri[:, 0]], np.einsum("ij,ij->i", a, np.cross(b, c)) / 6, k)) * 1000
    bot = np.full(k, 99.0)
    np.minimum.at(bot, l, P[:, 1] - WATER)
    return l, vol, bot


def cloud(P, V, Nn, th, tri, g, per_m2, r0, out, cap):
    """drops torn from these triangles"""
    a, b, c = (P[tri[:, i]] for i in range(3))
    ar = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    n = min(cap, int(ar.sum() * per_m2))
    if n < 1:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)
    i = g.choice(len(tri), n, p=ar / ar.sum())
    u = g.random((n, 2))
    u = np.where(u.sum(1, keepdims=True) > 1, 1 - u, u)
    w = np.c_[1 - u.sum(1), u]
    mixv = lambda X: (X[tri[i]] * w[..., None]).sum(1)
    nn = mixv(Nn)
    v = mixv(V)
    sp = np.linalg.norm(v, axis=1, keepdims=True)
    q = (
        mixv(P)
        + nn * out(g, n, np.minimum((th[tri[i]] * w).sum(1), 0.10))[:, None]
        + v / np.maximum(sp, 1e-3) * g.normal(0, 0.05, n)[:, None] * np.minimum(sp / 6, 1)
    )
    return (
        q,
        v + g.normal(size=(n, 3)) * (0.05 * sp + 0.12),
        np.clip(g.lognormal(np.log(r0), 0.5, n), 0.0012, 0.016),
    )


WALL = (
    17.50,
    18.00,
    -3.00,
    0.95,
)  # n+, T+, T-, metres over which the simulated water settles down to the canal around it


def settle(P, Nn, V):
    q = P - W0
    n, t = q @ N, q @ T
    d = np.minimum(np.minimum(WALL[0] - n, WALL[1] - t), t - WALL[2])
    k = np.clip(d / WALL[3], 0, 1)
    k = k * k * (3 - 2 * k)
    low = np.clip((0.60 - (P[:, 1] - WATER)) / 0.25, 0, 1)
    k = 1 - (1 - k) * low
    P = P.copy()
    P[:, 1] = (P[:, 1] - WATER + 0.0006) * k + WATER - 0.0006
    Nn = Nn * k[:, None] + UP * (1 - k)[:, None]
    Nn /= np.linalg.norm(Nn, axis=1, keepdims=True)
    return P, Nn, V * k[:, None]


_hz = {}


def put_water(
    C,
    spl,
    tt,
    eye=None,
    fov=30,
    H=1080,
    cap=300000,
    more=6,
    foamk=1.0,
    only=None,
    group=1,
    calm=0.045,
    cam=None,
    hazek=1.0,
    vis=1.0,
    sea=None,
):
    """tt: [(open,close)] of car time. eye(f) -> camera position for level of detail; cam(f) -> (eye, aim, fov, aspect) to leave out what is out of sight"""
    import watervlak, rimpel

    T0W = spl.t0
    dark = np.array([0.010, 0.013, 0.009])
    white = np.array([0.82, 0.85, 0.86])
    cx, cy = watervlak.ripples(size=1.3, lo=0.018, hi=0.30, slope=0.20, seed=9, spread=0)
    cz = np.sqrt(1 + cx * cx + cy * cy)
    body = C.mat(
        a=[1, 1, 1],
        r=0.0,
        bior=1.333,
        dt=0.0,
        tn=C.image(rimpel.picture(), key="rimpel"),
        **rimpel.mat(0.035),
    )
    glass = C.mat(
        a=[1, 1, 1], r=0.0, ior=1.333, tr=1.0, sa=TINT, tn=C.normal(-cx / cz, cy / cz, key="chop")
    )
    foam = C.mat(a=[0.93, 0.945, 0.95], r=0.9, dt=0.5)
    if id(spl) not in _hz:
        _hz[id(spl)] = Haze(spl)
    for f, (a, b) in enumerate(tt):
        a = max(a, T0W + 0.0045)
        b = max(a, b)  # before the first output the canal is still
        w_ = spl.at(a)
        dt = T0W + w_.t
        V_ = vd(w_.v)
        P, Nn, V_ = settle(wd(w_.p), wd(w_.n) - W0, V_)
        th = thickness(P, Nn)
        early = a < 4.055
        fo = np.clip(w_.foam * 0.05 * foamk, 0, 1) ** 0.8 * (0 if early else 1)
        up = P[:, 1] - WATER
        clear = (up > calm) | ((th < 0.3) & (up > 0.01))
        g = np.random.default_rng(5)
        e = eye(f) if eye else None
        cm = cam(f) if cam else None
        tri = w_.tri
        lab, vol, bot = pieces_of(P, tri)
        loose = (bot > 0.05) & (vol < 1.6)
        gone = loose[lab[tri[:, 0]]]
        air = up > 0.35
        DP = []
        if gone.any():
            DP.append(
                cloud(
                    P,
                    V_,
                    Nn,
                    th,
                    tri[gone],
                    g,
                    9000,
                    0.0042,
                    lambda g, n, h: -g.random(n) * h + np.abs(g.normal(0, 0.018, n)),
                    90000,
                )
            )
        rim = ~gone & air[tri].all(1)
        if rim.any():
            DP.append(
                cloud(
                    P,
                    V_,
                    Nn,
                    th,
                    tri[rim],
                    g,
                    1500,
                    0.0028,
                    lambda g, n, h: np.abs(g.normal(0, 0.045, n)) - 0.004,
                    160000,
                )
            )
        tri = tri[~gone]
        cls = clear[tri].sum(1) >= 2
        wh = fo[:, None] * 0.85
        col = dark * (1 - wh) + white * wh
        q = P - W0
        uv = np.stack([q @ N / 6.0, q @ T / 6.0], 1)
        uc = np.stack([(q @ N * 0.8 + q @ T * 0.6) / 1.3, (q[:, 1] + 0.3 * (q @ T)) / 1.3], 1)
        v, i = np.unique(tri[~cls], return_inverse=True)
        C.rec(
            f,
            C.mesh(
                P[v] + V_[v] * (a - dt),
                Nn[v],
                uv[v],
                i.reshape(-1, 3),
                paint=np.c_[col[v], wh[v] * 0.55],
                p2=P[v] + V_[v] * (b - dt),
                n2=Nn[v],
            ),
            sea(f) if sea else body,
            (I3, np.zeros(3)),
            group=group,
        )
        if cls.any():
            v, i = np.unique(tri[cls], return_inverse=True)
            C.rec(
                f,
                C.mesh(
                    P[v] + V_[v] * (a - dt),
                    Nn[v],
                    uc[v],
                    i.reshape(-1, 3),
                    p2=P[v] + V_[v] * (b - dt),
                    n2=Nn[v],
                ),
                glass,
                (I3, np.zeros(3)),
                group=group,
            )
        tr = cKDTree(P)
        # foam: the solver's bubbles near the skin, laid on the outside where the sun reaches them
        q = wd(w_.bub[:, :3])
        rb = w_.bub[:, 3].astype(float)
        nf = 0
        if len(q) and not early:
            d, j = tr.query(q, distance_upper_bound=0.13, workers=2)
            ok = np.isfinite(d)
            q, rb, j = q[ok], rb[ok], j[ok]
            q = q + Nn[j] * (np.einsum("ij,ij->i", P[j] - q, Nn[j]) + 0.004)[:, None]
            k = 3
            i = np.repeat(np.arange(len(q)), k)
            jit = g.normal(size=(len(i), 3)) * 0.022
            jit -= np.einsum("ij,ij->i", jit, Nn[j[i]])[:, None] * Nn[j[i]]
            q = q[i] + jit
            rb = rb[i] * g.uniform(1.2, 3.2, len(i))
            vb = V_[j[i]]
            if cm:
                ok = inside(q, cm, H, g=g)
                q, vb, rb = q[ok], vb[ok], rb[ok]
            if e is not None:
                q, vb, rb = lod(q, vb, rb, e, fov, H, g, 0.5)
                rb = np.minimum(
                    rb, 1.7 * np.linalg.norm(q - e, axis=1) * 2 * np.tan(np.radians(fov) / 2) / H
                )
            if len(q) > cap:
                k = cap / len(q)
                ok = g.random(len(q)) < k
                q, vb, rb = q[ok], vb[ok], rb[ok] / np.sqrt(k)
            A, n, t, B = octa(C, q, vb, rb, a - dt, b - dt, 3)
            C.rec(f, C.mesh(A, n, None, t, p2=B, n2=n), foam, (I3, np.zeros(3)), group=group)
            nf = len(q)
        S_ = w_.spray
        p = wd(S_[:, :3])
        v = vd(S_[:, 3:6])
        r = S_[:, 6].astype(float)
        if more and len(p):
            i = np.repeat(np.arange(len(p)), more)
            j = g.normal(size=(len(i), 3))
            sp = np.linalg.norm(v[i], axis=1, keepdims=True)
            age = np.clip(a - 4.08, 0.05, 1.2)
            p = np.concatenate([p, p[i] + j * (0.035 + 0.05 * age)])
            v = np.concatenate([v, v[i] + j * (0.02 * sp + 0.15)])
            r = np.concatenate([r, r[i] * g.uniform(0.25, 0.7, len(i))])
        if early:
            p, v, r = p[:0], v[:0], r[:0]
        if DP:
            p = np.concatenate([p] + [x[0] for x in DP])
            v = np.concatenate([v] + [x[1] for x in DP])
            r = np.concatenate([r] + [x[2] for x in DP])
        if len(p) and cm:
            ok = inside(p, cm, H, g=g)
            p, v, r = p[ok], v[ok], r[ok]
        if e is not None and len(p):
            p, v, r = lod(p, v, r, e, fov, H, g)
        if len(p) > cap:
            k = cap / len(p)
            ok = g.random(len(p)) < k
            p, v, r = p[ok], v[ok], r[ok] / np.sqrt(k)
        if len(p):
            put_drops(C, f, p, v, r, a - dt, b - dt, e, group, vis=vis, big=(fov, H))
        if hazek:
            _hz[id(spl)].put(C, f, a, b, e, hazek)
        print(
            "water %.3f" % a,
            "tris",
            len(tri),
            "clear %.2f" % cls.mean(),
            "foam",
            nf,
            "drops",
            len(p),
            "broken up",
            int(gone.sum()),
            flush=True,
        )
