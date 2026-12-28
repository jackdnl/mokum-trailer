"""clips.py NAME[,NAME] [at=0,24,95]: bake what moves in a shot -> clips/NAME.mset + takes/NAME.json; at= bakes only those frames"""

import sys
from shots import *
import kits, dier
from stuk import put_pieces
import deuk

LO = "lo/" if os.environ.get("LO", "1") == "1" else ""
CITY = [
    "held.mset",
    LO + "stad.mset",
    LO + "spul.mset",
    LO + "west.mset",
    LO + "westspul.mset",
    "verte.mset",
    "boten.mset",
    "spleten.mset",
    "water.mset",
]
CAR, RAIL, BIKE, BIRD = 4, 1, 8, 16


def feather(C, name, l, b):
    return (
        C.mat(a=[1, 1, 1], r=0.42, g=0.4)
        if b == 97
        else C.mat(a=[1, 1, 1], r=0.40, cc=0.40, cr=0.20)
        if b == 98
        else C.mat(a=[1, 1, 1], r=0.66, dt=0.30)
        if b == 99
        else C.mat(
            a=[1, 1, 1],
            r=0.58,
            dt=0.18,
            ta=C.image(kits.prints_(name)[l][0][..., :3], 92, key=(name, l, "veer")),
        )
    )


def split(C, name, d, tri, paint=0xFFFFFF, tone=None, cache={}):
    """(layer,surface) -> triangles and material of a kit"""
    k = (C.uid, name, paint)
    if k not in cache:
        surf = np.round(d["ink"][:, 3]).astype(int)[tri[:, 0]]
        l = d["layer"][tri[:, 0]].astype(int)
        cache[k] = (
            [(l == a) & (surf == b) for a, b in sorted(set(zip(l, surf)))],
            [
                feather(C, name, int(a), int(b))
                if b > 95
                else C.mat(**kits.finish(C, name, int(a), int(b), paint, tone=tone))
                for a, b in sorted(set(zip(l, surf)))
            ],
        )
    return cache[k]


def put_beast(C, beast, times, act, where, group=BIRD, only=None, warp=None, key=None):
    """act(t)->(M,look,nod); where(t)->(R,p); a mesh with two poses per frame"""
    d = beast.d
    tri = d["tri"]
    masks, mats = split(C, beast.name, d, tri)
    uv = np.stack([d["uv"][:, 0], 1 - d["uv"][:, 1]], 1)
    ink = lin(d["ink"][:, :3] / 255.0)

    def at(t):
        p, n = beast.pose(*act(t))
        R, o = where(t)
        if warp:
            p, n = warp(t, p, n)
        return p @ R.T + o, n @ R.T

    for f, (a, b) in enumerate(times):
        if only is not None and f not in only:
            continue
        P, N_ = at(a)
        Q, M_ = at(b)
        ar = np.linalg.norm(
            np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]]), axis=1
        )
        for m, k in zip(masks, mats):
            t = tri[m & (ar > 1e-9)]
            if not len(t):
                continue
            v, i = np.unique(t, return_inverse=True)
            C.rec(
                f,
                C.mesh(P[v], N_[v], uv[v], i.reshape(-1, 3), paint=ink[v], p2=Q[v], n2=M_[v]),
                k,
                (I3, np.zeros(3)),
                group=group,
            )


def disc(r, n=20):
    a = np.arange(n) / n * 2 * np.pi
    p = np.concatenate([[[0, 0, 0]], np.stack([r * np.cos(a), r * np.sin(a), 0 * a], 1)])
    return p, np.array([[0, i + 1, (i + 1) % n + 1] for i in range(n)])


def put_lights(
    C,
    crash,
    times,
    only=None,
    head=1.0,
    brake=None,
    blink=None,
    right=(lambda t: t < 3.300),
    left=True,
    k=1.0,
    spots=False,
    body=None,
):
    """halogen headlights behind the lenses; brake(t) and blink(t) give 0..1"""
    body = body or crash.carpose
    p, t = disc(0.052)
    m = C.mat(a=[0, 0, 0], e=[150 * k, 112 * k, 66 * k])
    bowl = C.mat(a=[0, 0, 0], e=[11 * k, 8.2 * k, 4.8 * k])
    H = C.mesh(p, None, None, t)
    q = np.array([[-0.125, -0.066, 0], [0.125, -0.066, 0], [0.125, 0.066, 0], [-0.125, 0.066, 0.0]])
    B = C.mesh(q, None, None, np.array([[0, 1, 2], [0, 2, 3]]))
    for f, (a, b) in enumerate(times):
        if only is not None and f not in only:
            continue
        X, Y = body(a), body(b)
        for s, on in ((-1, right), (1, left)):
            if not head or not (on(a) if callable(on) else on):
                continue
            for me, ma, z in ((H, m, 2.142), (B, bowl, 2.136)):
                off = (I3, np.array([s * 0.555, 0.622, z]))
                C.rec(f, me, ma, mul(X, off), mul(Y, off), group=CAR)


def tail(C, k=3.4):
    """tail lights at full strength, for under water"""
    for m in C.mats:
        if m.get("e") and abs(m["e"][0] - 0.80) < 1e-6:
            m["e"] = [x * k for x in m["e"]]


POOL = (
    {q: dict(cc=0.12, sw=0.10, r=0.5) for q in ("s05", "s08", "v4", "foto1")}
    | {q: dict(cc=0.45, sw=0.25) for q in ("s07", "v3")}
)  # polarising filter: against the sun the bonnet mirrors the sky and the car turns white (finished clips: lak.py)


def lak(C, name):
    if name not in (
        "s06",
        "v2",
    ):  # dark windows: nobody sits in the car (finished clips: ruiten.py .36)
        for m in C.mats:
            if m.get("tr") == 1.0 and abs((m.get("thin") or 0) - 0.004) < 1e-6 and m.get("sa"):
                m["sa"] = [255, 250, 258]
    for m in C.mats:
        if (
            name in POOL
            and m.get("cc") is not None
            and abs(m["a"][0] - 0.21404) < 1e-3
            and abs(m["a"][1] - 0.0035) < 1e-3
        ):
            m.update(POOL[name])


def make(name, only=None, size="768x432", piece=None, **kw):
    s = SH[name]
    n = s["n"]
    T_ = [(s["clock"](i, n), s["clock"](i + 0.5, n)) for i in range(n)]
    if piece:
        only = list(range(*piece))
    C = Clip(n)
    ts = [t for q in T_ for t in q]
    if only is not None:
        only = [min(x, n - 1) for x in only]
        keep = set(only)
    else:
        keep = None
    sub = lambda: [(T_[i] if keep is None or i in keep else None) for i in range(n)]
    fr = list(range(n)) if keep is None else sorted(keep)
    tt = [T_[i] for i in fr]
    # the crash helpers write frame 0..k: bake them densely and put the records where they belong
    D_ = Clip.__new__(Clip)
    D_.__dict__ = C.__dict__
    full = C.fr
    C.fr = [[] for _ in fr]
    BAKE[s.get("bake", "street")](C, s, tt, fr)
    lak(C, name)
    if s.get(
        "fill"
    ):  # a big soft card towards the sunlit houses across the water, out of the picture
        E = s["fill"]
        c = w(*s.get("fillpos", (20, 9, 23)))
        a = w(*s.get("fillto", (-3, 0.5, -1)))
        d = np.linalg.norm(a - c)
        sz = s.get("fillsize", 9.0)
        L = E * d * d / (sz * sz)
        for f in range(len(fr)):
            C.lamp(f, c, (a - c) / d, L * np.array([1.0, 0.80, 0.58]), sz, 50.0, 75.0)
    for p_, a_, sz, E in s.get(
        "kick", ()
    ):  # soft light thrown up by the water; E = strength where it lands
        c = w(*p_)
        a = w(*a_)
        d = np.linalg.norm(a - c)
        for f in range(len(fr)):
            C.lamp(
                f,
                c,
                (a - c) / d,
                E * d * d / (sz * sz) * np.array([1.0, 0.84, 0.62]),
                sz,
                50.0,
                75.0,
            )
    recs = C.fr
    C.fr = [[] for _ in range(n)]
    for i, r in zip(fr, recs):
        C.fr[i] = r
    if piece:
        C.fr = C.fr[piece[0] : piece[1]]
        V_ = ROOT + "clips/" + os.environ.get("VOL", "vol") + "/"
        os.makedirs(V_, exist_ok=True)
        C.save(f"{V_}.{name}-{piece[0]:03d}.mset")
        os.replace(f"{V_}.{name}-{piece[0]:03d}.mset", f"{V_}{name}-{piece[0]:03d}.mset")
        return
    C.save(f"{ROOT}clips/{name}.mset")
    write(name, name, [name])


def write(name, file, clips):
    s = SH[name]
    n = s["n"]
    clips = list(clips) + (
        [
            (f"vol/{x}-{name}", 0, n)
            for x, y in (("spoor", "rubber"), ("glas", "glas"), ("wier", "wier"))
            if s.get(y)
        ]
        + (
            [(f"vol/reiger-{name}-{a:03d}", a, min(n, a + 30)) for a in range(0, n, 30)]
            if s.get("heron")
            else []
        )
        if file[:4] == "vol/"
        else []
    )
    S_ = _set(s["sets"]) if s.get("sets") else GAT if s.get("water") else CITY
    if s.get("tide"):
        S_ = [q for q in S_ if q[:5] != "water"]
    if s.get("tide") == "los":
        clips += [
            (f"vol/golf-{name}-{a:03d}", a, min(n, a + 45)) for a in range(0, n, 45)
        ]  # rimpel.py bakes these
    if s.get("na"):
        S_ = ["held-na.mset" if q == "held.mset" else q for q in S_]  # the skid marks are there
    if name in ZUID:
        S_ = S_ + ["zuid.mset"]  # the canal beyond the bridge
    import loof

    if name in loof.WIND:
        S_ = [(q, loof.NOTREE) if q.split("/")[-1] in loof.SETS_ else q for q in S_]
        clips += [
            (f"vol/loof-{name}-{a:03d}", a, min(n, a + 45)) for a in range(0, n, 45)
        ]  # a breeze: the trees that move come from loof.py
    take(
        file,
        n,
        lambda f: s["cam"](f, n, s["clock"](f, n)),
        clips=clips,
        sets=S_,
        **{
            **dict(
                spp=48,
                bounces=5,
                passes=2,
                bloom=0.034,
                bloom_r=96.0 if s.get("aspect", 2) > 1 else 54.0,
                contrast=1.10,
            ),
            **s.get("take", {}),
        },
    )


def eye_of(s, fr):
    n = s["n"]
    return lambda f: s["cam"](fr[f], n, s["clock"](fr[f], n))


def bake_street(C, s, tt, fr):
    import spat

    on = [t for q in tt for t in q]
    cam_ = eye_of(s, fr)
    if min(on) > -8.9 and min(on) < 3.2:
        spat.put_spray(
            C,
            tt,
            lambda f: cam_(f)["e"],
            cam_(0)["fov"],
            int(os.environ.get("LODH", "1080")),
            mist=s.get("mist", 1.0),
        )
        spat.put_leaves(C, tt, lambda f: cam_(f)["e"])
    if min(on) > -8.9:
        put_car(C, C0, tt, group=CAR)
        put_lights(C, C0, tt)
    put_rail(C, C0, tt, group=RAIL)
    put_bikes(C, C0, tt, group=BIKE)
    put_pieces(C, tt, dust=s.get("dust", 1.0))


def yaw_of(g):
    return float(np.arctan2(-g[0], -g[2]))


def HERON():
    import reiger

    return reiger.bird(os.environ.get("VEER") == "1")


import cv2


def bake_splash(C, s, tt, fr):
    import plens

    spl = plens.Splash(os.environ.get("RUN", "w05"))
    C0.car = (spl.t0, spl.carpose)
    n = s["n"]
    cam_ = lambda f: s["cam"](fr[f], n, s["clock"](fr[f], n))
    put_car(C, C0, tt, group=CAR)
    put_lights(C, C0, tt)
    put_rail(C, C0, tt, group=RAIL, skip=[(-1, 1)])
    put_bikes(C, C0, tt, group=BIKE)
    put_pieces(C, tt)
    plens.put_water(
        C,
        spl,
        tt,
        eye=lambda f: cam_(f)["e"],
        fov=cam_(0)["fov"],
        H=int(os.environ.get("LODH", "1080")),
        cam=lambda f: (cam_(f)["e"], cam_(f)["a"], cam_(f)["fov"], s.get("aspect", 16 / 9)),
        sea=tide(C, tt, 0.035, a=[1, 1, 1], dt=0.0) if s.get("tide") else None,
    )
    if s.get("tide"):
        canal(C, tt, tide(C, tt, 0.035), golf.watervlak.GAT)
    if s.get("rain"):
        import spat

        spat.put_rain(C, tt)
    if s.get("vis"):
        import vis

        vis.put(C, tt)
    C0.car = None


import golf

_m = {}


def water_mat(C, slope=0.011, **k):
    import rimpel

    return C.mat(
        **{**golf.SEA, **rimpel.mat(slope), **k}, tn=C.image(rimpel.picture(), key="rimpel")
    )


def tide(C, tt, slope, **k):
    """the ripples in motion: a picture per frame -> f -> material"""
    import rimpel

    M = {}

    def m(f):
        if f not in M:
            t = round(sum(tt[f]) / 2, 6)
            M[f] = C.mat(
                **{**golf.SEA, **rimpel.mat(slope), **k},
                tn=C.image(rimpel.picture(t), key=("rimpel", t)),
            )
        return M[f]

    return m


def inset(r):
    return max(r[0] + 0.04, 0.0), r[1] - 0.04, r[2] + 0.04, r[3] - 0.04


def canal(C, tt, mat, hole=None):
    """the rest of the canal in the clip itself, with moving ripples"""
    me = C.mesh(*golf.watervlak.quads(hole))
    for f in range(len(tt)):
        C.rec(f, me, mat(f), (I3, np.zeros(3)))


def leaf_mats(C):
    im = cv2.imread(ROOT + "cache/blad.png", cv2.IMREAD_UNCHANGED)
    return C.mat(
        a=[1, 1, 1],
        r=0.5,
        ta=C.image(im[..., :3], 95, key="blad"),
        tal=C.image(im[..., 3], 95, key="bladA"),
        acut=0.5,
        dt=0.35,
        cc=0.5,
        cr=0.25,
    )


def leaves(C):
    M = []
    for j in range(3):
        p, u, t = golf.leaf_mesh(16, 0.088, 0.088, 0.22)
        u = u.copy()
        u[:, 0] = (u[:, 0] + j) / 3
        M.append(C.mesh(p, None, u, t))
    return M, leaf_mats(C)


S14R = (0.03, 7.5, -2.0, 8.0)
S01R = (0.6, 9.0, 21.5, 32.75)
S15R = (6.6, 16.6, 9.0, 18.6)
S15W = (1.2, 26.0, -6.0, 24.0)


def bake_s01(C, s, tt, fr):
    ck = lambda t: t + 100
    put_rail(C, C0, tt, group=RAIL)
    put_bikes(C, C0, tt, group=BIKE)
    T1 = BLADT
    a, b = BLAD
    ev = [
        (T1, a, b, 0.030, 0.0105),
        (T1 + 0.06, a + 0.02, b - 0.03, 0.018, 0.004),
        (T1 - 2.1, a - 2.1, b - 3.4, 0.03, 0.004),
    ]
    golf.patch(C, tt, ck, S01R, ev, sea := tide(C, tt, 0.011), cell=0.03)
    canal(C, tt, sea, inset(S01R))
    M, m = leaves(C)
    rng = np.random.default_rng(8)

    def fall(q):
        u = T1 - q
        if u > 0:
            g = min(1, u / 0.22)
            x = a + 0.12 * np.sin(5.9 * u) * g + 0.05 * np.sin(11 * u + 1) * g
            z = b + 0.07 * np.sin(4.4 * u + 0.7) * g
            R = Ry(1.1 + 2.4 * u) @ Rx(0.75 * np.cos(5.9 * u) * g) @ Rz(0.5 * np.sin(7.3 * u) * g)
            return R, w(x, WATER + 0.003 + 1.02 * u, z)
        v = -u
        h = float(golf.rings(np.array([a]), np.array([b]), q, ev[1:])[0][0])
        k = np.exp(-v * 2.2)
        return Ry(1.1 - 0.10 * v) @ Rx(0.05 * np.sin(9 * v) * k) @ Rz(0.04 * np.cos(8 * v) * k), w(
            a + 0.010 * v, WATER + 0.0035 + h + 0.002 * np.sin(9 * v) * k, b - 0.012 * v
        )

    drift = [
        (
            rng.uniform(1.2, 8.0),
            rng.uniform(22.5, 31.9),
            rng.random() * 6.28,
            rng.integers(0, 3),
            rng.uniform(0.7, 1.05),
        )
        for _ in range(17)
    ]
    for f, (x, y) in enumerate(tt):
        C.rec(f, M[0], m, fall(ck(x)), fall(ck(y)))
        for p, q, r, j, z in drift:
            if np.hypot(p - a, q - b) < 0.35:
                continue

            def at(t):
                u = ck(t)
                h = float(golf.rings(np.array([p]), np.array([q]), u, ev)[0][0])
                return Ry(r + 0.02 * u) * z, w(p + 0.009 * u, WATER + 0.003 + h, q - 0.011 * u)

            C.rec(f, M[j], m, at(x), at(y))


def bake_gat(C, s, tt, fr):
    """after the crash: what is left of the railing, and one wheel"""
    end = [(6.45, 6.45)] * len(tt)
    put_rail(C, C0, end, group=RAIL)
    put_bikes(C, C0, end, group=BIKE)
    put_pieces(C, end, dust=0)
    ck = lambda t: t - 100
    wf = lambda d, t: d["part"][t[:, 0]] == 1
    wf.__name__ = "wf"
    pr = kits.parts(C, "fiets-2", 0, 0x5A1A16, keep=wf)
    off = np.array([0, 0.36, -0.58])
    r = 0.335
    v = 1.25
    z0 = 2.75

    def wheel(q):
        u = q - WIELT
        lean = 0.10 * np.sin(q * 2.1 + 0.5) * np.clip(1.3 - q * 0.3, 0, 1)
        F = N * 0.985 + T * 0.17
        yaw = np.arctan2(F[0], F[2])
        if u < 0:
            n = v * u
            p = (
                W0
                + F * n
                + T * z0
                + UP
                * (STRIP + r * np.cos(lean) + (ROAD - STRIP) * np.clip((-1.45 - n) / 0.15, 0, 1))
            )
            tip = 0.0
        else:
            tip = 1.5 * u * u + 0.9 * u
            p = W0 + F * (v * u) + T * z0 + UP * (STRIP + r - 0.5 * 9.81 * max(0, u - 0.07) ** 2)
        return Ry(yaw) @ Rz(lean) @ Rx(v * q / r + tip * 0.6), p

    hit = WIELT + 0.07 + np.sqrt(2 * (STRIP + r - WATER - 0.25) / 9.81)
    xy = W0 + (N * 0.985 + T * 0.17) * (v * (hit - WIELT)) + T * z0 - W0
    ev = [
        (hit, xy @ N, xy @ T, 0.10, 0.075),
        (hit + 0.12, xy @ N, xy @ T, 0.06, 0.05),
        (hit + 0.34, xy @ N, xy @ T, 0.05, 0.035),
    ]
    for f, (x, y) in enumerate(tt):
        X, Y = wheel(ck(x)), wheel(ck(y))
        if X[1][1] > WATER - 0.6:
            for m, k in pr:
                C.rec(f, m, k, (X[0], X[1] - X[0] @ off), (Y[0], Y[1] - Y[0] @ off), group=BIKE)
    golf.patch(C, tt, ck, S14R, ev, water_mat(C, 0.018), cell=0.03)


def bake_onder(C, s, tt, fr):
    """the car sinks, lights on, and parks in front of a no-parking sign"""
    import onder

    ck = lambda t: t - 300
    n = s["n"]
    old = C0.car
    C0.car = (-1e9, lambda t: onder.sink(ck(t)))
    put_car(C, C0, tt, group=CAR)
    tail(C)
    C0.car = old
    body = lambda t: onder.sink(ck(t))
    B = onder.Bubbles(s["n"] / FPS + 0.1)
    me = [C.mesh(v, v, None, t) for v, t in (onder.ico(1), onder.ico(2), onder.ico(3))]
    air = C.mat(a=[0.86, 0.95, 0.84], r=0.35, dt=0.45, cc=1.0, cr=0.08, cior=1.33)
    top = onder.ceiling(C)
    amber = hazard(C, 0.55, 0.5, head=0.8)
    g = np.random.default_rng(12)
    k = 5200
    d = np.stack([g.uniform(8, 16.5, k), g.uniform(BED, WATER, k), g.uniform(11.5, 19.6, k)], 1)
    import plens

    far = np.linalg.norm(d - np.array([12.88, -3.93, 19.5]), axis=1)
    d = d[far > 0.35]
    far = far[far > 0.35]
    k = len(d)
    v, nn, t_, _ = plens.octa(
        C,
        W0 + d[:, :1] * N + d[:, 1:2] * UP + d[:, 2:] * T,
        np.zeros((k, 3)),
        np.minimum(g.lognormal(np.log(0.0016), 0.45, k), 0.00105 * far),
        0,
        0,
        1,
    )
    speck = C.mesh(v, nn, None, t_)
    dust = C.mat(a=[0.40, 0.42, 0.30], r=0.9, dt=0.5, e=[0.100, 0.135, 0.075])
    carp = dier.Beast("dier-karper")
    sg = onder.w(onder.SIGN[0], -3.62, onder.SIGN[1])

    def swim(t):
        u = ck(t)
        a = 0.95 * sm(u, 2.45, 3.1)
        off = (
            T * (1.10 - 0.10 * np.sin(u * 0.8))
            + N * (-0.45 + 0.10 * np.sin(u * 0.6 + 1) - 1.0 * sm(u, 2.5, 4.3))
            + UP * (0.02 * np.sin(u * 1.7))
        )
        return Ry(yaw_of(-N * 0.80 - T * 0.25) + a * 0.5 + 0.10 * np.sin(u * 1.3)), sg + off

    put_beast(
        C, carp, tt, lambda t: (dier.rows("karper-zwem", ck(t) * 0.8 + 2), 0.0, 0.0), swim, group=1
    )
    for f, (x, y) in enumerate(tt):
        u, v = ck(x), ck(y)
        C.rec(
            f,
            top,
            onder.frame(C, u, s["cam"](fr[f], n, x)["e"], (name_(s), fr[f])),
            (I3, np.zeros(3)),
        )
        C.rec(
            f,
            speck,
            dust,
            (I3, N * 0.018 * u - UP * 0.006 * u),
            (I3, N * 0.018 * v - UP * 0.006 * v),
        )
        p, r, ok = B.at(u)
        p2, _, ok2 = B.at(v)
        on = ok & ok2
        for i in np.flatnonzero(on):
            R = np.diag([r[i] * 1.08, r[i] * 0.80 if r[i] > 0.006 else r[i], r[i] * 1.08])
            C.rec(
                f,
                me[0 if r[i] < 0.004 else 1 if r[i] < 0.012 else 2],
                air,
                (R, p[i]),
                (R, p2[i]),
                kind=AFF,
            )
        X = body(x)
        for sx in (-1, 1):  # the beam: one lamp is left
            if sx < 0:
                C.lamp(
                    f,
                    X[0] @ np.array([0.60, 0.70, -2.42]) + X[1],
                    X[0] @ np.array([0, 0, -1.0]),
                    np.array([1.0, 0.04, 0.02]) * 26,
                    0.16,
                    60.0,
                    85.0,
                )
                continue
            d = X[0] @ np.array([-0.02 * sx, -0.035, 1.0])
            d /= np.linalg.norm(d)
            C.lamp(
                f,
                X[0] @ np.array([sx * 0.580, 0.634, 2.115]) + X[1],
                d,
                np.array([1.0, 0.88, 0.45]) * 19000,
                0.13,
                2.5,
                13.0,
            )
            C.lamp(
                f,
                X[0] @ np.array([sx * 0.580, 0.634, 2.117]) + X[1],
                d,
                np.array([1.0, 0.88, 0.45]) * 2300,
                0.13,
                12.0,
                50.0,
            )
            C.lamp(
                f,
                X[0] @ np.array([sx * 0.60, 0.70, -2.42]) + X[1],
                X[0] @ np.array([0, 0, -1.0]),
                np.array([1.0, 0.04, 0.02]) * 26,
                0.16,
                60.0,
                85.0,
            )
        e_ = w(12.5, -2.40, 17.5)
        d = w(12.3, -3.35, 14.3) - e_
        d /= np.linalg.norm(d)
        C.lamp(
            f, e_, d, np.array([1.0, 0.80, 0.50]) * 13.0, 1.2, 34.0, 58.0, haze=0.0
        )  # a little light from our side, from above the frame, so that red stays red
        b = blink(u) if u > 2.45 else 0.0  # beats 6 and 8 of the shot
        amber(f, X, b, body(y))
        v_ = max(0, u - onder.TL)
        for q in range(26):  # silt, thrown out where the wheels go in
            h = np.random.default_rng(100 + q)
            t0 = h.uniform(0, 0.38)
            a = v_ - t0
            if a <= 0:
                continue
            ang = h.random() * 6.28
            c = np.array([h.normal(12.2, 1.3), 0, h.normal(14.4, 0.7)])
            k_ = 1 - np.exp(-a * 1.7)
            n_, t__ = c[0] + np.cos(ang) * 0.85 * k_, c[2] + np.sin(ang) * 0.85 * k_
            R_ = 0.16 + 0.62 * k_ * h.uniform(0.6, 1.2)
            C.mist(
                f,
                w(n_, -3.95 + 0.42 * k_ * h.uniform(0.3, 1.4), t__),
                [R_, R_ * 0.62, R_],
                2.6 * np.exp(-a * 0.35) / (0.45 + R_ * 1.3),
                np.array([0.105, 0.098, 0.052]) * 0.8,
                roll=a * 0.5 + q,
                folds=0.55,
                seed=q,
            )


def name_(s):
    return s["name"]


def blink(u):
    """indicators in time with the music: one beat on, one beat off; u counts from the start of the shot, shift in beats"""
    x = (u * 2.4) % 2
    return float(np.clip(min(x / 0.10, (1.0 - x) / 0.16 + 1), 0, 1))


def fly(u, goal, T1=2.50, span=2.50, frm=-D):
    """the heron comes in on time T1: pose, place, heading"""
    T0 = T1 - span
    a = goal + frm * 8.3 + UP * 2.2
    v = -frm * 5.4 - UP * 0.45
    if u < T0:
        return (dier.rows("reiger-zweef", u + 3), 0.0, 0.0), a + v * (u - T0), 0.0
    if u < T1:
        x = (u - T0) / span
        p = a + (goal - a) * (3 * x * x - 2 * x**3) + v * (x**3 - 2 * x * x + x) * span
        return (
            (
                dier.rows("reiger-land", max(0, u - (T1 - 2.0)))
                if u > T1 - 2.0
                else dier.rows("reiger-zweef", u + 3),
                0.0,
                0.0,
            ),
            p,
            0.0,
        )
    q = u - T1
    return (
        (
            dier.rows("reiger-sta", q * 0.7),
            0.9 * (ease((q - 0.9) / 0.3) - ease((q - 2.1) / 0.35)),
            0.22 + 0.35 * (ease((q - 2.6) / 0.4) - ease((q - 3.7) / 0.4)),
        ),
        goal,
        0.0,
    )


def dakrings():
    a = ROOF - W0
    return [
        (2.37, a @ N + 0.04, a @ T, 0.02, 0.010),
        (2.50, a @ N - 0.05, a @ T + 0.03, 0.025, 0.012),
        (2.9, a @ N, a @ T, 0.02, 0.004),
        (5.2, a @ N - 3.4, a @ T - 1.9, 0.05, 0.010),
    ]


def bake_dak(C, s, tt, fr):
    """the car on the heap, the roof just under water, the heron on it"""
    ck = lambda t: t - 200
    body = lambda t: REST
    old = C0.car
    C0.car = (-1e9, body)
    late = [(6.4 + (a - 200) * 1e-3, 6.4 + (b - 200) * 1e-3) for a, b in tt]
    put_car(C, C0, [(6.4, 6.4)] * len(tt), group=CAR)
    tail(C)
    C0.car = old
    goal = ROOF + UP * 0.004
    ev = dakrings()
    sea = tide(C, tt, 0.011)
    wm = {}

    def med(f):
        if f not in wm:
            wm[f] = C.mat(
                a=[1, 1, 1],
                r=0.0,
                ior=1.333,
                tr=1.0,
                sa=MURK["sa"],
                ss=MURK["ss"],
                g=0.75,
                **{q: v for q, v in C.mats[sea(f)].items() if q in ("tn", "ns", "uv")},
            )
        return wm[f]

    canal(C, tt, sea, inset(S15W))
    golf.patch(C, tt, ck, S15R, ev, med, cell=0.035)
    q = golf.bed(*S15W, 2.35, 2.2)
    me = C.mesh(q[0], q[2], None, q[1])
    bed = C.mat(a=golf.SEA["a"], r=1.0)
    g = golf.ring(S15W, S15R)
    gm = C.mesh(*g)
    put_beast(
        C,
        HERON(),
        tt,
        lambda t: fly(ck(t), goal)[0],
        lambda t: (Ry(yaw_of(D)), fly(ck(t), goal)[1]),
    )
    amber = hazard(C, 1.5, 2.2, 1.0)
    for f, (x, y) in enumerate(tt):
        C.rec(f, me, bed, (I3, np.zeros(3)))
        C.rec(f, gm, med(f), (I3, np.zeros(3)))
        b = blink(ck(x))
        amber(f, REST, b)


def lamp_pictures():
    """what a lit indicator and a lit headlight look like: a bulb behind ribbed glass -> two sRGB pictures"""
    s = lambda x: np.repeat(
        np.clip(
            np.where(x <= 0.0031308, x * 12.92, 1.055 * np.maximum(x, 1e-6) ** (1 / 2.4) - 0.055)
            * 255
            + 0.5,
            0,
            255,
        ).astype("u1")[..., None],
        3,
        2,
    )
    R = []
    for W, H, hot, wide, base, nu, nv, rib in (
        (768, 288, (0.34, 0.52, 0.13, 0.40, 1.0), (0.42, 0.5, 0.42, 0.7, 0.30), 0.05, 26, 5, 0.55),
        (768, 352, (0.5, 0.5, 0.12, 0.25, 1.0), (0.5, 0.5, 0.40, 0.55, 0.34), 0.07, 18, 4, 0.40),
    ):
        u, v = np.meshgrid((np.arange(W) + 0.5) / W, (np.arange(H) + 0.5) / H)
        g = lambda a, b, x, y, k: k * np.exp(-(((u - a) / x) ** 2) - ((v - b) / y) ** 2)
        q = (
            (base + g(*hot) + g(*wide))
            * ((1 - rib) + rib * np.abs(np.cos(np.pi * u * nu)) ** 0.8)
            * (0.78 + 0.22 * np.abs(np.cos(np.pi * v * nv)) ** 0.8)
        )
        e = np.clip(np.minimum(np.minimum(u, 1 - u) * W / H, np.minimum(v, 1 - v)) / 0.07, 0, 1)
        R.append(s(np.clip(q * (0.30 + 0.70 * e * e * (3 - 2 * e)), 0, 1)))
    return R


def lenses(C):
    """the glass of the lamps as the crash left it: (indicators, left headlight); what broke is gone"""
    S = deuk.shell()
    H = deuk.hits()
    end = max(h["t"] + h["ease"] for h in H) + 0.002
    D = deuk.dent([end], H)[0]
    out = []
    for part, off, uv in (
        (
            4,
            0.0012,
            lambda p: np.where(
                (p[:, 2] > 0)[:, None],
                np.stack(
                    [
                        (np.abs(p[:, 0]) - 0.706 + 2.151 - p[:, 2]) / 0.202,
                        (0.611 - p[:, 1]) / 0.124,
                    ],
                    1,
                ),
                np.stack(
                    [
                        (np.abs(p[:, 0]) - 0.650 + p[:, 2] + 2.375) / 0.276,
                        (0.765 - p[:, 1]) / 0.083,
                    ],
                    1,
                ),
            ),
        ),
        (59, -0.004, lambda p: np.stack([(p[:, 0] - 0.344) / 0.359, (0.703 - p[:, 1]) / 0.165], 1)),
    ):
        P = []
        M_ = []
        U = []
        T_ = []
        o = 0
        for i, (k, fn, p, n, t) in enumerate(S):
            if k != part:
                continue
            c = p[t].mean(1)
            t = t[~((c[:, 0] < 0) & (c[:, 2] > 1.5))]
            q, m = D[i][0], D[i][1]
            P.append(q + m * off)
            M_.append(m)
            U.append(uv(p))
            T_.append(t + o)
            o += len(p)
        out.append(
            C.mesh(np.concatenate(P), np.concatenate(M_), np.concatenate(U), np.concatenate(T_))
        )
    return out


def hazard(C, k=1.0, spot=1.0, glow=0.0, head=0.0):
    """the indicators on their own dented glass, lamps that light the water; head: the headlight that is left"""
    H, F = lenses(C)
    amb, hal = lamp_pictures()
    hw = (
        C.mat(
            a=[0, 0, 0],
            e=[17 * head, 12.6 * head, 7.2 * head],
            te=C.image(hal, 95, key="lamp-head"),
            clamp=True,
        )
        if head
        else None
    )

    def put(f, X, b, Y=None):
        if hw is not None:
            C.rec(f, F, hw, X, Y, group=CAR)
        if b <= 0.02:
            return
        m = C.mat(
            a=[0, 0, 0],
            e=[16.0 * b * k, 3.9 * b * k, 0.18 * b * k],
            te=C.image(amb, 95, key="lamp-amber"),
            clamp=True,
        )
        C.rec(f, H, m, X, Y, group=CAR)
        for sx in (-1, 1):
            if glow:  # the light hangs in the murky water round each lamp
                for z, y in ((2.13, 0.55), (-2.37, 0.72)):
                    c = X[0] @ np.array([sx * 0.86, y, z]) + X[1]
                    for r_, e_ in ((0.17, 5.0), (0.46, 1.5)):
                        C.mist(
                            f,
                            c,
                            [r_ * 1.15, min(r_ * 0.9, 0.40), r_ * 1.15],
                            e_ * b * glow,
                            np.array([6.5, 1.75, 0.10]),
                            roll=c[0],
                            folds=0.12,
                            seed=int(abs(z) * 10) + int(sx),
                        )
            for s in (1, -1):
                d = np.array([sx * 0.75, 0.12, s * 1.0])
                d /= np.linalg.norm(d)
                C.lamp(
                    f,
                    X[0]
                    @ (
                        np.array([sx * 0.85, 0.55 if s > 0 else 0.725, 2.17 if s > 0 else -2.40])
                        + d * 0.03
                    )
                    + X[1],
                    X[0] @ d,
                    np.array([1.0, 0.30, 0.02]) * 620 * b * k * spot,
                    0.10,
                    70.0,
                    88.0,
                )

    return put


MURK = dict(sa=[0.82, 0.46, 0.88], ss=[0.17, 0.22, 0.145])
ZUID = (
    "s01",
    "s10b",
    "s15",
    "v6b",
    "v8",
    "foto2",
    "foto3",
)  # shots that look south along the canal (zuid.py)
KALM = [q if q != "water.mset" else "water-kalm.mset" for q in CITY]


def _set(n):
    return (
        ["onder.mset"]
        if n == "onder"
        else [
            f"water-{n}.mset"
            if q == "water.mset"
            else "held-na.mset"
            if q == "held.mset" and n in ("s14", "s15")
            else q
            for q in CITY
        ]
        + (["iep.mset"] if n == "s15" else [])
    )


GAT = _set("gat")
BAKE = dict(
    onder=bake_onder,
    street=bake_street,
    splash=bake_splash,
    s01=bake_s01,
    gat=bake_gat,
    dak=bake_dak,
)
if __name__ == "__main__" and "water" in sys.argv[1:2]:
    import watervlak

    for nm, h, sl in (
        ("s01", S01R, 0.011),
        ("s14", S14R, 0.018),
        ("s15", S15W, 0.011),
        ("gat", watervlak.GAT, 0.035),
        ("kalm", None, 0.011),
    ):
        S = mset.Set()
        watervlak.plane(
            S,
            None
            if h is None
            else (max(h[0] + 0.04, 0.0), h[1] - 0.04, h[2] + 0.04, h[3] - 0.04)
            if nm != "gat"
            else h,
            sl,
        )
        S.save(f"{ROOT}sets/water-{nm}.mset")
    sys.exit()
if __name__ == "__main__":
    k = dict(x.split("=") for x in sys.argv[2:])
    at = [int(x) for x in k["at"].split(",")] if "at" in k else None
    for q in sys.argv[1].split(","):
        make(q, at)
        if at: print(render(q,sorted({min(x,SH[q]['n']-1) for x in at}),k.get('size','768x432'),int(k.get('spp','10')),passes=1,bounces=int(k.get('bounces','4')),jobs=int(k.get('jobs','1')),tl=int(k.get('tl','110')),out=k.get('out'),cols=int(k.get('cols','2'))))
