"""onder.py: under water. sets/onder.mset (bed, bicycles, a no-parking sign), the surface seen from below with its moving
light, bubbles, silt and a carp. Quay frame (n,y,t)."""

import sys
from shots import *
import kits, cv2

HEAD = REST[0] @ np.array([0, 0, 1.0])  # where the car points
SIGN = (14.80, 13.58)  # the pole
# ---- light -----------------------------------------------------------------------------------------------------------------
IOR = 1.333
_c = np.hypot(SUN[0], SUN[2]) / IOR
SUNW = np.array(
    [
        SUN[0] / np.hypot(SUN[0], SUN[2]) * _c,
        np.sqrt(1 - _c * _c),
        SUN[2] / np.hypot(SUN[0], SUN[2]) * _c,
    ]
)  # to the sun, below the surface
S = 16.0
Q = 1024
LO = (4.0, 4.5)  # the square of surface that is computed: metres, pixels, low corner (n,t)


def waves(t, rms=0.115, seed=11):
    """height slopes (d/dn, d/dt) of a restless canal on the square, periodic, at t seconds"""
    r = np.random.default_rng(seed)
    k = np.fft.fftfreq(Q, S / Q) * 2 * np.pi
    KX, KY = np.meshgrid(k, k, indexing="ij")
    K = np.hypot(KX, KY)
    A = np.zeros_like(K)
    m = (K > 2 * np.pi / 3.2) & (K < 2 * np.pi / 0.10)
    A[m] = K[m] ** -2.35 * np.exp(-((K[m] * 0.022) ** 2))
    A *= 0.55 + 0.45 * np.cos(np.arctan2(KY, KX) - 0.8) ** 2
    ph = r.random(K.shape) * 2 * np.pi
    H = (
        A
        * np.exp(1j * (ph + np.sqrt(9.81 * K + 7.2e-5 * K**3) * t))
        * np.sqrt(-np.log(np.maximum(r.random(K.shape), 1e-9)))
    )
    gx = np.fft.ifft2(1j * KX * H).real
    gy = np.fft.ifft2(1j * KY * H).real
    global _q
    if "_q" not in globals():
        _q = rms / np.sqrt((gx**2 + gy**2).mean())
    return gx * _q, gy * _q


def caustic(gx, gy, depth=1.15):
    """light gathered by the ripples at this depth, laid back on the surface along the beam -> relative strength"""
    s = np.array([SUN @ N, SUN[1], SUN @ T])
    nn = np.stack([-gx, np.ones_like(gx), -gy], -1)
    nn /= np.linalg.norm(nn, axis=-1, keepdims=True)
    c = np.clip(nn @ s, 0, 1)
    w_ = c / nn[..., 1]
    rs = (
        (c - IOR * np.sqrt(1 - (1 - c * c) / IOR**2))
        / (c + IOR * np.sqrt(1 - (1 - c * c) / IOR**2))
    ) ** 2
    w_ = w_ * (1 - rs)
    e = 1 / IOR
    d = -s * e + (e * c - np.sqrt(1 - e * e * (1 - c * c)))[..., None] * nn
    off = d / np.minimum(d[..., 1:2], -1e-3) * -depth
    m = np.array([SUNW @ N, SUNW[1], SUNW @ T])
    back = -m / m[1] * depth
    i = np.arange(Q) * S / Q
    X = i[:, None] + off[..., 0] - back[0]
    Y = i[None] + off[..., 2] - back[2]
    ix = np.floor(X / S * Q).astype(int)
    iy = np.floor(Y / S * Q).astype(int)
    fx = X / S * Q - ix
    fy = Y / S * Q - iy
    O_ = np.zeros(Q * Q)
    for a in (0, 1):
        for b in (0, 1):
            np.add.at(
                O_,
                (((ix + a) % Q) * Q + (iy + b) % Q).ravel(),
                (w_ * (fx if a else 1 - fx) * (fy if b else 1 - fy)).ravel(),
            )
    O_ = O_.reshape(Q, Q)
    O_ = cv2.GaussianBlur(np.pad(O_, 8, mode="wrap"), (0, 0), 1.5)[8:-8, 8:-8]
    return O_ / O_.mean()


_dome = None


def sky(d):
    """what the canal bank and the evening sky send down along d (n,3 world) -> rgb"""
    global _dome
    if _dome is None:
        _dome = cv2.GaussianBlur(
            cv2.resize(
                cv2.imread(ROOT + "sets/lucht.hdr", cv2.IMREAD_UNCHANGED),
                (512, 256),
                interpolation=cv2.INTER_AREA,
            )[..., ::-1],
            (0, 0),
            2,
        )
    u = ((0.5 + np.arctan2(d[..., 0], d[..., 2]) / (2 * np.pi)) * 512).astype(int) % 512
    v = np.clip((np.arccos(np.clip(d[..., 1], -1, 1)) / np.pi * 256).astype(int), 0, 255)
    L = _dome[v, u].astype(float)
    el = np.arcsin(np.clip(d[..., 1], -1, 1))
    k = np.clip((el - 0.30) / 0.22, 0, 1)[..., None]
    return L * k + (1 - k) * np.array([0.10, 0.085, 0.06])


def surface(t, eye):
    """pictures of the underside for one moment: (emission bgr8, its scale, alpha: open where the light is gathered, mirror share, slopes)"""
    gx, gy = waves(t)
    C_ = caustic(gx, gy)
    lev = np.quantile(C_, 0.56)
    al = np.clip(128 + (C_ - lev) / lev * 300, 0, 255).astype("u1")
    i = np.arange(Q) * S / Q
    P = w(LO[0], WATER, LO[1])[None, None] + i[:, None, None] * N + i[None, :, None] * T
    v = P - eye
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    n = -(UP - gx[..., None] * N - gy[..., None] * T)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    c = np.clip(-(v * n).sum(-1), 1e-4, 1)
    k = 1 - IOR**2 * (1 - c * c)
    tir = k < 0
    ct = np.sqrt(np.maximum(k, 0))
    o = IOR * v + ((IOR * c - ct)[..., None]) * n
    rp = ((IOR * ct - c) / (IOR * ct + c)) ** 2
    rs = ((IOR * c - ct) / (IOR * c + ct)) ** 2
    R_ = np.where(tir, 1.0, 0.5 * (rp + rs))
    L = sky(o) * (1 - R_)[..., None] * IOR**2 * 0.55 * np.array([0.80, 1.0, 0.62])
    L = np.where(tir[..., None], 0, L)
    return L, al, R_, gx, gy


def frame(C, t, eye, key):
    """material of the surface for one frame"""
    L, al, R_, gx, gy = surface(t, eye)
    fix = lambda a: np.ascontiguousarray(np.moveaxis(a, 0, 1)[::-1])  # picture x = n, up = t
    top = 3.0
    e = (np.clip(L / top, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype("u1")[..., ::-1]
    g = np.sqrt(1 + gx * gx + gy * gy)
    small = lambda a: cv2.resize(a, (768, 768), interpolation=cv2.INTER_AREA)
    return C.mat(
        a=[0.30, 0.40, 0.26],
        r=0.03,
        m=1.0,
        ta=C.image(small(fix((R_ * 255).astype("u1"))), 88, key=key + ("r",)),
        e=[top] * 3,
        te=C.image(small(fix(e)), 88, key=key + ("e",)),
        tn=C.normal(-fix(gx / g), fix(-gy / g), key=key + ("n",)),
        tal=C.image(small(fix(al)), 88, key=key + ("a",)),
        acut=0.5,
        clamp=True,
    )


def ceiling(C):
    P = np.array(
        [w(LO[0] + a * S, WATER, LO[1] + b * S) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]
    )
    t = np.array([[0, 1, 2], [0, 2, 3]])
    g = np.cross(P[1] - P[0], P[2] - P[0])
    t = t[:, ::-1] if g[1] > 0 else t
    return C.mesh(P, np.tile(-UP, (4, 1)), np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]]), t)


# ---- the bed ---------------------------------------------------------------------------------------------------------------
def noise(X, Y, f, seed=0):
    r = np.random.default_rng(seed)
    h = np.zeros_like(X)
    for i in range(26):
        a = r.random() * 6.28
        k = f * r.uniform(0.6, 1.7)
        h += np.sin((X * np.cos(a) + Y * np.sin(a)) * k + r.random() * 6.28)
    return h / 5.0


def bedy(n, t):
    return (
        BED + 0.10 * noise(n, t, 0.7, 1) + 0.045 * noise(n, t, 2.6, 2) + 0.018 * noise(n, t, 8.0, 3)
    )


def tilt(yaw, a, b):
    return Ry(yaw) @ Rx(a) @ Rz(b)


def build():
    from mset import Set as S_

    Z = S_()
    a = np.linspace(0.0, 24, 330)
    b = np.linspace(2, 26, 330)
    A, B = np.meshgrid(a, b, indexing="ij")
    Y = bedy(A, B)
    P = (W0 + A[..., None] * N + B[..., None] * T + Y[..., None] * UP).reshape(-1, 3)
    i = np.arange(A.size).reshape(A.shape)
    t = np.stack(
        [i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, :-1], i[1:, 1:], i[:-1, 1:]], -1
    ).reshape(-1, 3)
    g = np.cross(P[t[0, 1]] - P[t[0, 0]], P[t[0, 2]] - P[t[0, 0]])
    t = t if g[1] > 0 else t[:, ::-1]
    c = np.array([0.085, 0.078, 0.048]) * (
        1 + 0.35 * noise(A, B, 5.0, 5) + 0.25 * noise(A, B, 17.0, 6)
    )[..., None].clip(0.35, 2)
    Z.put(
        Z.mesh(P, None, None, t, paint=np.clip(c, 0.01, 1).reshape(-1, 3)),
        Z.mat(a=[1, 1, 1], r=0.95, cc=0.3, cr=0.4),
    )
    r = np.random.default_rng(3)
    k = 2600
    q = np.stack([r.uniform(6, 18, k), r.uniform(8, 21, k)], 1)
    R = r.uniform(0.006, 0.035, k) * r.uniform(0.4, 1.0, k)
    import plens

    p = W0 + q[:, :1] * N + q[:, 1:] * T + (bedy(q[:, 0], q[:, 1]) + R * 0.3)[:, None] * UP
    v, n_, t_, _ = plens.octa(Z, p, np.zeros_like(p), R, 0, 0, 4)
    col = np.repeat(
        np.array([[0.10, 0.09, 0.06], [0.05, 0.05, 0.04], [0.20, 0.18, 0.13], [0.04, 0.055, 0.03]])[
            r.integers(0, 4, k)
        ],
        6,
        0,
    )
    Z.put(Z.mesh(v, None, None, t_, paint=col), Z.mat(a=[1, 1, 1], r=0.8))

    def put(nm, n, t, y, R, paint=0x2A2C28, tone=(0.50, 0.52, 0.34), **kw):
        for m, k in kits.parts(Z, nm, 0, paint, tone=tone, **kw):
            Z.put(m, k, np.concatenate([R.T.ravel(), w(n, y, t)]))

    yaw = np.arctan2(HEAD[0], HEAD[2])
    put("fiets-kluit-1", 11.7, 14.75, BED - 0.23, tilt(yaw + 1.45, 0.05, 0.10))
    put("fiets-kluit-2", 10.4, 13.5, BED - 0.30, tilt(yaw + 1.75, -0.10, -0.06))
    put("fiets-kluit-3", 10.3, 13.6, BED - 0.33, tilt(yaw + 0.35, 0.14, 0.05))
    put("fiets-kluit-1", 9.0, 16.0, BED - 0.42, tilt(yaw - 0.5, -0.22, 0.12), 0x40281C)
    put("fiets-kluit-3", 14.0, 10.6, BED - 0.50, tilt(yaw + 2.4, 0.20, -0.14), 0x1F2C33)
    for nm, n, t, y, yw, a_, b_, pc in (
        ("fiets-1", 13.25, 16.65, -0.10, 2.4, 0.12, -1.22, 0x33362C),
        ("fiets-4", 10.6, 16.8, -0.32, 0.7, 0.10, 0.55, 0x4A2A1C),
        ("fiets-5", 15.7, 14.6, -0.25, 4.0, -0.25, -0.75, 0x24302C),
        ("fiets-2", 8.2, 14.4, -0.35, 5.1, 0.4, 0.5, 0x2C2420),
        ("fiets-7", 12.3, 17.35, -0.42, 1.1, 0.62, 0.25, 0x2C3430),
    ):
        put(nm, n, t, bedy(np.array(n), np.array(t)) + y, tilt(yw, a_, b_), pc)
    # the sign: turned so that the headlights and we can both read it
    sg = np.array([SIGN[0], 0, SIGN[1]])
    cam_ = np.array([12.9, 0, 19.6])
    lamp = np.array([13.5, 0, 13.8])
    u = (cam_ - sg) / np.linalg.norm(cam_ - sg) * 0.62 + (lamp - sg) / np.linalg.norm(
        lamp - sg
    ) * 0.38
    f = u[0] * N + u[2] * T
    ys = np.arctan2(-f[0], -f[2])
    put(
        "bord-e1",
        SIGN[0],
        SIGN[1],
        -3.12 - 2.55,
        Ry(ys) @ Rz(0.14) @ Rx(-0.05),
        0xFFFFFF,
        (0.80, 0.80, 0.66),
    )
    put(
        "amsterdammertje-oud",
        15.2,
        16.2,
        BED + 0.03,
        tilt(1.9, 1.35, 0.0),
        0x5C1A14,
        (0.8, 0.8, 0.6),
    )
    put("krat", 11.7, 17.75, BED - 0.05, tilt(0.6, 0.25, 0.30), 0x1F5A30, (0.75, 0.75, 0.55))
    put("afzetting", 8.6, 17.3, BED - 0.25, tilt(0.9, 0.45, 0.30), 0xFFFFFF, (0.55, 0.55, 0.42))
    Z.save(ROOT + "sets/onder.mset")
    # the water around: light from above, darkness below
    H = 128
    v = np.linspace(np.pi / 2, -np.pi / 2, H)[:, None, None]
    s = np.sin(v)
    d = np.array([0.10, 0.145, 0.070]) * (0.22 + 0.9 * np.clip(s, 0, 1) ** 0.8) + np.array(
        [1.05, 1.25, 0.70]
    ) * np.clip((s - 0.70) / 0.14, 0, 1)
    d = np.where(s < 0, np.array([0.012, 0.018, 0.009]) * (1 + s) + 0.002, d)
    cv2.imwrite(ROOT + "sets/onder.hdr", np.broadcast_to(d, (H, 2 * H, 3)).astype("f4")[..., ::-1])


# ---- the car on its way down -------------------------------------------------------------------------------------------------
TL = 2.35  # the front wheels find the bicycles


def sink(u):
    R1, p1 = REST
    x = max(0.0, TL - u)
    v = max(0.0, u - TL)
    h = 0.46 * x + 0.10 * x * x + (0.035 * np.exp(-v * 5) * abs(np.sin(v * 8)) if v else 0)
    n = 0.235 + 0.17 * float(ease(x / 1.6)) if x else None
    if n is None:
        n = 0.235 * float(
            np.interp(
                v,
                [0, 0.12, 0.26, 0.40, 0.52, 0.66, 0.80, 3],
                [1, 0.80, 0.40, -0.02, 0.10, 0.0, 0.025, 0],
            )
        )
    roll = 0.075 * np.sin(u * 1.15 + 0.4) * float(ease(x / 1.2)) + 0.03 * np.exp(-v * 4) * np.sin(
        v * 9
    )
    yaw = 0.12 * x
    c = np.array([0, 0.3, 1.45])
    R = Ry(yaw) @ R1 @ Rx(n) @ Rz(roll)
    return R, p1 + UP * h + R1 @ c - R @ c


def ico(k):
    f = (1 + 5**0.5) / 2
    V = np.array(
        [
            [-1, f, 0],
            [1, f, 0],
            [-1, -f, 0],
            [1, -f, 0],
            [0, -1, f],
            [0, 1, f],
            [0, -1, -f],
            [0, 1, -f],
            [f, 0, -1],
            [f, 0, 1],
            [-f, 0, -1],
            [-f, 0, 1],
        ],
        float,
    )
    F_ = np.array(
        [
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ]
    )
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    for _ in range(k):
        E = {}
        V = list(V)
        G = []

        def mid(a, b):
            q = (min(a, b), max(a, b))
            if q not in E:
                m = np.array(V[a]) + V[b]
                V.append(m / np.linalg.norm(m))
                E[q] = len(V) - 1
            return E[q]

        for a, b, c in F_:
            x, y, z = mid(a, b), mid(b, c), mid(c, a)
            G += [[a, x, z], [b, y, x], [c, z, y], [x, y, z]]
        V = np.array(V)
        F_ = np.array(G)
    return V, F_


class Bubbles:
    """air on its way up: born on the car, first dragged along, then rising with a wobble"""

    def __init__(s, T_end, seed=2):
        g = np.random.default_rng(seed)
        S_ = deuk.shell()
        D_ = deuk.dent([6.4], name="anim")[0] if False else None
        V = np.concatenate([q[2] for q in S_ if q[0] != 13])
        V = V[g.permutation(len(V))[:60000]]
        b = []
        for u in np.arange(-0.35, T_end, 1 / 48):  # where the body goes through the surface
            R, p = sink(u)
            R2, p2 = sink(u + 0.02)
            W_ = V @ R.T + p
            on = np.abs(W_[:, 1] - WATER) < 0.05
            m = np.flatnonzero(on)
            if len(m):
                j = g.choice(m, 46)
                vel = (V[j] @ R2.T + p2 - W_[j]) / 0.02
                b.append(
                    np.c_[
                        np.full(46, u) + g.random(46) / 48,
                        W_[j] + g.normal(size=(46, 3)) * 0.02 - UP * 0.03,
                        vel * 0.8 + g.normal(size=(46, 3)) * 0.22,
                        g.lognormal(np.log(0.0062), 0.50, 46),
                    ]
                )
        src = [
            ((0, 0.86, 1.55), (0.62, 0.03, 0.35), 260, 0.0066),
            ((0, 1.36, -0.3), (0.62, 0.02, 0.85), 240, 0.0075),
            ((0, 0.95, -1.95), (0.60, 0.03, 0.25), 110, 0.0070),
            ((0.80, 0.45, 1.35), (0.05, 0.10, 0.25), 120, 0.006),
            ((-0.80, 0.45, 1.35), (0.05, 0.10, 0.25), 120, 0.006),
            ((0.80, 0.45, -1.35), (0.05, 0.10, 0.25), 70, 0.006),
            ((-0.80, 0.45, -1.35), (0.05, 0.10, 0.25), 70, 0.006),
            ((0.74, 1.20, 0.55), (0.03, 0.05, 0.12), 70, 0.011),
            ((-0.74, 1.20, 0.55), (0.03, 0.05, 0.12), 70, 0.011),
            ((0.70, 1.30, -0.6), (0.05, 0.03, 0.2), 16, 0.024),
            ((0, 0.92, 2.0), (0.5, 0.03, 0.05), 22, 0.017),
        ]
        for c, e, rate, r0 in src:
            k = int(rate * (T_end + 0.2))
            u = g.random(k) * (T_end + 0.2) - 0.2
            gust = (
                0.35
                + 0.65 * (0.5 + 0.5 * np.sin(u * 5.1 + c[2] * 3) * np.sin(u * 2.3 + c[0]))
                + 1.6 * np.exp(-(((u - TL - 0.16) / 0.16) ** 2))
            )
            ok = g.random(k) < gust
            u = u[ok]
            for x in u:
                R, p = sink(x)
                R2, p2 = sink(x + 0.02)
                l = np.array(c) + g.normal(size=3) * np.array(e)
                q = R @ l + p
                if q[1] < WATER - 0.03:
                    b.append(
                        np.r_[
                            x,
                            q,
                            ((R2 @ l + p2) - q) / 0.02 * 0.6 + g.normal(size=3) * 0.10,
                            g.lognormal(np.log(r0), 0.40),
                        ][None]
                    )
        for x in g.normal(TL + 0.05, 0.10, 900):  # air shaken out of the bicycles
            n, t = g.normal(12.0, 1.2), g.normal(14.3, 0.8)
            b.append(
                np.r_[
                    x,
                    w(n, g.uniform(BED + 0.2, -3.75), t),
                    g.normal(size=3) * 0.18 + UP * 0.1,
                    g.lognormal(np.log(0.0068), 0.5),
                ][None]
            )
        s.b = np.concatenate(b)
        g2 = np.random.default_rng(9)
        s.ph = g2.random((len(s.b), 3)) * 6.28
        s.fr = g2.uniform(4, 7, len(s.b))
        print("bubbles", len(s.b), flush=True)

    def at(s, t):
        """positions and radii of the bubbles alive at t"""
        a = t - s.b[:, 0]
        r = s.b[:, 7]
        ris = np.clip(0.23 + 3.2 * np.sqrt(9.81 * r) * 0.32, 0.2, 0.62)
        tau = 0.16 + 4 * r
        k = 1 - np.exp(-np.maximum(a, 0) / tau)
        p = s.b[:, 1:4] + s.b[:, 4:7] * (tau * k)[:, None]
        p = p + UP * (ris * (np.maximum(a, 0) - tau * k))[:, None]
        am = np.minimum(0.018, 1.6 * r + 0.004) * k
        p[:, 0] += am * np.sin(s.fr * a * 2 + s.ph[:, 0])
        p[:, 2] += am * np.cos(s.fr * a * 2 + s.ph[:, 1])
        ok = (a > 0) & (p[:, 1] + r < WATER - 0.004)
        return p, r, ok


if __name__ == "__main__":
    if "look" in sys.argv:
        L, al, R_, gx, gy = surface(1.3, w(12.9, -3.95, 19.6))
        print(
            "slopes",
            gx.std(),
            gy.std(),
            "open",
            (al > 127).mean(),
            "mirror",
            (R_ >= 1).mean(),
            "L",
            L.max(),
            L.mean(),
        )
        f = lambda a: np.ascontiguousarray(np.moveaxis(a, 0, 1)[::-1])
        cv2.imwrite(
            ROOT + "views/onder.jpg",
            np.hstack(
                [
                    cv2.cvtColor(f(al), cv2.COLOR_GRAY2BGR),
                    (np.clip(f(L)[..., ::-1] / 3, 0, 1) ** (1 / 2.2) * 255).astype("u1"),
                ]
            ),
        )
    else:
        build()
