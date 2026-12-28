"""bodem.py: the bed of the canal for s13, second version -> sets/onder.mset and clips/vol/wier-s13.mset.
Scanned mud with autumn leaves (Poly Haven "Mud Forest", CC0) as real relief, its picture laid out as the camera sees it (angle x log distance),
so that a pixel near the lens is as fine as one far off. On the bicycles: silt on everything that faces up, mussels in clusters, weed in the current.
bodem.py [set] [wier]"""

import sys
import onder
from onder import *
from kits import kit_, parts
import fles

PH = ROOT + "dl/ph/mud_forest/"
TILE = 2.35
AMP = 0.092
EYE = np.array([12.95, 19.78])
A0, A1 = np.radians([-47, 43])
R0, R1 = 0.20, 15.0
_s = {}


def src(k):
    if k not in _s:
        if k == "d":
            a = cv2.imread(PH + "disp.png", cv2.IMREAD_UNCHANGED)[..., 0].astype("f4") / 65535
            a = cv2.GaussianBlur(np.pad(a, 24, mode="wrap"), (0, 0), 3.5)[24:-24, 24:-24]
        else:
            a = lin(cv2.imread(PH + "diff.jpg")[..., ::-1] / 255.0).astype("f4")
        _s[k] = a
    return _s[k]


def tile(k, n, t, ang, off, scale=1.0, blur=0.0):
    a = src(k)
    c, s = np.cos(ang), np.sin(ang)
    u = ((n * c - t * s) / TILE * scale + off[0]) * 4096
    v = ((n * s + t * c) / TILE * scale + off[1]) * 4096
    return cv2.remap(
        a,
        (u % 4096).astype("f4"),
        (v % 4096).astype("f4"),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_WRAP,
    )


def soft(x, a, b):
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def layers(n, t):
    return soft(
        noise(n, t, 1.1, 21) + 0.35 * noise(n, t, 5.0, 22), -0.22, 0.22
    )  # which of the two lays of the scan lies on top


LAYS = ((0.55, (0.31, 0.72)), (2.65, (0.08, 0.44)))


def relief(n, t):
    k = layers(n, t)
    h = (1 - k) * tile("d", n, t, *LAYS[0]) + k * tile("d", n, t, *LAYS[1])
    return (h - 0.576) * AMP


def height(n, t):
    return bedy(n, t) + relief(n, t)


def fan(rows, cols):
    a = np.linspace(A0, A1, cols)
    r = np.geomspace(R0, R1, rows)
    A, R_ = np.meshgrid(a, r)
    return EYE[0] + R_ * np.sin(A), EYE[1] - R_ * np.cos(A)


SILT = np.array([0.150, 0.132, 0.078])


def bed(Z):
    n, t = fan(1400, 1200)
    Y = height(n, t)
    P = (W0 + n[..., None] * N + t[..., None] * T + Y[..., None] * UP).reshape(-1, 3)
    H_, W_ = n.shape
    uv = np.stack(
        np.meshgrid((np.arange(W_) + 0.5) / W_, 1 - (np.arange(H_) + 0.5) / H_), -1
    ).reshape(-1, 2)
    i = np.arange(n.size).reshape(n.shape)
    tr = np.stack(
        [i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, :-1], i[1:, 1:], i[:-1, 1:]], -1
    ).reshape(-1, 3)
    g = np.cross(P[tr[0, 1]] - P[tr[0, 0]], P[tr[0, 2]] - P[tr[0, 0]])
    tr = tr if g[1] > 0 else tr[:, ::-1]
    n, t = fan(4096, 4096)
    k = layers(n, t)[..., None]
    c = (1 - k) * tile("a", n, t, *LAYS[0]) + k * tile("a", n, t, *LAYS[1])
    h = relief(n, t)
    h2 = cv2.GaussianBlur(h.astype("f4"), (0, 0), 40)
    lum = c.mean(-1, keepdims=True)
    c = c / lum.mean() * 0.082
    c = (
        c.mean(-1, keepdims=True) * 0.42 + c * 0.58
    )  # under a film of silt nothing is bright or very coloured
    s = np.clip(
        0.58 + 0.30 * noise(n, t, 3.1, 31) + 0.16 * noise(n, t, 13.0, 32) - 9.0 * (h - h2),
        0.22,
        0.93,
    )[..., None]
    c = c * (1 - s) + SILT * s * (1 + 0.12 * noise(n, t, 47.0, 33))[..., None]
    im = (np.clip(kits_enc(c), 0, 1) * 255 + 0.5).astype("u1")[..., ::-1]
    Z.put(Z.mesh(P, None, uv, tr), Z.mat(a=[1, 1, 1], r=0.95, ta=Z.image(im, 93), clamp=True))
    # around it, for shade and light: the old smooth bed, a little lower
    a = np.linspace(0.0, 24, 150)
    b = np.linspace(2, 26, 150)
    A, B = np.meshgrid(a, b, indexing="ij")
    Y = bedy(A, B) - 0.09
    P = (W0 + A[..., None] * N + B[..., None] * T + Y[..., None] * UP).reshape(-1, 3)
    i = np.arange(A.size).reshape(A.shape)
    tr = np.stack(
        [i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, :-1], i[1:, 1:], i[:-1, 1:]], -1
    ).reshape(-1, 3)
    g = np.cross(P[tr[0, 1]] - P[tr[0, 0]], P[tr[0, 2]] - P[tr[0, 0]])
    tr = tr if g[1] > 0 else tr[:, ::-1]
    Z.put(Z.mesh(P, None, None, tr), Z.mat(a=[0.095, 0.085, 0.052], r=0.95))


from kits import enc as kits_enc

THINGS = []


def things():
    """everything that lies there: (kit, rotation, place, paint, tone)"""
    if THINGS:
        return THINGS
    yaw = np.arctan2(HEAD[0], HEAD[2])
    put = lambda nm, n, t, y, R, paint=0x2A2C28, tone=(0.50, 0.52, 0.34): THINGS.append(
        (nm, R, w(n, y, t), paint, tone)
    )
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
    return THINGS


def soup():
    """all triangles of those things in the world: corners (m,3,3), normals, area, which thing"""
    P = []
    I = []
    for j, (nm, R, p, _, _) in enumerate(things()):
        d = kit_(nm, 0)[0]
        q = d["p"] @ R.T + p
        P.append(q[d["tri"]])
        I.append(np.full(len(d["tri"]), j))
    P = np.concatenate(P)
    I = np.concatenate(I)
    g = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    a = np.linalg.norm(g, axis=1)
    ok = a > 1e-9
    return P[ok], g[ok] / a[ok, None], a[ok] / 2, I[ok]


def nt(p):
    q = p - W0
    return q @ N, q @ T


def pick(P, a, k, g):
    j = g.choice(len(P), k, p=a / a.sum())
    u, v = g.random(k), g.random(k)
    f = u + v > 1
    u = np.where(f, 1 - u, u)
    v = np.where(f, 1 - v, v)
    return j, P[j, 0] + (P[j, 1] - P[j, 0]) * u[:, None] + (P[j, 2] - P[j, 0]) * v[:, None]


def lumps(p, f, seed):  # noise in space, for clusters
    r = np.random.default_rng(seed)
    h = 0
    for _ in range(14):
        d = r.normal(size=3)
        d /= np.linalg.norm(d)
        h = h + np.sin(p @ d * f * r.uniform(0.6, 1.7) + r.random() * 6.28)
    return h / 3.7


def silt(Z, S):
    """what has settled on top: the faces that look up, once more, a little higher, with holes"""
    P, n, a, _ = S
    up = n[:, 1] * np.where(n[:, 1] < 0, -1, 1)
    m = up > 0.42
    Q = P[m]
    q = n[m] * np.where(n[m][:, 1:2] < 0, -1, 1)
    x, y = nt(Q.reshape(-1, 3))
    keep = Q[..., 1].mean(1) > BED - 0.1
    Q = Q[keep]
    q = q[keep]
    v = (Q + q[:, None] * 0.0016 + UP * 0.0014).reshape(-1, 3)
    x, y = nt(v)
    uv = np.stack([x, y], -1) / 0.24 + np.c_[v[:, 1], v[:, 1] * 0.7]
    c = SILT * 1.05 * (1 + 0.30 * lumps(v, 9.0, 3)[:, None] + 0.15 * lumps(v, 41.0, 4)[:, None])
    t = np.arange(len(v)).reshape(-1, 3)
    g = np.cross(Q[:, 1] - Q[:, 0], Q[:, 2] - Q[:, 0])
    f = (g * q).sum(1) < 0
    t[f] = t[f][:, ::-1]
    r = np.random.default_rng(6)
    h = np.zeros((512, 512), "f4")
    for s, k in ((3, 1.0), (9, 1.3), (26, 1.2)):
        b = cv2.GaussianBlur(
            np.pad(r.normal(size=(512, 512)).astype("f4"), 96, mode="wrap"), (0, 0), s
        )[96:-96, 96:-96]
        h += b / b.std() * k
    al = np.clip(128 + (h / h.std() + 0.75) * 70, 0, 255).astype("u1")
    Z.put(
        Z.mesh(v, np.repeat(q, 3, 0), uv, t, paint=np.clip(c, 0.02, 1)),
        Z.mat(a=[1, 1, 1], r=0.95, tal=Z.image(al, 92), acut=0.5),
    )
    print("silt", len(t))


def mussel(Z, seed):
    v, f = ico(2)
    r = np.random.default_rng(seed)
    x = (v[:, 0] + 1) / 2
    wd = np.interp(x, [0, 0.15, 0.5, 0.8, 1], [0.25, 0.62, 1.0, 0.95, 0.7])
    p = np.stack([v[:, 0], v[:, 1] * 0.40 * wd, v[:, 2] * 0.50 * wd], -1)
    p[:, 1] *= 1 - 0.35 * np.exp(-((p[:, 2] / 0.08) ** 2)) * (np.abs(v[:, 1]) < 0.35)
    d = np.hypot((p[:, 0] + 1), p[:, 2] * 1.2)
    b = 0.5 + 0.5 * np.sin(d * 17 + r.random() * 6)
    c = np.array([0.030, 0.026, 0.022]) * (1 - b[:, None] * 0.6) + np.array([0.21, 0.18, 0.12]) * (
        b[:, None] * 0.6
    ) * (0.4 + 0.6 * x[:, None])
    return Z.mesh(p, None, None, f, paint=np.clip(c, 0.01, 1))


def frame_of(n, g):
    a = np.cross(n, g.normal(size=n.shape))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    return a, n, np.cross(a, n)


def mussels(Z, S, g):
    P, n, a, I = S
    near = np.isin(I, [0, 1, 2, 3, 5, 6, 9, 10, 11])
    j, p = pick(P[near], a[near], 26000, g)
    nn = n[near][j]
    ok = (lumps(p, 5.2, 8) > 0.55) & (p[:, 1] > BED - 0.05)
    p, nn = p[ok][:2600], nn[ok][:2600]
    nn = nn * np.where(nn @ UP < -0.2, -1, 1)[:, None]
    M = [mussel(Z, k) for k in range(4)]
    m = Z.mat(a=[1, 1, 1], r=0.42, cc=0.5, cr=0.3)
    X, Y, Z_ = frame_of(nn, g)
    s = g.uniform(0.0055, 0.0125, len(p))
    for i in range(len(p)):
        Z.put(
            M[i % 4],
            m,
            np.concatenate(
                [
                    X[i] * s[i],
                    (Y[i] * 0.8 + UP * 0.2) * s[i],
                    Z_[i] * s[i],
                    p[i] + Y[i] * s[i] * 0.22,
                ]
            ),
        )
    print("mussels", len(p))


def brick(Z, seed, l=0.204, b=0.080, h=0.067):
    """a paving brick: rounded, chipped, silt on its upper side is added by the caller's rotation"""
    r = np.random.default_rng(seed)
    k = 9
    F = []
    V = []
    o = 0
    for ax in range(3):
        for sg in (-1, 1):
            u, v = np.meshgrid(np.linspace(-1, 1, k), np.linspace(-1, 1, k), indexing="ij")
            q = np.zeros((k * k, 3))
            q[:, ax] = sg
            q[:, (ax + 1) % 3] = u.ravel()
            q[:, (ax + 2) % 3] = v.ravel()
            i = np.arange(k * k).reshape(k, k)
            t = np.stack(
                [i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, :-1], i[1:, 1:], i[:-1, 1:]], -1
            ).reshape(-1, 3)
            t = t if sg > 0 else t[:, ::-1]
            V.append(q)
            F.append(t + o)
            o += k * k
    V = np.concatenate(V)
    F = np.concatenate(F)
    half = np.array([l, h, b]) / 2
    q = V * half
    rd = 0.007
    c = np.clip(q, -(half - rd), half - rd)
    d = q - c
    L = np.linalg.norm(d, axis=1, keepdims=True)
    q = c + d / np.maximum(L, 1e-9) * np.minimum(L, rd)
    q += (lumps(q, 70.0, seed) * 0.0011 + np.minimum(0, lumps(q, 24.0, seed + 50) + 0.55) * 0.004)[
        :, None
    ] * (q / np.linalg.norm(q, axis=1, keepdims=True))
    return q, F


def bricks(Z, g):
    m = Z.mat(a=[1, 1, 1], r=0.9)
    k = 0
    for c, cnt, sp in (
        ((11.2, 18.35), 5, 0.20),
        ((14.1, 17.7), 7, 0.30),
        ((12.75, 16.0), 6, 0.45),
        ((9.8, 17.4), 6, 0.40),
        ((14.9, 15.2), 7, 0.5),
        ((13.6, 18.55), 3, 0.16),
    ):
        for _ in range(cnt):
            n, t = c[0] + g.normal() * sp, c[1] + g.normal() * sp
            R = tilt(
                g.random() * 6.28,
                g.normal() * 0.34,
                g.normal() * 0.30 + (np.pi / 2 if g.random() < 0.25 else 0),
            )
            q, F = brick(Z, 100 + k)
            p = q @ R.T + w(
                n,
                float(height(np.array([[n]]), np.array([[t]]))[0, 0]) + g.uniform(-0.026, 0.004),
                t,
            )
            nn = mset.normals(p, F)
            s = np.clip((nn[:, 1] + 0.35) / 0.8, 0, 1) * np.clip(
                0.74 + 0.40 * lumps(p, 30.0, k), 0.15, 0.97
            )
            col = (
                np.array([[0.105, 0.050, 0.036], [0.078, 0.045, 0.036], [0.118, 0.070, 0.043]])[
                    k % 3
                ]
                * (1 + 0.25 * lumps(p, 60.0, k + 9))[:, None]
            )
            Z.put(
                Z.mesh(
                    p,
                    nn,
                    None,
                    F,
                    paint=np.clip(col * (1 - s[:, None]) + SILT * s[:, None], 0.01, 1),
                ),
                m,
            )
            k += 1
    print("bricks", k)


def bottles(Z, g):
    m = Z.mat(a=[1, 1, 1], r=0.16, cc=0.9, cr=0.06)
    for k, (n, t, yw, lean, up_) in enumerate(
        (
            (11.95, 18.42, 0.9, 1.50, 0.022),
            (14.05, 18.05, 2.6, 1.42, 0.024),
            (13.0, 16.9, 4.1, 1.62, 0.02),
            (10.9, 17.6, 5.2, 1.2, 0.035),
            (12.45, 17.75, 0.2, 0.42, -0.03),
            (14.6, 16.6, 3.3, 1.5, 0.02),
            (9.6, 16.9, 1.7, 1.45, 0.02),
        )
    ):
        p, _, F = lathe(fles.PROF, 36)
        p = p - UP * 0.09
        R = Ry(yw) @ Rx(lean)
        q = p @ R.T + w(n, float(height(np.array([[n]]), np.array([[t]]))[0, 0]) + up_, t)
        nn = mset.normals(q, F)
        o = (nn * (q - q.mean(0))).sum(1).mean() < 0
        F = F[:, ::-1] if o else F
        nn = mset.normals(q, F)
        s = np.clip((nn[:, 1] - 0.30) / 0.45, 0, 1) * np.clip(
            0.70 + 0.5 * lumps(q, 34.0, k + 3), 0, 0.95
        )
        col = np.array([[0.020, 0.055, 0.022], [0.060, 0.030, 0.010]])[k % 3 == 1 and 1 or 0]
        Z.put(
            Z.mesh(
                q, nn, None, F, paint=np.clip(col * (1 - s[:, None]) + SILT * s[:, None], 0.005, 1)
            ),
            m,
        )


def build():
    from mset import Set as S_

    Z = S_()
    bed(Z)
    g = np.random.default_rng(17)
    for nm, R, p, paint, tone in things():
        for m, k in kits.parts(Z, nm, 0, paint, tone=tone):
            Z.put(m, k, np.concatenate([R.T.ravel(), p]))
    S = soup()
    silt(Z, S)
    mussels(Z, S, g)
    bricks(Z, g)
    bottles(Z, g)
    Z.save(ROOT + "sets/onder.mset")


class Weed:
    """strands of weed: where they hold on, how long, how they sway"""

    def __init__(s, k=760, seed=5):
        g = np.random.default_rng(seed)
        P, n, a, I = soup()
        near = np.isin(I, [0, 1, 2, 3, 5, 6, 7, 9, 10, 11]) & (np.abs(n[:, 1]) > 0.25)
        j, p = pick(P[near], a[near], 9000, g)
        n_, t_ = nt(p)
        ok = (lumps(p, 3.4, 18) > 0.18) & (p[:, 1] > bedy(n_, t_) + 0.10) & (t_ < 18.6)
        p = p[ok][:k]
        m = 60
        q = np.stack([g.uniform(9.5, 16, m * 6), g.uniform(12.5, 18.6, m * 6)], 1)
        b = noise(q[:, 0], q[:, 1], 1.7, 41) > 0.55
        q = q[b][:m]
        hq = (
            np.concatenate([height(x[None, None, 0], x[None, None, 1]).ravel() for x in q])
            if len(q)
            else np.zeros(0)
        )
        s.p = np.concatenate([p, W0 + q[:, :1] * N + q[:, 1:] * T + (hq - 0.01)[:, None] * UP])
        s.n = len(s.p)
        s.L = g.lognormal(np.log(0.17), 0.55, s.n).clip(0.05, 0.62)
        s.wd = g.uniform(0.0024, 0.0058, s.n) * (1 + s.L)
        s.a = g.random(s.n) * 6.28
        s.ph = g.random((s.n, 3)) * 6.28
        s.stiff = g.uniform(0.25, 0.8, s.n)
        s.col = np.stack(
            [g.uniform(0.09, 0.17, s.n), g.uniform(0.13, 0.21, s.n), g.uniform(0.035, 0.06, s.n)], 1
        )
        s.seg = 13
        print("weed", s.n)

    def at(s, u):
        """vertices of all strands u seconds into the shot; a push when the wheels land"""
        x, y = nt(s.p)
        k = np.linspace(0, 1, s.seg)[None]
        v = max(0.0, u - TL)
        kick = (
            np.exp(-(((np.hypot(x - 12.2, y - 14.4) - 1.9 * v) / 0.55) ** 2))
            * np.exp(-v * 0.9)
            * (v > 0)
            * 1.5
        )
        dv = np.stack([x - 12.2, y - 14.4], 1)
        dv /= np.linalg.norm(dv, axis=1, keepdims=True) + 1e-6
        sway = 0.34 * np.sin(u * 1.15 + s.ph[:, 0] + 0.5 * x) + 0.20 * np.sin(
            u * 2.3 + s.ph[:, 1] + 0.7 * y
        )
        fl = (
            (0.42 + sway)[:, None] * N
            + (0.16 + 0.5 * np.sin(u * 0.9 + s.ph[:, 2]) * 0.5)[:, None] * T
            + kick[:, None] * (dv[:, :1] * N + dv[:, 1:] * T)
        )
        up = s.stiff[:, None] * UP
        d = fl[:, None] * (k**0.7)[..., None] + up[:, None] * (1.25 - k)[..., None]
        wv = 0.35 * np.sin(k * 7 - u * 2.6 + s.ph[:, :1]) * k
        side = np.cross(fl, UP)
        side /= np.linalg.norm(side, axis=1, keepdims=True) + 1e-9
        d = d + side[:, None] * wv[..., None]
        d /= np.linalg.norm(d, axis=2, keepdims=True)
        c = (
            np.concatenate(
                [np.zeros((s.n, 1, 3)), np.cumsum((d[:, 1:] + d[:, :-1]) / 2, 1) / (s.seg - 1)], 1
            )
            * s.L[:, None, None]
            + s.p[:, None]
        )
        b = np.cos(s.a)[:, None] * N + np.sin(s.a)[:, None] * T
        b = b[:, None] - (b[:, None] * d).sum(2, keepdims=True) * d
        b /= np.linalg.norm(b, axis=2, keepdims=True) + 1e-9
        h = (s.wd[:, None] * (1 - k**3) * (0.55 + 0.45 * np.sin(k * np.pi)))[..., None] * b
        n_ = np.cross(d, b)
        V = np.stack([c - h, c + h], 2).reshape(-1, 3)
        return V, np.repeat(n_, 2, 1).reshape(-1, 3)

    def tri(s):
        i = np.arange(s.n * s.seg * 2).reshape(s.n, s.seg, 2)
        return np.stack(
            [i[:, :-1, 0], i[:, :-1, 1], i[:, 1:, 1], i[:, :-1, 0], i[:, 1:, 1], i[:, 1:, 0]], -1
        ).reshape(-1, 3)

    def paint(s):
        return (
            np.repeat(s.col, s.seg * 2, 0)
            * np.tile(np.repeat(np.linspace(0.65, 1.25, s.seg), 2), s.n)[:, None]
        )


def wier(name="s13"):
    s = SH[name]
    n = s["n"]
    C = Clip(n)
    W_ = Weed()
    m = C.mat(a=[1, 1, 1], r=0.6, dt=0.45)
    t = W_.tri()
    pt = np.clip(W_.paint(), 0.01, 1)
    for f in range(n):
        a, b = W_.at(f / FPS), W_.at((f + 0.5) / FPS)
        C.rec(f, C.mesh(a[0], a[1], None, t, paint=pt, p2=b[0], n2=b[1]), m, (I3, np.zeros(3)))
    f = f"{ROOT}clips/vol/wier-{name}.mset"
    C.save(f + ".t")
    os.replace(f + ".t", f)


if __name__ == "__main__":
    A = sys.argv[1:] or ["set", "wier"]
    if "set" in A:
        build()
    if "wier" in A:
        wier()
