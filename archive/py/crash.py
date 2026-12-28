"""crash.py: writes the crash scene for the engine's rigid world, runs it, reads the track back.
World = local + O. Quay frame: E0 a point on the quay edge, T along it to the north, N out over the water."""

from film_paths import ROOT as _root
import sys
import json, struct, subprocess, numpy as np

ROOT = _root
T = np.array([0.4932, 0, -0.8699])
SLIDE = 5.7
O = np.array([-360.0, 0, -527.0]) + SLIDE * T
E0 = np.array([2.0, 0, 1.0])
N = np.array([0.8699, 0, 0.4932])
UP = np.array([0, 1.0, 0])
ROAD, STRIP, WATER, BED = -0.11, 0.02, -2.20, -4.55
KERB = 1.45  # kerb line this far inside the edge
CG = np.array([0, 0.52, 0.05])  # centre of gravity in car space


def qmul(a, b):
    x, y, z, w = a
    X, Y, Z, W = b
    return np.array(
        [
            w * X + x * W + y * Z - z * Y,
            w * Y - x * Z + y * W + z * X,
            w * Z + x * Y - y * X + z * W,
            w * W - x * X - y * Y - z * Z,
        ]
    )


def qax(ax, deg):
    a = np.radians(deg) / 2
    return np.r_[np.asarray(ax, float) / np.linalg.norm(ax) * np.sin(a), np.cos(a)]


def qrot(q, v):
    q = np.asarray(q)
    v = np.asarray(v, float)
    t = 2 * np.cross(q[..., :3], v)
    return v + q[..., 3:4] * t + np.cross(q[..., :3], t)


def qmat(q):
    x, y, z, w = np.moveaxis(np.asarray(q), -1, 0)
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


def qfrom(R):
    from scipy.spatial.transform import Rotation as Q

    return Q.from_matrix(R).as_quat()


def quay(n, y, t):
    return E0 + N * n + T * t + UP * y


F = lambda a: [float(x) for x in np.asarray(a).ravel()]


def box(h, o=(0, 0, 0), q=(0, 0, 0, 1), s="steel", f=1.0, e=1.0):
    return dict(k="b", h=F(h), o=F(o), q=F(q), s=s, f=f, e=e)


def cap(r, a, b, s="steel", f=1.0, e=1.0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    L = np.linalg.norm(d)
    d /= L
    y = np.array([0, 1.0, 0])
    c = np.cross(y, d)
    w = 1 + d[1]
    q = np.r_[c, w] if w > 1e-6 else np.array([1.0, 0, 0, 0])
    q /= np.linalg.norm(q)
    return dict(
        k="c", r=r, hh=float(max(L / 2 - 0 * r, 0.001)), o=F((a + b) / 2), q=F(q), s=s, f=f, e=e
    )


def ball(r, o, s="steel", f=1.0, e=1.0):
    return dict(k="s", r=r, o=F(o), s=s, f=f, e=e)


class Scene:
    def __init__(s, **k):
        s.d = dict(bodies=[], joints=[], soup=[], cars=[], **k)
        s.names = []

    def body(s, name, p, q, c, m, **k):
        s.d["bodies"].append(
            dict(
                p=F(p),
                q=F(q),
                c=c,
                m=float(m),
                **{
                    a: (F(b) if isinstance(b, (tuple, list, np.ndarray)) else b)
                    for a, b in k.items()
                },
            )
        )
        s.names.append(name)
        return len(s.names) - 1

    def joint(s, a, b, w, k="f", **kw):
        """w: world point of the joint"""
        g = lambda i: (
            F(qrot(qconj(s.d["bodies"][i]["q"]), np.asarray(w) - np.array(s.d["bodies"][i]["p"])))
            if i >= 0
            else F(w)
        )
        s.d["joints"].append(
            dict(
                a=a,
                b=b,
                pa=g(a),
                pb=g(b),
                k=k,
                **{
                    x: (F(y) if isinstance(y, (tuple, list, np.ndarray)) else y)
                    for x, y in kw.items()
                },
            )
        )
        return len(s.d["joints"]) - 1

    def quad(s, a, b, c, d, surf="asphalt"):
        s.d["soup"].append(dict(p=F([a, b, c, d]), i=[0, 1, 2, 0, 2, 3], s=surf))

    def run(s, name):
        j = f"{ROOT}sim/{name}.json"
        t = f"{ROOT}sim/{name}.trk"
        json.dump(s.d, open(j, "w"))
        json.dump(s.names, open(f"{ROOT}sim/{name}.names", "w"))
        r = subprocess.run(
            [ROOT + "bloodshot/target/mokum_crash", j, t],
            capture_output=True,
            text=True,
            timeout=110,
        )
        print(r.stderr.strip()[-300:])
        return Track(name)


def qconj(q):
    q = np.asarray(q, float)
    return q * np.array([-1, -1, -1, 1])


class Track:
    def __init__(s, name):
        b = open(f"{ROOT}sim/{name}.trk", "rb").read()
        m, s.nf, s.nb, s.nw, nc, nk = struct.unpack("<6I", b[:24])
        s.dt = struct.unpack("<f", b[24:28])[0]
        o = 32

        def take(*sh):
            nonlocal o
            n = int(np.prod(sh))
            a = np.frombuffer(b, "<f4", n, o).reshape(sh)
            o += 4 * n
            return a

        P = take(s.nf, s.nb, 13)
        s.p, s.q, s.v, s.w = P[..., :3], P[..., 3:7], P[..., 7:10], P[..., 10:13]
        s.wh = take(s.nf, s.nw, 10)
        s.con = take(nc, 12)
        s.brk = take(nk, 7)
        s.names = json.load(open(f"{ROOT}sim/{name}.names"))
        s.ix = {n: i for i, n in enumerate(s.names)}
        s.scene = json.load(open(f"{ROOT}sim/{name}.json"))

    def at(s, b, t):
        """position and rotation of body b at time t"""
        f = np.clip(t / s.dt, 0, s.nf - 1.001)
        i = int(f)
        u = f - i
        q0, q1 = s.q[i, b].astype(float), s.q[i + 1, b].astype(float)
        q1 = q1 * (1 if q0 @ q1 >= 0 else -1)
        q = q0 * (1 - u) + q1 * u
        return s.p[i, b] * (1 - u) + s.p[i + 1, b] * u, q / np.linalg.norm(q)


POST, BARS = (
    1.92,
    ((0.92, 0.027, 1000.0, 3500.0), (0.60, 0.018, 350.0, 1300.0), (0.28, 0.018, 350.0, 1300.0)),
)  # height, radius, yield, break torque
RN = -0.28  # railing this far inside the edge


def bumps(n, t):
    """uneven clinkers: millimetres of settling, a few shallow ruts"""
    return (
        0.0045 * np.sin(n * 1.9 + t * 0.7)
        + 0.004 * np.sin(n * 0.83 - t * 1.31 + 1)
        + 0.003 * np.sin(n * 4.1 + t * 2.3 + 2)
        + 0.0025 * np.sin(-n * 3.1 + t * 5.2)
        + 0.006 * np.sin(n * 0.31 + t * 0.22 + 0.6)
    )


def add_ground(s, rough=1.0):
    far = 60
    R = ROAD
    a = np.arange(-104, 0, 0.45)
    a = np.r_[a[a < -KERB - 0.2], -KERB]
    b = np.arange(-72, 30, 0.6)
    A, B = np.meshgrid(a, b, indexing="ij")
    Y = R + rough * bumps(A, B) * np.clip((-KERB - A) / 0.6, 0, 1)
    V = E0 + A[..., None] * N + B[..., None] * T + Y[..., None] * UP
    i = np.arange(A.size).reshape(A.shape)
    q = np.stack(
        [i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, :-1], i[1:, 1:], i[:-1, 1:]], -1
    ).reshape(-1, 3)
    c = np.cross(
        V.reshape(-1, 3)[q[0, 1]] - V.reshape(-1, 3)[q[0, 0]],
        V.reshape(-1, 3)[q[0, 2]] - V.reshape(-1, 3)[q[0, 0]],
    )
    q = q if c[1] > 0 else q[:, ::-1]
    s.d["soup"].append(dict(p=F(V.round(4)), i=[int(x) for x in q.ravel()], s="asphalt"))
    s.quad(
        quay(-KERB, R, -far),
        quay(-KERB, STRIP, -far),
        quay(-KERB, STRIP, far),
        quay(-KERB, R, far),
        "concrete",
    )
    s.quad(
        quay(0, STRIP, -far),
        quay(0, STRIP, far),
        quay(-KERB, STRIP, far),
        quay(-KERB, STRIP, -far),
        "concrete",
    )
    s.quad(
        quay(0, BED - 1, -far),
        quay(0, BED - 1, far),
        quay(0, STRIP, far),
        quay(0, STRIP, -far),
        "concrete",
    )
    s.quad(quay(0, BED, -far), quay(26, BED, -far), quay(26, BED, far), quay(0, BED, far), "dirt")


CARBOX = [
    box((0.86, 0.215, 2.27), (0, 0.475, -0.06), s="steel", f=0.8, e=0.5),
    box((0.79, 0.10, 0.72), (0, 0.80, 1.42), qax((1, 0, 0), 7), f=0.6, e=0.4),
    box((0.79, 0.10, 0.62), (0, 0.85, -1.72), f=0.6, e=0.4),
    box((0.62, 0.24, 0.72), (0, 1.13, -0.42), f=0.6, e=0.4),
    box((0.62, 0.02, 0.44), (0, 1.12, 0.66), qax((1, 0, 0), 61), s="glass", f=0.6, e=0.4),
]


def add_car(s, p, az, v, keys, grip=0.52, drive=2800.0, wv=(0, 0, 0)):
    """p: ground point under the middle of the axles, az: compass heading"""
    th = np.arctan2(np.sin(np.radians(az)), -np.cos(np.radians(az)))
    q = np.array([0, np.sin(th / 2), 0, np.cos(th / 2)])
    fwd = np.array([np.sin(np.radians(az)), 0, -np.cos(np.radians(az))])
    cs = []
    for c in CARBOX:
        c = dict(c)
        c["o"] = F(np.array(c["o"]) - CG)
        cs.append(c)
    m = 1350.0
    b = s.body(
        "car",
        np.asarray(p, float) + qrot(q, CG),
        q,
        cs,
        m,
        v=fwd * v,
        w=wv,
        i=(2050.0, 2300.0, 520.0),
        slp=False,
        ld=0.01,
        ad=0.02,
    )
    my = 0.311 - CG[1] + 0.23
    W = []
    for k, (x, z) in enumerate(((0.752, 1.38), (-0.752, 1.38), (0.752, -1.38), (-0.752, -1.38))):
        W.append(
            dict(
                m=F((x, my, z - CG[2])),
                r=0.311,
                w=0.2,
                drv=k > 1,
                st=k < 2,
                bb=1.0 if k < 2 else 0.75,
                rest=0.32,
                k=34000.0,
                grip=grip,
                pair=[1, 0, 3, 2][k],
            )
        )
    s.d["cars"].append(dict(b=b, wheels=W, keys=[F(k) for k in keys], drive=drive, brake=4500.0))
    return b


def add_rail(s, t0, t1, live0, live1, seg=5):
    """posts every POST metres with three bars; between live0..live1 they can bend and break"""
    k0, k1 = int(np.ceil(t0 / POST)), int(np.floor(t1 / POST))
    posts = {}
    q0 = qfrom(np.stack([N, UP, -T], 1))  # local x = N, z = -T
    for k in range(k0, k1 + 1):
        live = live0 <= k * POST <= live1
        c = quay(RN, STRIP + 0.5, k * POST)
        b = s.body(f"post{k}", c, q0, [box((0.032, 0.5, 0.032), f=0.6, e=0.5)], 26.0, st=not live)
        posts[k] = b
        if live:
            s.joint(b, -1, quay(RN, STRIP, k * POST), yt=2200.0, bt=6500.0, bi=70.0, yr=0.5)
    for k in range(k0, k1):
        for j, (h, r, yt, bt) in enumerate(BARS):
            live = live0 - 0.1 <= k * POST and (k + 1) * POST <= live1 + 0.1
            L = POST / seg
            pr = None
            for i in range(seg):
                a, b_ = (
                    quay(RN, STRIP + h, k * POST + i * L),
                    quay(RN, STRIP + h, k * POST + (i + 1) * L),
                )
                c = (a + b_) / 2
                hw = L / 2 - r * 0.5
                b = s.body(
                    f"bar{k}.{j}.{i}",
                    c,
                    q0,
                    [cap(r, (0, 0, hw), (0, 0, -hw), f=0.5, e=0.5)],
                    (5.2 if j == 0 else 3.4) * L,
                    st=not live,
                )
                if live:
                    if i == 0:
                        s.joint(
                            b, posts[k], a, yt=yt, bt=bt * 0.7, bi=34.0 if j == 0 else 24.0, yr=0.6
                        )
                    else:
                        s.joint(b, pr, a, yt=yt, yr=0.8)
                    if i == seg - 1:
                        s.joint(
                            b,
                            posts[k + 1],
                            b_,
                            yt=yt,
                            bt=bt * 0.7,
                            bi=34.0 if j == 0 else 24.0,
                            yr=0.6,
                        )
                pr = b
    return posts


def disc(c, r=0.34, w=0.018, n=3):
    return [
        box(
            (w, r / np.sqrt(2), r / np.sqrt(2)),
            c,
            qax((1, 0, 0), 90 / n * i),
            s="rubber",
            f=0.8,
            e=0.8,
        )
        for i in range(n)
    ]


def add_bike(s, name, t, n, flip, lean=11.0, steer=0.0, fw=520.0, rw=1300.0):
    """bike along the railing, wheels on the strip, leaning to the water. kit space: front -z"""
    fwd = T if flip else -T
    x = np.cross(UP, -fwd)
    R = np.stack([x, UP, -fwd], 1)  # local -z = fwd
    sg = 1.0 if R[:, 0] @ N > 0 else -1.0
    q = qmul(qax(np.cross(UP, N), lean), qfrom(R))
    base = quay(n, STRIP, t)
    w = lambda p: base + qrot(q, p)
    fr = [
        cap(0.02, (0, 0.36, 0.58), (0, 0.80, 0.30)),
        cap(0.02, (0, 0.30, 0.06), (0, 0.86, 0.30)),
        cap(0.02, (0, 0.32, 0.02), (0, 0.82, -0.34)),
        cap(0.018, (0, 0.36, 0.58), (0, 0.32, 0.04)),
        cap(0.02, (0, 0.36, -0.58), (0, 0.95, -0.36)),
        cap(0.018, (-0.29, 1.08, -0.22), (0.29, 1.08, -0.22), s="rubber"),
        ball(0.09, (0, 0.98, 0.30), s="rubber"),
        box((0.07, 0.015, 0.17), (0, 0.76, 0.62)),
    ]
    cg = np.array([0, 0.58, 0.05])
    shift = lambda c: c.update(o=F(np.array(c["o"]) - cg)) or c
    f = s.body(name, w(cg), q, [shift(c) for c in fr], 12.5, i=(1.9, 1.5, 0.75))
    out = [f]
    for wn, wz, bi in (("F", -0.58, fw), ("R", 0.58, rw)):
        b = s.body(f"{name}{wn}", w((0, 0.355, wz)), q, disc((0, 0, 0)), 2.1, i=(0.17, 0.09, 0.09))
        s.joint(
            f, b, w((0, 0.355, wz)), "h", ax=(1, 0, 0), bx=(1, 0, 0), bi=bi / 60.0, bt=900.0, fr=0.4
        )
        out.append(b)
    return out


if __name__ == "__main__":
    pass
