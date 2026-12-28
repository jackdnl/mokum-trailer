"""stuk.py: what comes off: number plates that bend with the bumper, glass, amber, stone chips, rust, sparks and dust.
Car clock. The pieces fly by plain ballistics with drag and bounce on the quay; they end in the water."""

import sys
from shots import *
import cv2
from scipy.spatial import cKDTree

RIGHT = 3.300  # the right headlight goes


def plate_picture(txt="MO-88-KM", px=4):
    """yellow plate 520 x 110 mm, letters drawn with one round stroke, as on Dutch plates"""
    W_, H_ = 520 * px, 110 * px
    im = np.zeros((H_, W_, 3), "u1")
    im[:] = (20, 176, 250)
    sw = int(11.5 * px)
    h = 74 * px
    y0 = (H_ - h) // 2
    gw = dict(M=58, O=50, K=52, **{"8": 48, "-": 24})
    gap = 14 * px
    tot = sum(gw[c] * px for c in txt) + gap * (len(txt) - 1)
    x = (W_ - tot) // 2
    K = (14, 16, 18)

    def rr(x0, y0_, x1, y1, r):  # rounded box outline
        cv2.line(im, (x0 + r, y0_), (x1 - r, y0_), K, sw, 16)
        cv2.line(im, (x0 + r, y1), (x1 - r, y1), K, sw, 16)
        cv2.line(im, (x0, y0_ + r), (x0, y1 - r), K, sw, 16)
        cv2.line(im, (x1, y0_ + r), (x1, y1 - r), K, sw, 16)
        for cx, cy, a in (
            (x0 + r, y0_ + r, 180),
            (x1 - r, y0_ + r, 270),
            (x1 - r, y1 - r, 0),
            (x0 + r, y1 - r, 90),
        ):
            cv2.ellipse(im, (cx, cy), (r, r), a, 0, 90, K, sw, 16)

    s = sw // 2
    for c in txt:
        w_ = gw[c] * px
        a, b, t, u = x + s, x + w_ - s, y0 + s, y0 + h - s
        if c == "O":
            rr(a, t, b, u, int(15 * px))
        elif c == "8":
            m = (t + u) // 2 - int(2 * px)
            rr(a + int(2 * px), t, b - int(2 * px), m, int(13 * px))
            rr(a, m, b, u, int(14 * px))
        elif c == "M":
            cv2.polylines(
                im,
                [np.array([[a, u], [a, t], [(a + b) // 2, t + int(40 * px)], [b, t], [b, u]])],
                False,
                K,
                sw,
                16,
            )
        elif c == "K":
            cv2.line(im, (a, t), (a, u), K, sw, 16)
            cv2.line(im, (b, t), (a, (t + u) // 2 + int(9 * px)), K, sw, 16)
            cv2.line(im, (a + int(13 * px), (t + u) // 2 - int(1 * px)), (b, u), K, sw, 16)
        else:
            cv2.line(im, (a, (t + u) // 2), (b, (t + u) // 2), K, sw, 16)
        x += w_ + gap
    g = np.random.default_rng(3)
    d = cv2.GaussianBlur(g.random((H_ // 8, W_ // 8)).astype("f4"), (0, 0), 6)
    d = cv2.resize((d - d.min()) / (d.max() - d.min()), (W_, H_))
    e = np.linspace(0, 1, H_)[:, None] ** 3 * 0.25
    im = (im * (1 - np.clip(d * 0.22 + e, 0, 0.5))[..., None]).astype("u1")
    cv2.rectangle(im, (3 * px, 3 * px), (W_ - 3 * px, H_ - 3 * px), (12, 120, 170), 2 * px, 16)
    return im


def plate_mesh(front):
    n, m = 27, 7
    u, v = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, m), indexing="ij")
    x = (u - 0.5) * 0.52
    y = (v - 0.5) * 0.11
    if front:
        P = np.stack([x, 0.392 + y, 2.3095 + 0 * x], -1)
        sg = 1
    else:
        P = np.stack([-x, 0.673 + y * 0.958, -2.337 + y * 0.29 - 0.004], -1)
        sg = -1
    i = np.arange(n * m).reshape(n, m)
    t = np.stack(
        [i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, :-1], i[1:, 1:], i[:-1, 1:]], -1
    ).reshape(-1, 3)
    P = P.reshape(-1, 3)
    g = np.cross(P[t[0, 1]] - P[t[0, 0]], P[t[0, 2]] - P[t[0, 0]])
    t = t if g[2] * sg > 0 else t[:, ::-1]
    return P, np.stack([u if front else u, v], -1).reshape(-1, 2), t


def plates(C, crash, times, disp, group=4):
    """disp(points, state time) -> bent points"""
    m = C.mat(a=[1, 1, 1], r=0.32, cc=0.7, cr=0.08, ta=C.image(plate_picture(), 94, key="plate"))
    back = C.mat(a=[0.4, 0.4, 0.42], r=0.4, m=1.0)
    for front in (True, False):
        P, uv, t = plate_mesh(front)
        uv = uv if front else uv
        last = {}
        for f, (a, b) in enumerate(times):
            A, B = disp(P, a), disp(P, b)
            same = np.abs(A - B).max() < 1e-6
            key = (front, A.tobytes()) if same else None
            if key not in last or key is None:
                me = C.mesh(
                    A,
                    mset.normals(A, t),
                    uv,
                    t,
                    p2=None if same else B,
                    n2=None if same else mset.normals(B, t),
                )
                last = {key: me} if key else {}
            else:
                me = last[key]
            C.rec(f, me, m, crash.carpose(a), crash.carpose(b), group=group)


# ---- pieces ------------------------------------------------------------------------------------------------------------------
def shard(g, thick, flat=True):
    """a small broken piece about one unit across, with thickness"""
    k = g.integers(3, 6)
    a = np.sort(g.random(k) * 6.28)
    r = g.uniform(0.35, 0.62, k)
    q = np.stack([r * np.cos(a), r * np.sin(a) * g.uniform(0.5, 1.0)], 1)
    if not flat:  # a lump
        v = g.normal(size=(9, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        v *= g.uniform(0.3, 0.55, (9, 1))
        from scipy.spatial import ConvexHull

        h = ConvexHull(v)
        t = h.simplices.copy()
        c = v.mean(0)
        f = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
        s = np.einsum("ij,ij->i", f, v[t[:, 0]] - c) < 0
        t[s] = t[s][:, ::-1]
    else:
        z = thick / 2
        v = np.concatenate([np.c_[q, np.full(k, z)], np.c_[q, np.full(k, -z)]])
        t = (
            [[0, i, i + 1] for i in range(1, k - 1)]
            + [[k, k + i + 1, k + i] for i in range(1, k - 1)]
            + [
                x
                for i in range(k)
                for x in ([i, k + i, k + (i + 1) % k], [i, k + (i + 1) % k, (i + 1) % k])
            ]
        )
        t = np.array(t)
    p = v[t].reshape(-1, 3)
    return p, None, np.arange(len(p)).reshape(-1, 3)  # hard edges


class Pieces:
    HZ = 240.0

    def __init__(s, seed=21):
        g = np.random.default_rng(seed)
        L = []  # t0, p, v, size, kind, drag

        def burst(t0, p, v, n, kind, size, spread, drag=0.4, dt=0.012, box=0.03):
            for _ in range(n):
                L.append(
                    (
                        t0 + g.random() * dt,
                        np.asarray(p) + g.normal(size=3) * box,
                        np.asarray(v) * g.uniform(0.25, 1.05)
                        + g.normal(size=3) * spread
                        + UP * abs(g.normal()) * spread * 0.8,
                        g.lognormal(np.log(size), 0.55),
                        kind,
                        drag * g.uniform(0.6, 1.6),
                    )
                )

        cr = Drive("lang")
        vel = lambda t: (cr.carpose(t + 0.004)[1] - cr.carpose(t - 0.004)[1]) / 0.008
        R, p = cr.carpose(RIGHT)
        V = vel(RIGHT)
        lp = lambda x, y, z: R @ np.array([x, y, z]) + p
        for q in ((-0.50, 0.62, 2.17), (-0.62, 0.62, 2.16), (-0.42, 0.64, 2.17)):
            burst(RIGHT, lp(*q), V, 46, "glass", 0.013, 1.7, box=0.045)
        burst(RIGHT, lp(-0.52, 0.62, 2.10), V, 16, "mirror", 0.020, 1.4, box=0.05)
        burst(RIGHT + 0.004, lp(-0.80, 0.55, 2.10), V * 0.8, 34, "amber", 0.015, 1.9, box=0.03)
        burst(RIGHT + 0.01, lp(-0.2, 0.6, 2.17), V * 0.85, 14, "black", 0.022, 1.3, box=0.12)
        burst(RIGHT + 0.004, lp(-0.80, 0.66, 2.10), V * 0.8, 16, "milk", 0.013, 1.7, box=0.03)
        R, p = cr.carpose(3.366)
        V = vel(3.366)
        lp2 = lambda x, y, z: R @ np.array([x, y, z]) + p
        burst(3.366, lp2(0.80, 0.55, 2.10), V * 0.85, 30, "amber", 0.014, 1.8, box=0.03)
        burst(3.366, lp2(0.80, 0.66, 2.10), V * 0.85, 14, "milk", 0.012, 1.6, box=0.03)
        burst(3.368, lp2(0.55, 0.62, 2.17), V, 40, "glass", 0.011, 1.5, box=0.05)
        burst(3.36, lp2(0.2, 0.72, 2.17), V * 0.8, 26, "paint", 0.007, 1.5, box=0.25)
        for t0 in (3.31, 3.33, 3.345, 3.38, 3.41):
            R, p = cr.carpose(t0)
            burst(
                t0,
                R @ np.array([g.uniform(-0.7, 0.7), 0.80, 1.9]) + p,
                vel(t0) * 0.6,
                16,
                "paint",
                0.007,
                1.6,
                box=0.2,
            )
        # sockets torn out of the stone
        s.dust = []
        for t0, T0 in ((3.296, -1.92), (3.300, 0.0), (3.321, 1.92), (3.368, 3.84), (3.299, -3.84)):
            k = 1.0 if abs(T0) < 2.5 else 0.45
            q = w(-0.28, 0.05, T0)
            burst(
                t0,
                q,
                D * 5.5 * k + UP * 1.6,
                int(64 * k),
                "stone",
                0.013,
                1.15,
                box=0.05,
                drag=0.25,
            )
            burst(t0, q, D * 4 * k + UP * 1.1, int(90 * k), "stone", 0.005, 1.3, box=0.07, drag=0.8)
            s.dust.append((t0, q + UP * 0.02, D * 2.6 * k + UP * 0.5, k))
        # joints of the bars: rust and sparks
        for b in cr.tr.brk:
            t0 = b[0]
            j = cr.tr.scene["joints"][int(b[1])]
            nm = cr.tr.names[j["a"]]
            if not nm.startswith("bar") or t0 > 3.70:
                continue
            q = cr.body(j["a"], t0)[1] + T * 0.18 * (1 if nm.endswith(".0") else -1) * -1
            burst(t0, q, D * 4.5, 16, "rust", 0.005, 1.5, box=0.02, drag=1.0)
            burst(t0, q, D * 9, 26, "spark", 0.0011, 3.6, box=0.012, drag=2.4, dt=0.02)
        s.t0 = np.array([x[0] for x in L])
        P = np.array([x[1] for x in L])
        V = np.array([x[2] for x in L])
        s.size = np.array([x[3] for x in L])
        s.kind = np.array([x[4] for x in L])
        drag = np.array([x[5] for x in L])
        n = len(L)
        s.size = np.where(
            s.kind == "spark", np.clip(s.size, 0.0007, 0.0016), np.clip(s.size, 0.003, 0.045)
        )
        s.life = np.where(s.kind == "spark", g.uniform(0.07, 0.38, n), 99.0)
        s.axis = g.normal(size=(n, 3))
        s.axis /= np.linalg.norm(s.axis, axis=1, keepdims=True)
        w0 = g.uniform(8, 70, n) * np.where(s.kind == "stone", 0.5, 1.0)
        s.shape = g.integers(0, 8, n)
        # fly
        s.a0 = 3.2
        m = int((7.0 - s.a0) * s.HZ)
        s.P = np.zeros((m, n, 3), "f4")
        s.A = np.zeros((m, n), "f4")
        p = P.copy()
        v = V.copy()
        a = g.random(n) * 6.28
        om = w0.copy()
        h = 1 / s.HZ
        g_ = np.array([0, -9.81, 0])
        rest = s.size * 0.22
        for i in range(m):
            t = s.a0 + i * h
            on = t >= s.t0
            s.P[i] = p
            s.A[i] = a
            v[on] += (g_ - v[on] * drag[on, None]) * h
            p[on] += v[on] * h
            a[on] += om[on] * h
            nn = (p - W0) @ N
            gy = np.where(nn < -1.62, ROAD, STRIP) + rest
            hit = on & (nn < 0.03) & (p[:, 1] < gy) & (nn > -60) & (p[:, 1] > gy - 0.12)
            p[hit, 1] = gy[hit]
            b = np.abs(v[hit, 1]) > 0.35
            v[hit, 1] = np.where(b, -v[hit, 1] * g.uniform(0.15, 0.42, hit.sum()), 0.0)
            v[hit, 0] *= np.where(b, 0.72, 0.90)
            v[hit, 2] *= np.where(b, 0.72, 0.90)
            om[hit] *= np.where(b, 0.7, 0.8)
            wall = on & (nn > -0.02) & (nn < 0.02) & (p[:, 1] < -0.03)
            p[wall] += N * 0.05
        s.v = np.gradient(s.P, h, axis=0) if False else None

    def at(s, t):
        x = np.clip((t - s.a0) * s.HZ, 0, len(s.P) - 1.001)
        i = int(x)
        u = x - i
        p = s.P[i] * (1 - u) + s.P[i + 1] * u
        a = s.A[i] * (1 - u) + s.A[i + 1] * u
        return (
            p.astype(float),
            a.astype(float),
            (t >= s.t0) & (t < s.t0 + s.life) & (p[:, 1] > WATER + 0.004),
        )


_P = []


def pieces():
    if not _P:
        _P.append(Pieces())
    return _P[0]


def rot(ax, an):
    c, s_ = np.cos(an)[:, None, None], np.sin(an)[:, None, None]
    n = len(ax)
    K = np.zeros((n, 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = (
        -ax[:, 2],
        ax[:, 1],
        ax[:, 2],
        -ax[:, 0],
        -ax[:, 1],
        ax[:, 0],
    )
    return np.eye(3) + s_ * K + (1 - c) * (K @ K)


MATS = dict(
    glass=dict(a=[1, 1, 1], r=0.02, ior=1.5, tr=1.0, thin=0.003),
    mirror=dict(a=[0.85, 0.85, 0.83], m=1.0, r=0.08),
    amber=dict(a=lin([1.0, 0.42, 0.03]), r=0.08, cc=1.0, cr=0.04, dt=0.45),
    milk=dict(a=[0.80, 0.82, 0.84], r=0.1, cc=1.0, cr=0.04, dt=0.4),
    black=dict(a=lin([0.07, 0.07, 0.075]), r=0.4),
    paint=dict(a=lin([0.50, 0.045, 0.050]), r=0.35, cc=1.0, cr=0.05),
    stone=dict(a=[0.30, 0.285, 0.26], r=0.9),
    rust=dict(a=lin([0.36, 0.17, 0.08]), r=0.85),
)


def put_pieces(C, tt, group=1, dust=1.0, light=(0.62, 0.50, 0.36)):
    """everything loose at these moments"""
    if max(b for _, b in tt) < 3.27:
        return
    Q_ = pieces()
    g = np.random.default_rng(4)
    S_ = {k: [] for k in MATS}
    for k in MATS:
        for j in range(8):
            v, n, t = shard(
                g,
                0.18
                if k in ("glass", "amber", "milk", "mirror")
                else 0.12
                if k in ("paint", "rust")
                else 0.3,
                k != "stone",
            )
            S_[k].append(C.mesh(v, n, None, t))
    M = {k: C.mat(**v) for k, v in MATS.items()}
    import plens

    for f, (a, b) in enumerate(tt):
        p, x, ok = Q_.at(a)
        p2, x2, ok2 = Q_.at(b)
        R, R2 = rot(Q_.axis, x), rot(Q_.axis, x2)
        for k in MATS:
            for i in np.flatnonzero(ok & ok2 & (Q_.kind == k)):
                C.rec(
                    f,
                    S_[k][Q_.shape[i]],
                    M[k],
                    (R[i] * Q_.size[i], p[i]),
                    (R2[i] * Q_.size[i], p2[i]),
                    kind=AFF if np.abs(p2[i] - p[i]).max() > 1e-6 else STILL,
                    group=group,
                )
        i = np.flatnonzero(ok & (Q_.kind == "spark"))
        if len(i):
            v = (Q_.at(a + 0.002)[0][i] - p[i]) / 0.002
            age = (a - Q_.t0[i]) / Q_.life[i]
            m = C.mat(a=[0, 0, 0], e=np.array([1.0, 0.50, 0.16]) * 260)
            A, n_, t_, B = plens.octa(
                C, p[i], v, Q_.size[i] * (1.1 - 0.7 * age), 0, max(b - a, 0.0012), 1
            )
            C.rec(f, C.mesh(A, n_, None, t_, p2=B, n2=n_), m, (I3, np.zeros(3)), group=group)
        if dust:
            for j, (t0, q, v, k) in enumerate(Q_.dust):
                u = a - t0
                if u <= 0 or u > 2.6:
                    continue
                for h in range(3):
                    s_ = 1 - np.exp(-u * (3.2 + h))
                    r = (0.05 + 0.62 * s_) * (0.7 + 0.3 * k) * (1 - 0.12 * h)
                    C.mist(
                        f,
                        q + v * s_ * (0.16 + 0.17 * h) + UP * (0.03 + 0.10 * s_ * h),
                        [r, r * 0.72, r],
                        dust * k * 5.5 * np.exp(-u * 1.25) * (0.10 / (0.10 + r)) ** 1.15 * 2.2,
                        np.asarray(light) * 0.55,
                        travel=v * 0.10 * np.exp(-u * 3) * (b - a),
                        roll=u * 1.6 + h,
                        folds=0.55,
                        seed=j * 7 + h,
                    )


if __name__ == "__main__":
    cv2.imwrite(ROOT + "views/plaat.jpg", plate_picture())
    q = pieces()
    print(len(q.t0), {k: int((q.kind == k).sum()) for k in set(q.kind)})
    for t in (3.32, 3.4, 3.6, 4.0, 6.5):
        p, a, ok = q.at(t)
        r = p[ok & (q.kind != "spark")] - W0
        print(
            t,
            ok.sum(),
            "n",
            np.percentile(r @ N, [5, 50, 95]).round(2),
            "y",
            np.percentile(r[:, 1], [5, 50, 95]).round(2),
            "t",
            np.percentile(r @ T, [5, 50, 95]).round(2),
        )
