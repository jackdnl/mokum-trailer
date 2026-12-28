"""glas.py [NAME..]: the burst of headlight glass, a second clip next to the shot's own -> clips/vol/glas-NAME.mset (shots with glas=1).
The right lamp breaks on the first post at 3.300 s. The pieces leave with the speed of the car and a little more, are pushed on by the
car when it catches up with them, slow down in the air, bounce on the stone and are gone in the water. Fluted headlight glass: every
flute has its own fan of normals, so a turning piece keeps catching the sun."""

import sys, os

os.environ.setdefault("LO", "0")
from clip import *
import shots
from shots import Drive, w, D, LEFT, RT
from stuk import RIGHT, rot

HZ = 480.0
A0, A1 = 3.296, 6.0
TOP = np.array(
    [
        (-2.35, 0.95),
        (-1.75, 1.42),
        (0.20, 1.40),
        (1.0, 0.93),
        (2.10, 0.78),
        (2.18, 0.50),
        (2.32, 0.50),
    ]
)


def shard(g, flutes, thick=0.13):
    """an irregular piece about one unit across: a long and a short edge, flutes on the front, flat back, broken rim"""
    m = max(flutes, 2)
    x = np.linspace(-0.5, 0.5, m + 1) * g.uniform(0.6, 1.0)
    k = np.linspace(-1, 1, m + 1)
    lean = g.uniform(-0.25, 0.25)
    hi = (1 - np.abs(k) ** g.uniform(1.2, 3.0)) * g.uniform(0.25, 0.5) + g.normal(
        size=m + 1
    ) * 0.045
    lo = (
        -(1 - np.abs(k) ** g.uniform(1.2, 3.0)) * g.uniform(0.2, 0.5) + g.normal(size=m + 1) * 0.045
    )
    hi = np.maximum(hi, lo + 0.03) + lean * x
    lo = lo + lean * x
    z = thick / 2
    P = []
    N_ = []
    T_ = []

    def quad(a, b, c, d, na, nb):
        o = len(P)
        P.extend([a, b, c, d])
        N_.extend([na, nb, nb, na])
        T_.extend([[o, o + 1, o + 2], [o, o + 2, o + 3]])

    A = np.radians(24)
    l, r = np.array([-np.sin(A), 0, np.cos(A)]), np.array([np.sin(A), 0, np.cos(A)])
    back = np.array([0, 0, -1.0])
    for i in range(m):
        a, b = x[i], x[i + 1]
        quad([a, lo[i], z], [b, lo[i + 1], z], [b, hi[i + 1], z], [a, hi[i], z], l, r)
        quad([b, lo[i + 1], -z], [a, lo[i], -z], [a, hi[i], -z], [b, hi[i + 1], -z], back, back)
        for y, s in ((hi, 1), (lo, -1)):
            n = np.array([-(y[i + 1] - y[i]), b - a, 0.0]) * s
            n /= np.linalg.norm(n)
            q = [[a, y[i], z], [b, y[i + 1], z], [b, y[i + 1], -z], [a, y[i], -z]]
            quad(*(q if s > 0 else q[::-1]), n, n)
    for i, s in ((0, -1.0), (m, 1.0)):
        q = [[x[i], lo[i], z], [x[i], hi[i], z], [x[i], hi[i], -z], [x[i], lo[i], -z]]
        quad(*(q[::-1] if s > 0 else q), np.array([s, 0, 0]), np.array([s, 0, 0]))
    P, N_, T_ = np.array(P, float), np.array(N_, float), np.array(T_)
    f = np.cross(P[T_[:, 1]] - P[T_[:, 0]], P[T_[:, 2]] - P[T_[:, 0]])
    s = np.einsum("ij,ij->i", f, N_[T_].mean(1)) < 0
    T_[s] = T_[s][:, ::-1]
    return P, N_, T_


MATS = dict(
    clear=dict(
        a=[1, 1, 1], r=0.10, ior=1.52, tr=1.0, thin=0.002
    ),  # two thin sheets: solid splinters this small trap the light and turn black
    frost=dict(
        a=[0.90, 0.94, 0.95], r=0.12, cc=1.0, cr=0.10, dt=0.55
    ),  # crushed flutes, white against the light
    mirror=dict(a=[0.90, 0.90, 0.88], m=1.0, r=0.12),  # the reflector behind it
    amber=dict(a=lin([1.0, 0.42, 0.03]), r=0.10, cc=1.0, cr=0.08, dt=0.55),
)


class Burst:
    def __init__(s, n=1500, seed=88):
        g = np.random.default_rng(seed)
        cr = Drive("lang")
        s.cr = cr
        vel = lambda t: (cr.carpose(t + 0.003)[1] - cr.carpose(t - 0.003)[1]) / 0.006
        kind = g.choice(["clear", "frost", "mirror", "amber"], n, p=[0.33, 0.40, 0.11, 0.16])
        s.kind = kind
        s.t0 = RIGHT + g.exponential(0.012, n).clip(0, 0.055)
        size = g.lognormal(np.log(0.0062), 0.72, n).clip(0.0018, 0.042)
        size[kind == "mirror"] *= 1.2
        s.size = size
        amb = kind == "amber"
        x = np.where(amb, -0.80 + g.normal(size=n) * 0.04, -0.53 + g.uniform(-0.17, 0.17, n))
        y = np.where(amb, 0.575, 0.62) + g.uniform(-0.07, 0.07, n)
        z = 2.235 + g.uniform(0, 0.05, n)
        P = np.zeros((n, 3))
        V = np.zeros((n, 3))
        q = np.stack([x, y, z], 1)
        out = g.normal(size=(n, 3)) * [3.3, 2.6, 1.6]
        out[:, 1] = np.abs(out[:, 1]) * 1.25 - 0.45
        out[:, 0] -= 0.7 * np.abs(g.normal(size=n))
        out[:, 2] = g.gamma(1.6, 1.7, n)
        out *= g.lognormal(0, 0.45, n)[:, None]
        for i in range(n):
            R, p = cr.carpose(s.t0[i])
            P[i] = R @ q[i] + p
            V[i] = vel(s.t0[i]) + R @ out[i] * (1.25 - 0.35 * min(1, size[i] / 0.02))
        s.axis = g.normal(size=(n, 3))
        s.axis /= np.linalg.norm(s.axis, axis=1, keepdims=True)
        om = g.uniform(6, 60, n) * np.where(size > 0.015, 0.55, 1.0)
        a = g.random(n) * 6.28
        s.shape = g.integers(0, 10, n)
        drag = (0.05 + 0.00015 / size) * g.uniform(
            0.6, 1.4, n
        )  # per metre flown: thin plates, 1 to 3 mm
        m = int((A1 - A0) * HZ)
        s.P = np.zeros((m, n, 3), "f4")
        s.A = np.zeros((m, n), "f4")
        h = 1 / HZ
        p = P.copy()
        v = V.copy()
        rest = size * 0.10
        hits = 0
        for i in range(m):
            t = A0 + i * h
            on = t >= s.t0
            s.P[i] = p
            s.A[i] = a
            R, o = cr.carpose(t)
            vc = vel(t)
            v[on] += (
                np.array([0, -9.81, 0])
                - v[on] * (drag[on] * np.linalg.norm(v[on], axis=1))[:, None]
            ) * h
            p[on] += v[on] * h
            a[on] += om[on] * h
            q = (p - o) @ R
            top = np.interp(q[:, 2], TOP[:, 0], TOP[:, 1])
            dz = np.where(q[:, 1] > 0.5, 2.18, 2.32) - q[:, 2]
            dx = 0.86 - np.abs(q[:, 0])
            dy = top - q[:, 1]
            ins = (
                on
                & (dx > 0)
                & (dy > 0)
                & (dz > 0)
                & (q[:, 2] > -2.35)
                & (q[:, 1] > 0.22)
                & (np.minimum(np.minimum(dx, dy), dz) < 0.25)
            )
            if ins.any():
                hits += ins.sum()
                d = np.stack([dx, dy, dz], 1)[ins]
                k = d.argmin(1)
                e = np.zeros((len(k), 3))
                e[np.arange(len(k)), k] = np.where(k == 0, np.sign(q[ins, 0]), 1.0)
                u = (v[ins] - vc) @ R
                un = (u * e).sum(1)
                u += e * (np.where(un < 0, -1.35 * un, 0) + 0.15)[:, None]
                q[ins] += e * (d.min(1) + 0.002)[:, None]
                v[ins] = u @ R.T + vc
                p[ins] = q[ins] @ R.T + o
            nn = (p - W0) @ N
            gy = np.where(nn < -1.62, ROAD, STRIP) + rest
            hit = on & (nn < 0.03) & (p[:, 1] < gy) & (p[:, 1] > gy - 0.12)
            p[hit, 1] = gy[hit]
            b = np.abs(v[hit, 1]) > 0.3
            v[hit, 1] = np.where(b, -v[hit, 1] * g.uniform(0.15, 0.45, hit.sum()), 0.0)
            v[hit, 0] *= np.where(b, 0.75, 0.92)
            v[hit, 2] *= np.where(b, 0.75, 0.92)
            om[hit] *= np.where(b, 0.8, 0.8)
            wall = on & (nn > -0.02) & (nn < 0.02) & (p[:, 1] < -0.03)
            p[wall] += N * 0.05
        s.hits = hits

    def at(s, t):
        x = np.clip((t - A0) * HZ, 0, len(s.P) - 1.001)
        i = int(x)
        u = x - i
        p = (s.P[i] * (1 - u) + s.P[i + 1] * u).astype(float)
        return (
            p,
            (s.A[i] * (1 - u) + s.A[i + 1] * u).astype(float),
            (t >= s.t0) & (p[:, 1] > WATER + 0.004),
        )


_b = []


def burst():
    if not _b:
        _b.append(Burst())
    return _b[0]


def put(C, tt, group=1):
    B = burst()
    g = np.random.default_rng(5)
    FL = [2, 3, 3, 4, 4, 5, 5, 6, 7, 8]
    S = {}
    for k in MATS:
        S[k] = [
            C.mesh(p, n, None, t) for p, n, t in (shard(g, f, 0.16 if f < 4 else 0.10) for f in FL)
        ]
    M = {k: C.mat(**v) for k, v in MATS.items()}
    c = 0
    for f, (a, b) in enumerate(tt):
        p, x, ok = B.at(a)
        p2, x2, ok2 = B.at(b)
        i_ = np.flatnonzero(ok & ok2 & ((p[:, 1] < STRIP + 0.04) if a == b else True))
        R, R2 = rot(B.axis, x), rot(B.axis, x2)
        for i in i_:
            C.rec(
                f,
                S[B.kind[i]][B.shape[i]],
                M[B.kind[i]],
                (R[i] * B.size[i], p[i]),
                (R2[i] * B.size[i], p2[i]),
                kind=AFF,
                group=group,
            )
        c += len(i_)
    print("pieces a frame %.0f" % (c / len(tt)), "pushed on by the car", B.hits)


if __name__ == "__main__":
    for q in sys.argv[1:] or [k for k in shots.ORDER + shots.VERT if shots.SH[k].get("glas")]:
        if q[:4] == "foto":
            import stills
        s = shots.SH[q]
        n = s["n"]
        C = Clip(n)
        tt = [(s["clock"](i, n), s["clock"](i + 0.5, n)) for i in range(n)]
        import fles

        if s.get("bake") == "gat":
            tt = [(6.45, 6.45)] * n  # after the crash: what lies on the stone
        if s.get("bake") == "dak":
            import clips

            fles.afloat(
                C,
                [(a - 200, b - 200) for a, b in tt],
                clips.dakrings(),
                where=fles.AFLOAT15 if q == "s15" else None,
            )
        else:
            fles.put(C, tt)
            if tt[-1][1] > RIGHT:
                put(C, tt)
        if not any(C.fr):
            C.rec(
                0,
                C.mesh(np.zeros((3, 3)), np.tile(UP, (3, 1)), None, [[0, 1, 2]]),
                0,
                (I3, np.array([0, -50.0, 0])),
            )
        C.save(f"{ROOT}clips/vol/glas-{q}.mset")
        print(q, os.path.getsize(f"{ROOT}clips/vol/glas-{q}.mset") // 1000, "kB")
    B = burst()
    for t in (3.31, 3.33, 3.36, 3.42, 3.52, 3.7, 3.88):
        p, a, ok = B.at(t)
        R, o = B.cr.carpose(t)
        q = (p[ok] - o) @ R
        print(
            "%.2f" % t,
            ok.sum(),
            "car space x",
            np.percentile(q[:, 0], [5, 50, 95]).round(2),
            "y",
            np.percentile(q[:, 1], [5, 50, 95]).round(2),
            "z",
            np.percentile(q[:, 2], [5, 50, 95]).round(2),
        )
