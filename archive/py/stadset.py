"""stadset.py out.mset [spul=1] : the city around the crash: ground, quays, roofs, fronts, furniture. World metres."""

import sys
from crash import *
from kits import *
import gevel, time

A = dict(x.split("=") for x in sys.argv[2:])
BOX = [float(v) for v in A.get("box", "-470,-700,-250,-250").split(",")]
x0, z0, x1, z1 = BOX
W0 = E0 + O
DROP = -1.27 - WATER  # the game's water lies this much higher
nt = lambda p: ((p - W0) @ N, (p - W0) @ T)


def clip(V, tri, d):
    """keep the part of the triangles where d>=0; V: vertex table"""
    s = d[tri] >= 0
    c = s.sum(1)
    out = [tri[c == 3]]
    new = []
    o = len(V)
    for want, odd in ((1, True), (2, False)):
        t = tri[c == want]
        if not len(t):
            continue
        k = np.argmax(s[c == want] == odd, 1)
        r = np.arange(len(t))
        a, b, e = t[r, k], t[r, (k + 1) % 3], t[r, (k + 2) % 3]
        f = lambda i, j: V[i] + (V[j] - V[i]) * (d[i] / (d[i] - d[j]))[:, None]
        ab, ae = f(a, b), f(a, e)
        n = len(t)
        i1 = o + np.arange(n)
        i2 = i1 + n
        new += [ab, ae]
        o += 2 * n
        out += (
            [np.stack([a, i1, i2], 1)]
            if odd
            else [np.stack([i1, b, e], 1), np.stack([i1, e, i2], 1)]
        )
    return (np.concatenate([V] + new) if new else V), np.concatenate(out)


def outside(V, tri, n0, n1, t0, t1):
    """cut a rectangle of the quay frame out of a mesh"""
    parts = []
    for f in (lambda n, t: n0 - n, lambda n, t: n - n1, lambda n, t: t0 - t, lambda n, t: t - t1):
        n, t = nt(V[:, :3])
        d = f(n, t)
        V1, a = clip(V, tri, d)
        parts.append((V1, a))
        V, tri = clip(V, tri, -d)
    o = 0
    P = []
    Q = []
    for v, a in parts:
        if len(a):
            P.append(v)
            Q.append(a + o)
            o += len(v)
    return (np.concatenate(P), np.concatenate(Q)) if P else (V[:0], tri[:0])


def lower(V, tri, n0, n1, t0, t1, dy):
    """sink the part of a mesh inside a rectangle (my bricks lie there)"""
    A, a = outside(V, tri, n0, n1, t0, t1)
    for f in (lambda n, t: n - n0, lambda n, t: n1 - n, lambda n, t: t - t0, lambda n, t: t1 - t):
        n, t = nt(V[:, :3])
        V, tri = clip(V, tri, f(n, t))
        if not len(tri):
            return A, a
    V = V.copy()
    V[:, 1] -= dy
    return np.concatenate([A, V]), np.concatenate([a, tri + len(A)])


def tidy(V, tri):
    k, inv = np.unique(tri, return_inverse=True)
    return V[k], inv.reshape(-1, 3)


S = Set()
t_ = time.time()
if A.get("deel", "stad") == "stad":
    WET = dict(grond=dict(cc=1.0, cr=0.17, cior=1.33), stoepen=dict(cc=0.6, cr=0.25, cior=1.33))
    for f, pk in (
        ("grond", "grond-prints"),
        ("kades", "kades-prints"),
        ("daken", "daken-prints"),
        ("stoepen", "grond-prints"),
    ):
        P = prints_(pk)
        G = {}
        for i, j, t in tiles(f, x0, z0, x1, z1):
            lay = t["layer"][t["tri"][:, 0]]
            V = np.concatenate([t["p"], t["n"], t["uv"], t["rgb"]], 1).astype(float)
            for l in np.unique(lay):
                G.setdefault(int(l), []).append((V, t["tri"][lay == l]))
        for l, L in G.items():
            Vs, Ts, o = [], [], 0
            for V, tr in L:
                V, tr = tidy(V, tr)
                if f == "kades":
                    n, t = nt(V[:, :3])
                    if l != 7 and ((n > -1.0) & (n < 1.2) & (t > -17.7) & (t < 18.1)).any():
                        V, tr = outside(V, tr, -1.0, 1.2, -17.6, 18.0)  # my own wall stands here
                    if not len(tr):
                        continue
                    if l in (3, 4):
                        y = V[:, 1]
                        V[:, 1] = np.where(y < -0.3, -0.3 + (y + 0.3) * (1 + DROP / 0.97), y)
                    elif l != 7:
                        lo = V.copy()
                        V, a = clip(V, tr, V[:, 1] + 1.23)
                        lo, b = clip(lo, tr, -0.30 - lo[:, 1])
                        lo[:, 1] -= DROP
                        tr = np.concatenate([a, b + len(V)])
                        V = np.concatenate([V, lo])
                if f in ("grond", "stoepen"):
                    n, t = nt(V[:, :3])
                    if ((n > -26) & (n < 1) & (t > -26) & (t < 18.2)).any():
                        if l in (0, 9):
                            V, tr = outside(V, tr, -9.45, 0.2, -13.05, 8.05)
                        if l in (0, 9) and len(tr):
                            V, tr = lower(V, tr, -23.9, -9.45, -23.9, -4.65, 0.035)
                        if l in (0, 9) and len(tr):
                            V, tr = lower(V, tr, -9.45, -1.7, -18.2, -13.05, 0.035)
                        if len(tr):
                            V, tr = outside(V, tr, -KERB - 0.17, 0.3, -17.6, 18.0)  # own strip
                        if len(tr) and l not in (0,):
                            V, tr = outside(V, tr, -5.35, 0.2, -13.05, 8.05)
                if not len(tr):
                    continue
                V, tr = tidy(V, tr)
                Vs.append(V)
                Ts.append(tr + o)
                o += len(V)
            if not Vs:
                continue
            V, tr = np.concatenate(Vs), np.concatenate(Ts)
            skin, po, _ = P[min(l, len(P) - 1)]
            me = po[..., 0]
            c = lin(V[:, 8:11])
            if f == "grond":
                c = c * np.array([0.62, 0.60, 0.60])
            k = dict(
                a=[1, 1, 1],
                r=1.0,
                ta=S.image(skin, key=(pk, l, "a")),
                tn=S.nmap(po, (pk, l, "n")),
                tr1=S.image(po[..., 2], key=(pk, l, "r")),
                **WET.get(f, {}),
            )
            if f == "kades" and l == 7:
                k.update(tal=S.image(skin[..., 3], 90, key=(pk, l, "c")), acut=0.45, dt=0.3)
            S.put(
                S.mesh(
                    V[:, :3],
                    V[:, 3:6],
                    np.stack([V[:, 6], 1 - V[:, 7]], 1),
                    tr,
                    paint=np.clip(c, 0, 1),
                ),
                S.mat(**k),
            )
    print("ground %.1fs" % (time.time() - t_))
    gevel.build(S, *BOX)
    print("fronts %.1fs" % (time.time() - t_))
else:
    import shots

    path = np.array([nt(shots.C0.carpose(q)[1]) for q in np.arange(-4.4, 3.5, 0.04)])
    HR = np.array(nt(shots.HER))
    BOMEN = [
        (-32.1, -35.2),
        (-43.0, -47.3),
        (-62.6, -70.7),
        (-73.5, -82.6),
        (-81.9, -92.3),
        (-90.8, -102.7),
        (-99.2, -112.2),
        (-124.6, -140.9),
    ]  # elms in the line of the sun
    WEG = [(-12, -6.5), (-17, -12.6)]  # parked cars beside the heron
    GR = {
        "iep": 2,
        "linde": 2,
        "plataan": 2,
        "kastanje": 2,
        "jong": 2,
        "wagen": 4,
        "stal": 8,
        "fiets": 8,
    }
    n = 0
    CUT = {"wagen-v70", "wagen-vivaro"}
    for k, x, y, z, yaw, size, c, seed in inboedel(*BOX):
        if size < 0.05:
            continue
        p = np.array([x, y, z])
        a, b = nt(p)
        d = np.hypot(*(path - np.array([a, b])).T).min()
        base = k.split("-")[0]
        hero = -3.0 < a < 0.6 and -17.6 < b < 18.0
        if (
            base in ("iep", "linde", "plataan", "kastanje")
            and any(math.hypot(a - q, b - r) < 2.0 for q, r in BOMEN)
            or base == "wagen"
            and any(math.hypot(a - q, b - r) < 1.6 for q, r in WEG)
            or base != "iep"
            and math.hypot(a - HR[0], b - HR[1]) < 3.1
        ):
            continue
        if k in CUT and hero or d < (2.4 if base == "wagen" else 1.45):
            continue
        if (
            hero
            and -8.5 < b < 9
            and base
            in (
                "stal",
                "fietsnietje",
                "kast",
                "amsterdammertje",
                "bord",
                "onkruid",
                "wagen",
                "bank",
            )
        ):
            continue  # the railing row comes from the simulation
        if k == "lantaarn-gracht" and hero and b < 4:
            x, _, z = quay(-1.12, 0, 3.3) + O
            a, b = -1.12, 3.3
        if hero:
            y = STRIP if a > -KERB - 0.1 else y
        h = kit_(k)[1]
        L = len(h["lods"])
        big = h["box"][4]
        d = math.hypot(a, b)
        lod = 0 if d < 22 + big * 3 else 1 if d < 70 + big * 4 else 2
        if d > 150 and big < 3:
            continue
        try:
            add(S, k, x, y, z, yaw, size, int(c), min(lod, L - 1), GR.get(base, 1))
            n += 1
        except Exception as e:
            print("!", k, e)
    print(n, "objects %.1fs" % (time.time() - t_))
S.save(sys.argv[1])
