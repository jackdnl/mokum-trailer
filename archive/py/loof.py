"""loof.py [NAME..]: a light breeze in the trees (wind=1 in shots.py). The leaves of every tree that is large enough in the picture are cut into
small bunches that swing about the branch they hang on; the other trees stay as they are -> clips/vol/loof-NAME-aaa.mset. The sets hide their trees."""

import os, sys, json, struct
from clip import *
import functools

SETS_ = ("spul.mset", "westspul.mset", "iep.mset")
NOTREE = 0xFFFFFFBF


@functools.lru_cache(8)
def head(f):
    b = open(ROOT + "sets/" + f, "rb")
    m = b.read(16)
    n = struct.unpack("<Q", m[8:16])[0]
    h = json.loads(b.read(n))
    return h, (16 + n + 15) // 16 * 16


def raw(f, o, n):
    with open(ROOT + "sets/" + f, "rb") as b:
        b.seek(head(f)[1] + o)
        return b.read(n)


def mesh(f, i):
    m = head(f)[0]["meshes"][i]
    A = np.frombuffer(raw(f, m["vo"], 32 * m["vc"]), "<f4").reshape(-1, 8)
    t = np.frombuffer(raw(f, m["io"], 4 * m["ic"]), "<u4").reshape(-1, 3)
    P = (
        np.frombuffer(raw(f, m["po"], 32 * m["pn"]), "<f4").reshape(-1, 8)[:, :3]
        if "po" in m
        else None
    )
    return A[:, :3], A[:, 3:6], A[:, 6:8], t, P


@functools.lru_cache(8)
def trees(f):
    """[(matrix, [(mesh, mat, is it leaves)])]"""
    h = head(f)[0]
    r = np.frombuffer(raw(f, h["inst"]["o"], 64 * h["inst"]["n"]), "<u4").reshape(-1, 16)
    M = r.view("<f4")[:, :12]
    D = {}
    for i in np.flatnonzero(np.isin(r[:, 14], (2, 64))):
        D.setdefault(M[i].tobytes(), []).append(
            (int(r[i, 12]), int(r[i, 13]), "acut" in h["mats"][int(r[i, 13])])
        )
    return [(np.frombuffer(k, "<f4").astype(float), v) for k, v in D.items()]


def size_of(f, parts):
    m = [mesh(f, a)[0] for a, _, _ in parts]
    lo = np.min([x.min(0) for x in m], 0)
    hi = np.max([x.max(0) for x in m], 0)
    return lo, hi


def cards(p, t):
    """loose pieces of a mesh -> number per triangle"""
    q = np.unique(np.round(p, 4), axis=0, return_inverse=True)[1].reshape(-1)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    e = q[t]
    n = q.max() + 1
    g = coo_matrix(
        (np.ones(2 * len(t)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 2]])), shape=(n, n)
    )
    return connected_components(g, directed=False)[1][e[:, 0]]


WIND = ("s01", "s02", "s04", "s11", "s12", "s14", "s15", "v1", "v7", "v8")
FAR = 17.0  # shots with a breeze; below this many pixels per metre a tree stands still


def seen(s):
    """[(pixels per metre, file, number of the tree)] of a shot: straight on or in the water"""
    n = s["n"]
    asp = s.get("aspect", 16 / 9)
    o = []
    for f in SETS_:
        if f == "iep.mset" and s.get("sets") != "s15":
            continue
        for j, (M, parts) in enumerate(trees(f)):
            lo, hi = size_of(f, parts)
            S = np.linalg.norm(M[:3])
            c = np.array([M[9], M[10] + S * hi[1] * 0.62, M[11]])
            R = S * max(hi - lo) * 0.42
            best = 0
            for i in (0, n // 3, 2 * n // 3, n - 1):
                k = s["cam"](i, n, s["clock"](i, n))
                e = np.asarray(k["e"], float)
                d = np.asarray(k["a"], float) - e
                d /= np.linalg.norm(d)
                th = np.radians(k["fov"] / 2)
                diag = np.arctan(np.tan(th) * np.hypot(1, asp))
                for cc in (c, c * [1, -1, 1] + UP * 2 * WATER):
                    v = cc - e
                    L = np.linalg.norm(v)
                    if np.arccos(np.clip(v @ d / L, -1, 1)) - np.arcsin(min(1, R / L)) < diag:
                        best = max(best, 1080 / (2 * L * np.tan(th)) * (1 if asp > 1 else 16 / 9))
            o.append((best, f, j))
    return o


def near():
    """the trees that move in at least one shot"""
    import shots

    return sorted({(f, j) for q in WIND for p, f, j in seen(shots.SH[q]) if p > FAR})


@functools.lru_cache(200)
def bunches(f, i, trunk, k):
    """leaf mesh -> [(p,n,uv,tri,paint, the point it hangs on)]"""
    from scipy.cluster.vq import kmeans2
    from scipy.spatial import cKDTree

    p, n, u, t, P = mesh(f, i)
    c = cards(p, t)
    m = c.max() + 1
    mid = np.stack(
        [np.bincount(c, p[t].mean(1)[:, a], m) / np.bincount(c, minlength=m) for a in range(3)], 1
    )
    k = max(1, min(m, k))
    lab = kmeans2(mid, k, minit="++", seed=7, iter=12)[1][c]
    T = cKDTree(np.concatenate([mesh(f, a)[0] for a in trunk])) if trunk else None
    o = []
    for q in np.unique(lab):
        v, inv = np.unique(t[lab == q], return_inverse=True)
        x = p[v]
        if T is None:
            a = x.mean(0)
        else:
            d = T.query(x)[0]
            a = x[d <= np.quantile(d, 0.2)].mean(0)
        o.append((x, n[v], u[v], inv.reshape(-1, 3), None if P is None else P[v], a))
    return o


BLOW = np.array([0.35, 0, -0.94])
BLOW /= np.linalg.norm(BLOW)  # where it blows to: down the canal


def gust(t, x):
    s = t - (x @ BLOW) / 3.6
    return np.clip(
        0.62
        + 0.24 * np.sin(2 * np.pi * 0.131 * s + 0.8)
        + 0.17 * np.sin(2 * np.pi * 0.293 * s + 2.1)
        + 0.10 * np.sin(2 * np.pi * 0.61 * s),
        0.2,
        1.15,
    )


def turn(r):
    th = np.linalg.norm(r) + 1e-12
    e = r / th
    X = np.array([[0, -e[2], e[1]], [e[2], 0, -e[0]], [-e[1], e[0], 0]])
    return np.eye(3) + np.sin(th) * X + (1 - np.cos(th)) * X @ X


def bake(name, s):
    import shots

    n = s["n"]
    N_ = near()
    size = {(f, j): p for p, f, j in seen(s)}
    t_ = np.array([s["clock"](i + 0.25, n) for i in range(n)])
    mov = sum(size.get(q, 0) > FAR for q in N_)
    for a0 in range(0, n, 45):
        b0 = min(n, a0 + 45)
        C = Clip(b0 - a0)
        I = {}
        tot = 0

        def img(f, k):
            if ("map", f, k) not in I:
                q = head(f)[0]["images"][k - 1]
                I["map", f, k] = C.image(raw(f, q["o"], q["n"]))
            return I["map", f, k]

        def mat(f, i):
            if (f, i, "m") not in I:
                I[f, i, "m"] = C.mat(
                    **{
                        a: (img(f, b) if a in ("ta", "tn", "tr1", "tm", "tal", "te") and b else b)
                        for a, b in head(f)[0]["mats"][i].items()
                    }
                )
            return I[f, i, "m"]

        for f, j in N_:
            if f == "iep.mset" and s.get("sets") != "s15":
                continue
            M, parts = trees(f)[j]
            L = M[:9].reshape(3, 3).T
            org = M[9:]
            px = size[f, j]
            trunk = tuple(a for a, _, l in parts if not l)
            tot += 1
            tr = np.random.default_rng([j, 99])
            tp = tr.uniform(0, 6.28, 3)
            side = np.cross(UP, BLOW)
            Q = []
            for g in range(b0 - a0):  # the whole tree leans and sways about its foot
                t = t_[a0 + g]
                G = float(gust(t, org)) * s.get("wind", 1.0) if px > FAR else 0.0
                Q.append(
                    turn(
                        side
                        * G
                        * (
                            0.0018
                            + 0.0034 * np.sin(2 * np.pi * 0.27 * t + tp[0])
                            + 0.0014 * np.sin(2 * np.pi * 0.46 * t + tp[1])
                        )
                        + BLOW * G * 0.0012 * np.sin(2 * np.pi * 0.31 * t + tp[2])
                    )
                )
            for a, b, leaf in parts:
                if not leaf or px <= FAR:
                    if ("mesh", f, a) not in I:
                        p, nn, u, t, P = mesh(f, a)
                        I["mesh", f, a] = C.mesh(p, nn, u, t, paint=P)
                    for g in range(b0 - a0):
                        C.rec(g, I["mesh", f, a], mat(f, b), (Q[g] @ L, org))
                    continue
                m = cards(*[mesh(f, a)[x] for x in (0, 3)]).max() + 1
                k = int(
                    np.clip(
                        m / (9 if px > 58 else 22 if px > 28 else 48),
                        12,
                        420 if px > 58 else 170 if px > 28 else 60,
                    )
                )
                if (f, a, k) not in I:
                    I[f, a, k] = [
                        (C.mesh(p, nn, u, t, paint=P), h)
                        for p, nn, u, t, P, h in bunches(f, a, trunk, k)
                    ]
                B = I[f, a, k]
                H = np.array([h for _, h in B]) @ L.T + org
                K = len(B)
                rng = np.random.default_rng([j, a, K])
                ph = rng.uniform(0, 2 * np.pi, (K, 5))
                fr = np.stack(
                    [
                        rng.uniform(0.42, 0.85, K),
                        rng.uniform(1.4, 2.4, K),
                        rng.uniform(1.0, 2.0, K),
                    ],
                    1,
                )
                am = rng.uniform(0.6, 1.35, (K, 3))
                ax = side + rng.normal(0, 0.45, (K, 3))
                ax /= np.linalg.norm(ax, axis=1)[:, None]
                bx = rng.normal(0, 1, (K, 3))
                bx /= np.linalg.norm(bx, axis=1)[:, None]
                for g in range(b0 - a0):
                    t = t_[a0 + g]
                    G = gust(t, H) * s.get("wind", 1.0)
                    w1 = np.radians(
                        1.8 * G
                        + am[:, 0] * 4.6 * G * np.sin(2 * np.pi * fr[:, 0] * t + ph[:, 0])
                        + am[:, 1] * 3.0 * G * G * np.sin(2 * np.pi * fr[:, 1] * t + ph[:, 1])
                    )
                    w2 = np.radians(
                        am[:, 2] * 6.0 * G * np.sin(2 * np.pi * fr[:, 2] * t + ph[:, 2])
                    )
                    W = ax * w1[:, None] + bx * w2[:, None]
                    for (me, h), r, o_ in zip(B, W, H):
                        R = turn(r)
                        C.rec(
                            g,
                            me,
                            mat(f, b),
                            (Q[g] @ R @ L, org + Q[g] @ (o_ - org + R @ (org - o_))),
                        )
        p = f"{ROOT}clips/vol/loof-{name}-{a0:03d}.mset"
        C.save(p + ".t")
        os.replace(p + ".t", p)
    print(name, f"{tot} trees in the clip, {mov} of them move")


def write_list():
    json.dump(
        [[f, [round(float(x), 4) for x in trees(f)[j][0]]] for f, j in near()],
        open(ROOT + "cache/wind.json", "w"),
    )


if __name__ == "__main__" and sys.argv[1:2] == ["lijst"]:
    write_list()
    o = near()
    print(len(o), "trees can move:", {f: sum(a == f for a, _ in o) for f in SETS_})
elif __name__ == "__main__" and sys.argv[1:2] != ["kijk"]:
    import shots

    for q in sys.argv[1:] or WIND:
        bake(q, shots.SH[q])
if __name__ == "__main__" and sys.argv[1:2] == [
    "kijk"
]:  # which trees does each shot see, and how large
    import shots

    for f in SETS_[:1]:
        for M, parts in trees(f)[:1]:
            for a, b, l in parts:
                if l:
                    p, n, u, t, P = mesh(f, a)
                    c = cards(p, t)
                    print(
                        "tris",
                        len(t),
                        "cards",
                        c.max() + 1,
                        "size of a card",
                        np.median(
                            [
                                np.ptp(p[t[c == k]].reshape(-1, 3), 0).max()
                                for k in range(0, c.max() + 1, 40)
                            ]
                        ),
                    )
    for q in shots.ORDER + shots.VERT:
        s = shots.SH[q]
        n = s["n"]
        asp = s.get("aspect", 16 / 9)
        o = []
        if s.get("card"):
            continue
        for f in SETS_:
            if f == "iep.mset" and s.get("sets") != "s15":
                continue
            for M, parts in trees(f):
                lo, hi = size_of(f, parts)
                S = np.linalg.norm(M[:3])
                y = M[10] + S * hi[1] * 0.62
                c = np.array([M[9], y, M[11]])
                R = S * max(hi[0] - lo[0], hi[2] - lo[2], hi[1] - lo[1]) * 0.42
                best = 0
                how = ""
                for i in (0, n // 3, 2 * n // 3, n - 1):
                    k = s["cam"](i, n, s["clock"](i, n))
                    e = np.asarray(k["e"], float)
                    d = np.asarray(k["a"], float) - e
                    d /= np.linalg.norm(d)
                    th = np.radians(k["fov"] / 2)
                    diag = np.arctan(np.tan(th) * np.hypot(1, asp))
                    for nm, cc in (("", c), ("mirror", c * [1, -1, 1] + UP * 2 * WATER)):
                        v = cc - e
                        L = np.linalg.norm(v)
                        ang = np.arccos(np.clip(v @ d / L, -1, 1)) - np.arcsin(min(1, R / L))
                        if ang < diag:
                            px = 1080 / (2 * L * np.tan(th)) * (asp > 1 or 16 / 9)
                            best, how = max((best, how), (px, nm))
                if best:
                    o.append((best, how))
        o.sort(reverse=True)
        print(
            q,
            f"{n} frames,",
            len(o),
            "trees; pixels per metre:",
            " ".join(f"{a:.0f}{'m' if b else ''}" for a, b in o[:14]),
        )
