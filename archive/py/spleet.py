"""spleet.py out.mset: closes the slits between neighbouring house fronts with recessed brick (the real map leaves gaps; behind them was nothing, so they were pitch black)."""

import sys
from crash import *
from stad import *
from mset import *

W0 = E0 + O
nt = lambda p: ((np.asarray(p) - W0) @ N, (np.asarray(p) - W0) @ T)


def fronts(x0, z0, x1, z1):
    L = []
    for i in range(math.floor(x0 / 96), math.floor(x1 / 96) + 1):
        for j in range(math.floor(z0 / 96), math.floor(z1 / 96) + 1):
            for s, l in gevels(i, j):
                ax, az, bx, bz = [v * 0.01 for v in s["p"]]
                w = math.hypot(bx - ax, bz - az)
                if (
                    not (x0 - 12 < (ax + bx) / 2 < x1 + 12 and z0 - 12 < (az + bz) / 2 < z1 + 12)
                    or w < 0.6
                ):
                    continue
                ex = np.array([(bx - ax) / w, 0, (bz - az) / w])
                nr = np.array([-ex[2], 0, ex[0]])
                o = np.array(s["o"], float).reshape(-1, 2) * 0.01
                W = s["w"] * 0.01
                bot, top = s["bot"] * 0.01, s["top"] * 0.01
                edge = lambda m: float(o[m, 1].max()) if m.any() else top
                L.append(
                    dict(
                        a=np.array([ax, 0, az]) + nr * 0.03,
                        b=np.array([bx, 0, bz]) + nr * 0.03,
                        ex=ex,
                        nr=nr,
                        w=w,
                        bot=bot,
                        top=top,
                        ha=edge(o[:, 0] < 0.25),
                        hb=edge(o[:, 0] > W - 0.25),
                        lean=float(
                            np.random.default_rng(int(abs(ax * 7 + az * 13) * 100) % 2**31).uniform(
                                0.004, 0.023
                            )
                        ),
                        l=l,
                        s=s,
                    )
                )
    return L


def gaps(L, lo=0.012, hi=1.7):
    """pairs of ends that look the same way and almost meet: (i, end of i, j, end of j, distance along the street, step in depth)"""
    P = np.array([[f["a"], f["b"]] for f in L])
    out = []
    for i, f in enumerate(L):
        for ei, (p, sg) in enumerate(((f["a"], -1), (f["b"], 1))):
            d = P - p
            al = (d @ f["ex"]) * sg
            dp = d @ f["nr"]
            ok = (al > lo) & (al < hi) & (np.abs(dp) < 1.3)
            ok[i] = False
            best = None
            for j, ej in zip(*np.nonzero(ok)):
                g = L[j]
                if g["nr"] @ f["nr"] < 0.8:
                    continue
                far = P[j][1 - ej] - p
                if (far @ f["ex"]) * sg < al[j, ej]:
                    continue  # the other front must run on away from us
                if best is None or al[j, ej] < best[4]:
                    best = (i, ei, j, ej, al[j, ej], dp[j, ej])
            # nothing if another front already covers the gap
            if best and not any(
                (((P[k] - p) @ f["ex"]) * sg).min() < 0.01
                and (((P[k] - p) @ f["ex"]) * sg).max() > best[4] - 0.01
                and abs(((P[k] - p) @ f["nr"]).mean()) < 1.5
                and L[k]["nr"] @ f["nr"] > 0.8
                for k in range(len(L))
                if k not in (i, best[2]) and np.abs(P[k] - p).max() < 60
            ):
                out.append(best)
    seen = set()
    R = []
    for q in out:
        k = tuple(sorted(((q[0], q[1]), (q[2], q[3]))))
        if k not in seen:
            seen.add(k)
            R.append(q)
    return R


def blur(a, s):
    m = int(4 * s) + 1
    return cv2.GaussianBlur(cv2.copyMakeBorder(a, m, m, m, m, cv2.BORDER_WRAP), (0, 0), s)[
        m:-m, m:-m
    ]


def brick(S=1024, seed=4):
    """a tile of wall 1.075 m wide (5 bricks) and 1.04 m high (16 courses): colour and height"""
    r = np.random.default_rng(seed)
    C = np.zeros((S, S, 3), "f4")
    H = np.zeros((S, S), "f4")
    ph = S // 16
    pw = S / 5
    C[:] = np.array([0.30, 0.275, 0.235])
    n1 = cv2.resize(r.normal(size=(S // 2, S // 2)).astype("f4"), (S, S))
    n2 = blur(r.normal(size=(S, S)).astype("f4"), 9)
    n2 /= n2.std()
    for k in range(16):
        for j in range(5):
            t = r.uniform(0.72, 1.22)
            c = (
                np.array([0.30, 0.150, 0.088])
                * t
                * np.array([1, r.uniform(0.88, 1.12), r.uniform(0.85, 1.15)])
            )
            x0 = int((j + 0.5 * (k % 2)) * pw) + 4
            x1 = int((j + 0.5 * (k % 2) + 1) * pw) - 4
            y0 = k * ph + 4
            y1 = (k + 1) * ph - 5
            q = np.arange(x0, x1) % S
            C[np.ix_(range(y0, y1), q)] = c
            H[np.ix_(range(y0, y1), q)] = 1.0
    C *= (1 + 0.07 * n1 + 0.05 * n2)[..., None]
    H = blur(H, 1.6) + 0.05 * n1
    enc = np.where(C <= 0.0031308, C * 12.92, 1.055 * np.maximum(C, 1e-6) ** (1 / 2.4) - 0.055)
    return (np.clip(enc, 0, 1) * 255 + 0.5).astype("u1")[..., ::-1], H


def wing(f, end, wide, deep, down=0.35):
    """a strip of wall beside one end of a front, standing back, leaning along with it"""
    e, sg = (f["a"], -1.0) if end == "a" else (f["b"], 1.0)
    h = (f["ha"] if end == "a" else f["hb"]) - down
    ex = f["ex"] * sg
    y = np.linspace(f["bot"] - 0.1, h, 9)
    P = []
    U = []
    for q in y:
        for x in (-0.12, wide):
            P.append(
                e
                + ex * x
                + np.array([0, q, 0])
                + f["nr"] * (-deep + f["lean"] * max(0, q - f["bot"]))
            )
            U.append((((f["w"] if sg > 0 else 0) + sg * x) / 1.075, q / 1.04))
    P = np.array(P)
    k = np.arange(0, 2 * len(y) - 2, 2)
    T_ = np.concatenate([np.stack([k, k + 1, k + 3], 1), np.stack([k, k + 3, k + 2], 1)])
    g = np.cross(P[T_[0, 1]] - P[T_[0, 0]], P[T_[0, 2]] - P[T_[0, 0]]) @ f["nr"]
    return P, np.tile(f["nr"], (len(P), 1)), np.array(U), T_ if g > 0 else T_[:, ::-1]


if __name__ == "__main__":
    BOX = (-470, -700, -250, -250)
    L = fronts(*BOX)
    G = gaps(L)
    A = {}
    for (
        i,
        ei,
        j,
        ej,
        g,
        dp,
    ) in G:  # neighbours that almost meet: from both sides, a little past the middle
        for q, e in ((i, ei), (j, ej)):
            A[(q, "ab"[e])] = max(A.get((q, "ab"[e]), 0), g + 0.10)
    for q, e, wd in (
        (326, "a", 0.75),
        (326, "b", 0.75),
        (325, "b", 0.55),
        (325, "a", 0.45),
        (331, "a", 0.40),
        (331, "b", 0.45),
        (112, "b", 0.40),
    ):
        A[(q, e)] = max(A.get((q, e), 0), wd)  # beside the heron: fronts next to blind walls
    V = []
    N_ = []
    U = []
    T_ = []
    o = 0
    for (q, e), wd in A.items():
        p, n, u, t = wing(L[q], e, wd, 0.30 if q in (325, 326, 331, 112) else 0.24)
        V.append(p)
        N_.append(n)
        U.append(u)
        T_.append(t + o)
        o += len(p)
    S = Set()
    c, h = brick()
    gx = -(np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.9
    gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 0.9
    g = np.sqrt(1 + gx * gx + gy * gy)
    S.put(
        S.mesh(np.concatenate(V), np.concatenate(N_), np.concatenate(U), np.concatenate(T_)),
        S.mat(a=[1, 1, 1], r=0.86, ta=S.image(c, 92), tn=S.normal(gx / g, gy / g, q=88)),
    )
    S.save(sys.argv[1])
    print(len(A), "strips")
