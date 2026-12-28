"""gevel.py out.mset x0 z0 x1 z1 : photographed fronts with real windows: hole, painted reveal, frame, glazing bars,
one slightly crooked pane of glass per opening, and a room, curtain or lamp behind it."""

import sys
from stad import *
from mset import *
import mapbox_earcut as ear

PX, AT = 64, 8192


def cells(rng, n=48, w=192, h=288):
    """rooms behind the glass: albedo and light, 8 x 6 cells"""
    A = np.zeros((6 * h, 8 * w, 3), "f4")
    E = np.zeros_like(A)
    Y, X = np.mgrid[0:h, 0:w]
    x = X / w
    y = 1 - Y / h
    for k in range(n):
        kind = k % 8
        lit = k % 6 == 5 or k in (8, 27, 38)
        a = np.full((h, w, 3), 0.012, "f4")
        e = np.zeros((h, w, 3), "f4")
        a += (
            np.array([0.010, 0.014, 0.020])
            * (
                np.clip(1 - np.abs(x - rng.uniform(0.2, 0.8)) * 3, 0, 1)
                * np.clip(1 - np.abs(y - 0.5) * 2, 0, 1)
            )[..., None]
        )  # window at the far side
        if lit:
            lx, ly = rng.uniform(0.25, 0.75), rng.uniform(0.55, 0.8)
            d = np.hypot((x - lx) * 0.7, y - ly)
            g = (
                0.30 * np.exp(-((d / 0.55) ** 2))
                + 0.9 * np.exp(-((d / 0.10) ** 2))
                + 2.2 * (d < 0.045)
            )
            warm = np.array([0.24, 0.55, 1.0])
            e += g[..., None] * warm
            for _ in range(rng.integers(2, 5)):  # frames, shelves
                u, v, s, t = (
                    rng.uniform(0.05, 0.9),
                    rng.uniform(0.3, 0.8),
                    rng.uniform(0.05, 0.14),
                    rng.uniform(0.05, 0.14),
                )
                b = (abs(x - u) < s) & (abs(y - v) < t)
                e[b] *= rng.uniform(0.35, 0.8)
            e[y < rng.uniform(0.18, 0.3)] *= 0.3
        fold = lambda f, p: 0.82 + 0.18 * np.sin(x * f + p + 1.2 * np.sin(y * 2 + p))
        if kind in (1, 5):  # net curtain, whole or lower half
            m = np.ones_like(x) if kind == 1 else (y < rng.uniform(0.45, 0.62))
            c = np.array([0.52, 0.56, 0.58]) * fold(95, k)[..., None]
            t = 0.80 * m[..., None]
            a = a * (1 - t) + c * t
            e *= 1 - 0.55 * m[..., None]
        if kind in (2, 6, 3):  # drapes left and right
            q = rng.uniform(0.12, 0.24)
            m = (x < q * (1 + 0.1 * y)) | (x > 1 - q * (1.05 - 0.1 * y))
            c = (
                np.array(
                    [
                        [0.45, 0.50, 0.52],
                        [0.10, 0.13, 0.32],
                        [0.12, 0.24, 0.14],
                        [0.40, 0.46, 0.55],
                    ][k % 4]
                )
                * fold(70, k)[..., None]
            )
            a = np.where(m[..., None], c, a)
            e = np.where(m[..., None], e * 0.35 * c * 2, e)
        if kind == 7:  # roller blind
            m = y > rng.uniform(0.4, 0.75)
            a = np.where(
                m[..., None],
                np.array([0.50, 0.58, 0.62]) * (1 - 0.06 * np.sin(y * 200))[..., None],
                a,
            )
            e = np.where(m[..., None], e * 0.5, e)
        if kind in (0, 4, 2):  # plants and things on the sill
            for _ in range(rng.integers(1, 4)):
                u = rng.uniform(0.12, 0.88)
                s = rng.uniform(0.05, 0.12)
                t = rng.uniform(0.08, 0.22)
                r = np.hypot((x - u) / s, (y - 0.02 - t * 0.6) / t)
                m = r < 1 + 0.35 * np.sin(np.arctan2(y - t * 0.6, x - u) * rng.integers(5, 11) + k)
                a = np.where(m[..., None], np.array([0.02, 0.055, 0.022]), a)
                e = np.where(m[..., None], e * 0.08, e)
                m = (abs(x - u) < s * 0.5) & (y < t * 0.35)
                a = np.where(m[..., None], np.array([0.10, 0.16, 0.34]) * rng.uniform(0.4, 1), a)
                e = np.where(m[..., None], e * 0.1, e)
        r, c = divmod(k, 8)
        A[r * h : (r + 1) * h, c * w : (c + 1) * w] = a
        E[r * h : (r + 1) * h, c * w : (c + 1) * w] = e
    enc = lambda l: (
        np.where(l <= 0.0031308, l * 12.92, 1.055 * np.maximum(l, 1e-9) ** (1 / 2.4) - 0.055).clip(
            0, 1
        )
        * 255
        + 0.5
    ).astype("u1")
    return enc(A), enc(E * 0.4)


class Acc:
    """quads as plain numbers: 4 x (x,y,depth), a normal code, 4 uv pairs or None, colour"""

    def __init__(s):
        s.out = []
        s.q = []

    def quad(s, x, y, d, nc, uv=None, c=(1, 1, 1), tl=None):
        s.q.append((x, y, d, nc, uv, c, tl))

    def flush(s, P0, ex, nr, lean=0.0, bot=0.0):
        if not s.q:
            return
        e = ex / np.linalg.norm(ex)
        X, Y, D = (np.array([q[i] for q in s.q], float) for i in range(3))
        P = (
            P0
            + X[..., None] * ex
            + Y[..., None] * np.array([0, 1.0, 0])
            + (D + lean * np.clip(Y - bot, 0, 99))[..., None] * nr
        )
        NN = np.array([nr, e, -e, [0, 1, 0], [0, -1, 0]])
        N = np.repeat(NN[[q[3] for q in s.q]][:, None], 4, 1)
        if s.q[0][6] is not None:
            t = np.array([q[6] for q in s.q])
            N = N + t[..., :1] * e + t[..., 1:] * np.array([0, 1.0, 0])
            N /= np.linalg.norm(N, axis=-1, keepdims=True)
        U = (
            np.array([q[4] for q in s.q], float)
            if s.q[0][4] is not None
            else np.zeros((len(P), 4, 2))
        )
        C = np.repeat(np.array([q[5] for q in s.q], float)[:, None], 4, 1)
        f = np.einsum("ij,ij->i", np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), N[:, 0]) > 0
        s.out.append((P, N, U, C, f))
        s.q = []

    def mesh(s, S, **k):
        P, N, U, C, f = (np.concatenate(a) for a in zip(*s.out))
        t = (
            np.where(f[:, None], np.array([[0, 1, 2, 0, 2, 3]]), np.array([[0, 2, 1, 0, 3, 2]]))
            + 4 * np.arange(len(P))[:, None]
        )
        return S.mesh(
            P.reshape(-1, 3),
            N.reshape(-1, 3),
            U.reshape(-1, 2),
            t.reshape(-1, 3),
            paint=C.reshape(-1, 3),
            **k,
        )


def rects(mask, W, H, ppm):
    """glass mask -> clean list of openings x0,y0,x1,y1 in metres from the bottom left"""
    m = (mask < 128).astype("u1")
    k = max(3, int(0.11 * ppm) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), "u1"))
    k = max(3, int(0.16 * ppm) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((k, k), "u1"))
    n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
    R = []
    for x, y, w, h, a in st[1:]:
        if a < 0.62 * w * h or w < 0.30 * ppm or h < 0.28 * ppm:
            continue
        R.append([x / ppm, H - (y + h) / ppm, (x + w) / ppm, H - y / ppm])
    R = np.array(R).reshape(-1, 4)
    for a, b in ((0, 2), (1, 3)):  # line up edges that nearly agree
        for c in (a, b):
            v = R[:, c].copy()
            o = np.argsort(v)
            g = []
            for i in o:
                if g and v[i] - v[g[-1][0]] < 0.13:
                    g[-1].append(i)
                else:
                    g.append([i])
            for q in g:
                R[q, c] = np.median(v[q])
    return R


def build(S, x0, z0, x1, z1, seed=3):
    F = []
    for i in range(math.floor(x0 / 96), math.floor(x1 / 96) + 1):
        for j in range(math.floor(z0 / 96), math.floor(z1 / 96) + 1):
            for k, (s, l) in enumerate(gevels(i, j)):
                ax, az, bx, bz = [v * 0.01 for v in s["p"]]
                if not (x0 - 12 < (ax + bx) / 2 < x1 + 12 and z0 - 12 < (az + bz) / 2 < z1 + 12):
                    continue
                im = l(3)
                im = l(2) if im is None else im
                if im is None:
                    continue
                F.append((s, im, l(4), (i, j, k)))

    # shelf packing: one atlas list for whole fronts, one for the sharp lowest four metres
    def pack(items):
        pages = []
        pos = {}
        x = y = sh = 0
        pg = -1
        for k, h, w in sorted(items, key=lambda q: -q[1]):
            if pg < 0 or x + w + 8 > AT:
                x = 0
                y += sh
                sh = 0
            if pg < 0 or y + h + 8 > AT:
                pages.append(None)
                pg += 1
                x = y = 0
                sh = 0
            pos[k] = (pg, x + 4, y + 4)
            x += w + 8
            sh = max(sh, h + 8)
            pages[pg] = y + sh
        return pages, pos

    items = [((n, "a"), f[1].shape[0], f[1].shape[1]) for n, f in enumerate(F)]
    lowi = [
        ((n, "b"), f[2].shape[0], f[2].shape[1])
        for n, f in enumerate(F)
        if f[2] is not None and f[2].shape[0] >= 300
    ]
    out = {}
    for grp in (items, lowi):
        pages, pos = pack(grp)
        buf = [np.zeros((AT if h > AT // 2 else (AT // 2), AT, 3), "u1") for h in pages]
        for (n, k), (pg, x, y) in pos.items():
            im = F[n][1 if k == "a" else 2]
            c = im[..., :3]
            h, w = c.shape[:2]
            e = cv2.copyMakeBorder(c, 4, 4, 4, 4, cv2.BORDER_REPLICATE)
            buf[pg][y - 4 : y + h + 4, x - 4 : x + w + 4] = e
            out[(n, k)] = (pg if k == "a" else ("b", pg), x, y, w, h, buf[pg].shape[0])
        for pg, b in enumerate(buf):
            ro = None
            b0_ = b
            b = np.clip(b.astype("f4") * 1.10, 0, 255).astype("u1")
            key = pg if grp is items else ("b", pg)
            S.gm = getattr(S, "gm", {})
            if MAX:
                S.gm[key] = S.mat(a=[1, 1, 1], r=0.82, ta=S.image(b, 90, lo=2048))
                continue
            L = cv2.cvtColor(b0_, cv2.COLOR_BGR2GRAY).astype("f4") / 255
            hp = cv2.GaussianBlur(L, (0, 0), 0.7) - cv2.GaussianBlur(L, (0, 0), 5)
            k = 2.6
            gx = -(np.roll(hp, -1, 1) - np.roll(hp, 1, 1)) * k
            gy = (np.roll(hp, -1, 0) - np.roll(hp, 1, 0)) * k
            g = np.sqrt(1 + gx * gx + gy * gy)
            S.gm[key] = S.mat(
                a=[1, 1, 1],
                r=0.82,
                ta=S.image(b, 90, lo=2048),
                tn=S.normal(gx / g, gy / g, q=88) if not MAX else 0,
            )
    rim = []
    capv = []
    A = {}
    fr, gl = Acc(), Acc()
    rng = np.random.default_rng(seed)
    nw = 0
    for n, (s, im, low, _) in enumerate(F):
        ax, az, bx, bz = [v * 0.01 for v in s["p"]]
        w = math.hypot(bx - ax, bz - az)
        if w < 0.6:
            continue
        W = s["w"] * 0.01
        top, bot = s["top"] * 0.01, s["bot"] * 0.01
        H = top - bot
        o = np.array(s["o"], float).reshape(-1, 2) * 0.01
        ex = np.array([(bx - ax) / w, 0, (bz - az) / w]) * w / W
        nr = np.array([-ex[2], 0, ex[0]])
        nr /= np.linalg.norm(nr)
        P0 = np.array([ax, 0, az]) + nr * 0.03
        lean = float(
            np.random.default_rng(int(abs(ax * 7 + az * 13) * 100) % 2**31).uniform(0.004, 0.023)
        )
        to = lambda x, y, d=0.0: (
            P0
            + ex * np.asarray(x, float)[..., None]
            + np.array([0, 1.0, 0]) * np.asarray(y, float)[..., None]
            + nr
            * (np.asarray(d, float) + lean * np.clip(np.asarray(y, float) - bot, 0, 99))[..., None]
        )  # old houses lean over the street
        poly = np.vstack([[[0, bot]], [[W, bot]], o[::-1]])
        poly[:, 0] = np.clip(poly[:, 0], 0, W)
        keep = [0]
        for i in range(1, len(poly)):
            if np.hypot(*(poly[i] - poly[keep[-1]])) > 0.004:
                keep.append(i)
        poly = poly[keep]
        import shapely.geometry as sg

        area = sg.Polygon(poly).buffer(0)
        if area.is_empty or area.area < 0.5:
            continue
        R = np.zeros((0, 4)) if im.shape[2] < 4 else rects(im[..., 3], W, H, im.shape[0] / H)
        good = []
        for r in R:
            r = r + np.array([0, bot, 0, bot])
            b = sg.box(*r)
            if (
                r[2] - r[0] > 0.28
                and r[3] - r[1] > 0.25
                and area.contains(b.buffer(0.05))
                and not any(b.buffer(0.03).intersects(sg.box(*q)) for q in good)
            ):
                good.append(r)
        cut = sg.MultiPolygon([sg.box(*r) for r in good]) if good else None
        wall = area.difference(cut) if cut else area
        ylow = bot + 4.0 if (n, "b") in out else -99
        # thickness: the side of the front all round, and a dark back that closes it
        q = np.array(area.exterior.coords)[:-1] if area.geom_type == "Polygon" else poly
        q2 = np.roll(q, -1, 0)
        dl = q2 - q
        ln = np.hypot(*dl.T)
        ok_ = ln > 0.01
        q, q2, dl, ln = q[ok_], q2[ok_], dl[ok_], ln[ok_]
        ar = ((q[:, 0] * q2[:, 1] - q2[:, 0] * q[:, 1]).sum()) / 2
        on_ = np.stack([dl[:, 1], -dl[:, 0]], 1) / ln[:, None] * (1 if ar > 0 else -1)
        bg = im[
            max(0, int(im.shape[0] * 0.35)) : int(im.shape[0] * 0.6),
            : max(4, im.shape[1] // 12),
            :3,
        ].reshape(-1, 3)
        cb = lin(np.median(bg, 0)[::-1] / 255.0) * 0.85
        DP = -0.34
        Pq = np.stack(
            [
                to(q[:, 0], q[:, 1], 0.0),
                to(q2[:, 0], q2[:, 1], 0.0),
                to(q2[:, 0], q2[:, 1], DP - lean * 0),
                to(q[:, 0], q[:, 1], DP),
            ],
            1,
        )
        eh = ex / np.linalg.norm(ex)
        Nq = on_[:, :1] * eh + on_[:, 1:] * np.array([0, 1.0, 0])
        rim.append((Pq, np.repeat(Nq[:, None], 4, 1), np.tile(cb, (len(Pq), 4, 1))))
        if area.geom_type == "Polygon":
            V = np.array(area.exterior.coords)[:-1]
            T_ = ear.triangulate_float64(V, np.array([len(V)])).reshape(-1, 3)
            if len(T_):
                capv.append((to(V[:, 0], V[:, 1], DP + 0.01), T_, -nr))
        for part, key in ((sg.box(-9, ylow, 999, 99), "a"), (sg.box(-9, -99, 999, ylow), "b")):
            q = wall.intersection(part)
            if q.is_empty or (key == "b" and ylow < -90):
                continue
            for g in getattr(q, "geoms", [q]):
                if g.geom_type != "Polygon" or g.area < 1e-4:
                    continue
                rings = [np.array(g.exterior.coords)[:-1]] + [
                    np.array(r.coords)[:-1] for r in g.interiors
                ]
                V = np.vstack(rings)
                T_ = ear.triangulate_float64(V, np.cumsum([len(r) for r in rings])).reshape(-1, 3)
                if not len(T_):
                    continue
                pg, x, y, iw, ih, PH = out[(n, key)]
                ph = H if key == "a" else 4.0
                u = (x + V[:, 0] / W * iw) / AT
                v = 1 - (y + (1 - (V[:, 1] - bot) / ph) * ih) / PH
                a = A.setdefault(pg, [[], [], [], [], 0])
                p = to(V[:, 0], V[:, 1])
                f = np.cross(p[T_[0][1]] - p[T_[0][0]], p[T_[0][2]] - p[T_[0][0]])
                T_ = T_ if f @ nr > 0 else T_[:, ::-1]
                a[0].append(p)
                a[1].append(np.tile(nr, (len(p), 1)))
                a[2].append(np.stack([u, v], 1))
                a[3].append(T_ + a[4])
                a[4] += len(p)
        # windows
        hs_ = np.random.default_rng(
            abs(hash(s.get("h", "x") + str(s["e"]))) % 2**31
            if False
            else int("".join(c for c in s.get("h", "7") if c.isdigit())[-6:] or 7)
        )
        style = hs_.integers(0, 5)
        ppm = im.shape[0] / H
        for r in good:
            X0, Y0, X1, Y1 = r
            w_, h_ = X1 - X0, Y1 - Y0
            nw += 1
            # paint colour from the photo just outside the opening
            a0, b0, a1, b1 = [
                int(q * ppm)
                for q in (X0 - 0.07, H - (Y1 - bot) - 0.07, X1 + 0.07, H - (Y0 - bot) + 0.07)
            ]
            ring = (
                np.concatenate(
                    [
                        im[max(0, b0) : max(1, b0 + 4), max(0, a0) : a1, :3].reshape(-1, 3),
                        im[max(0, b1 - 4) : b1, max(0, a0) : a1, :3].reshape(-1, 3),
                    ]
                )
                if a1 > a0
                else np.array([[200, 205, 205]])
            )
            c = np.median(ring, 0)[::-1] / 255.0 if len(ring) else np.array([0.8, 0.8, 0.78])
            L_ = c.mean()
            c = lin(
                np.array([0.80, 0.79, 0.74])
                if L_ < 0.52 or c.max() - c.min() > 0.2
                else np.clip(c * 1.08, 0, 0.88)
            )
            D = 0.085 + 0.02 * (style % 2)
            E = -D - 0.03
            c = tuple(c)
            fr.quad((X0,) * 4, (Y0, Y1, Y1, Y0), (0, 0, E, E), 1, c=c)
            fr.quad((X1,) * 4, (Y0, Y1, Y1, Y0), (0, 0, E, E), 2, c=c)
            fr.quad((X0, X1, X1, X0), (Y1,) * 4, (0, 0, E, E), 4, c=c)
            c9 = tuple(q * 0.9 for q in c)
            fr.quad((X0, X1, X1, X0), (Y0,) * 4, (0.035, 0.035, E, E), 3, c=c9)
            fr.quad((X0, X1, X1, X0), (Y0 - 0.05, Y0 - 0.05, Y0, Y0), (0.035,) * 4, 0, c=c9)

            def bar(xa, ya, xb, yb, d0, d1):
                fr.quad((xa, xb, xb, xa), (ya, ya, yb, yb), (d0,) * 4, 0, c=c)
                fr.quad((xa,) * 4, (ya, yb, yb, ya), (d0, d0, d1, d1), 2, c=c)
                fr.quad((xb,) * 4, (ya, yb, yb, ya), (d0, d0, d1, d1), 1, c=c)
                fr.quad((xa, xb, xb, xa), (ya,) * 4, (d0, d0, d1, d1), 4, c=c)
                fr.quad((xa, xb, xb, xa), (yb,) * 4, (d0, d0, d1, d1), 3, c=c)

            f = 0.05 if w_ > 0.6 else 0.035
            big = w_ > 1.9 and h_ < w_ * 1.6
            if w_ > 1.55 and not big or w_ > 2.6:
                nx_ = max(2, int(round(w_ / 1.05)))
            else:
                nx_ = 1
            for a in range(nx_):  # casements side by side
                xa, xb = X0 + w_ * a / nx_, X0 + w_ * (a + 1) / nx_
                for u0, u1, v0, v1 in (
                    (xa, xa + f, Y0, Y1),
                    (xb - f, xb, Y0, Y1),
                    (xa, xb, Y0, Y0 + f * 1.3),
                    (xa, xb, Y1 - f, Y1),
                ):
                    bar(u0, v0, u1, v1, -0.03, -D)
                ia, ib, ja, jb = xa + f, xb - f, Y0 + f * 1.3, Y1 - f
                iw, ih = ib - ia, jb - ja
                if iw < 0.12 or ih < 0.12:
                    continue
                split = ih > 1.05
                ym = ja + ih * ([0.5, 0.62, 0.5, 0.66, 0.55][style]) if split else jb
                sash = (
                    [(ja, ym - 0.022 if split else jb, 1.0), (ym + 0.022, jb, 0.0)]
                    if split
                    else [(ja, jb, 0.0)]
                )
                if split:
                    bar(ia, ym - 0.022, ib, ym + 0.022, -0.045, -D)
                cell = int(rng.integers(0, 48))
                if rng.random() < 0.45 and cell % 6 == 5:
                    cell -= 1
                for ya, yb, lowr in sash:
                    g = 0.013
                    cols = (
                        1
                        if iw < 0.5
                        else {0: 2, 1: 2 if not lowr else 1, 2: 1, 3: 3 if not lowr else 1, 4: 2}[
                            style
                        ]
                    )
                    rws = (
                        {0: 2, 1: 1, 2: 1, 3: 1, 4: 2 if not lowr else 1}[style]
                        if yb - ya > 0.55
                        else 1
                    )
                    dg = -D + 0.022 - 0.022 * lowr
                    for q in range(1, cols):
                        bar(
                            ia + iw * q / cols - g,
                            ya,
                            ia + iw * q / cols + g,
                            yb,
                            dg + 0.022,
                            dg - 0.005,
                        )
                    for q in range(1, rws):
                        bar(
                            ia,
                            ya + (yb - ya) * q / rws - g,
                            ib,
                            ya + (yb - ya) * q / rws + g,
                            dg + 0.022,
                            dg - 0.005,
                        )
                    for q in range(cols):
                        for t in range(rws):
                            u0, u1, v0, v1 = (
                                ia + iw * q / cols,
                                ia + iw * (q + 1) / cols,
                                ya + (yb - ya) * t / rws,
                                ya + (yb - ya) * (t + 1) / rws,
                            )
                            tl = rng.normal(0, 0.0035, 2) + rng.normal(0, 0.0022, (4, 2))
                            cu = lambda x: (cell % 8 + 0.01 + 0.98 * (x - ia) / iw) / 8
                            cv_ = lambda y: 1 - (cell // 8 + 0.01 + 0.98 * (1 - (y - ja) / ih)) / 6
                            gl.quad(
                                (u0, u1, u1, u0),
                                (v0, v0, v1, v1),
                                (dg,) * 4,
                                0,
                                uv=(
                                    (cu(u0), cv_(v0)),
                                    (cu(u1), cv_(v0)),
                                    (cu(u1), cv_(v1)),
                                    (cu(u0), cv_(v1)),
                                ),
                                tl=tl,
                            )
        fr.flush(P0, ex, nr, lean, bot)
        gl.flush(P0, ex, nr, lean, bot)
    for pg, (p, n, u, t, _) in A.items():
        S.put(
            S.mesh(np.concatenate(p), np.concatenate(n), np.concatenate(u), np.concatenate(t)),
            S.gm[pg],
        )
    P = np.concatenate([r[0] for r in rim])
    N_ = np.concatenate([r[1] for r in rim])
    C_ = np.concatenate([r[2] for r in rim])
    f = np.einsum("ij,ij->i", np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), N_[:, 0]) > 0
    t = (
        np.where(f[:, None], np.array([[0, 1, 2, 0, 2, 3]]), np.array([[0, 2, 1, 0, 3, 2]]))
        + 4 * np.arange(len(P))[:, None]
    )
    S.put(
        S.mesh(
            P.reshape(-1, 3), N_.reshape(-1, 3), None, t.reshape(-1, 3), paint=C_.reshape(-1, 3)
        ),
        S.mat(a=[1, 1, 1], r=0.9),
    )
    o = 0
    V = []
    Tt = []
    Nn = []
    for v, t, n_ in capv:
        V.append(v)
        Tt.append(t + o)
        Nn.append(np.tile(n_, (len(v), 1)))
        o += len(v)
    S.put(
        S.mesh(np.concatenate(V), np.concatenate(Nn), None, np.concatenate(Tt)),
        S.mat(a=[0.02, 0.018, 0.016], r=1.0),
    )
    S.put(fr.mesh(S), S.mat(a=[1, 1, 1], r=0.38))
    al, em = cells(np.random.default_rng(1))
    S.put(
        gl.mesh(S),
        S.mat(
            a=[1, 1, 1],
            r=0.012,
            bior=1.55,
            ta=S.image(al, 92, lo=1536),
            e=[1.0, 1.0, 1.0],
            te=S.image(em, 92, lo=1536),
        ),
    )
    print(len(F), "fronts", nw, "windows")


if __name__ == "__main__":
    S = Set()
    build(S, *map(float, sys.argv[2:6]))
    S.save(sys.argv[1])
