"""reiger.py: the heron for near shots. The game's bird and its motions stay; new are a beak in two halves with a slit, a groove and nostrils, a line at the corner of the mouth,
fine feathers that cover head and neck, black streaks down the front of the neck, loose down against the light and thin crest plumes.
reiger.py NAME.. : bakes clips/vol/reiger-NAME.mset and takes the old heron out of the clips that exist (the records only, in place)."""

import sys
from dier import *
from scipy.spatial import cKDTree
import cv2

enc8 = lambda x: (
    255 * np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - 0.055)
)
ss = lambda x, a, b: (lambda u: u * u * (3 - 2 * u))(
    np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
)
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def wob(p, f, seed):  # noise in space, about -1..1
    r = np.random.default_rng(seed)
    h = 0
    for _ in range(12):
        h = h + np.sin(p @ unit(r.normal(size=3)) * f * r.uniform(0.6, 1.6) + r.random() * 6.28)
    return h / 3.4


def beak(k=130, m=30):
    """two halves; -> positions, normals, colours, triangles, bone"""
    zb = -0.2900
    zt = -0.4395
    S = np.r_[np.linspace(0, 0.9, k - 16), 1 - 0.1 * np.linspace(1, 0, 17)[1:] ** 1.6]
    z = zb + (zt - zb) * S
    Z0 = np.array([-0.437, -0.4209, -0.4044, -0.3874, -0.3698, -0.3512, -0.3331, -0.3125, -0.290])
    f = lambda v: np.interp(z, np.r_[-0.4395, Z0], v)
    from scipy.ndimage import gaussian_filter1d as gs

    top = gs(
        f([0.8341, 0.8348, 0.8370, 0.8388, 0.8406, 0.8425, 0.8447, 0.8478, 0.8541, 0.8600]),
        3,
        mode="nearest",
    )
    mid = gs(
        f([0.8338, 0.8339, 0.8346, 0.8353, 0.8359, 0.8364, 0.8370, 0.8377, 0.8385, 0.8390]),
        3,
        mode="nearest",
    )
    bot = gs(
        f([0.8335, 0.8331, 0.8322, 0.8314, 0.8306, 0.8302, 0.8301, 0.8298, 0.8287, 0.8272]),
        3,
        mode="nearest",
    )
    wd = gs(
        f([0.0002, 0.0008, 0.0021, 0.0032, 0.0043, 0.0055, 0.0070, 0.0090, 0.0139, 0.0165]),
        3,
        mode="nearest",
    )
    P = []
    Q = []
    Cc = []
    F = []
    B = []
    o = 0
    for up in (1, 0):
        h = (top - mid) if up else (mid - bot)
        e = 2.35 - 0.35 * S
        a = np.linspace(0, np.pi, m)
        x = []
        y = []
        c, s = np.cos(a)[None], np.sin(a)[None]
        ex = (2 / e)[:, None]
        X = -np.sign(c) * np.abs(c) ** ex * wd[:, None] * (1 if up else 0.95)
        Y = s**ex * h[:, None]
        fr = Y / np.maximum(h[:, None], 1e-6)
        side = np.abs(X) / np.maximum(wd[:, None], 1e-6)
        sl = 0.00022 * np.minimum(1, wd / 0.004)[:, None]
        lip = (1 - ss(Y, 0, 0.0011)) * np.minimum(1, wd / 0.006)[:, None]
        X = X - np.sign(X) * lip * 0.0008
        dark = np.ones_like(X)
        dark *= 0.16 + 0.84 * ss(Y, 0.0000, 0.00075)
        if up:
            g = (
                np.exp(-(((fr - 0.50) / 0.17) ** 2))
                * (1 - ss(S, 0.45, 0.62))[:, None]
                * ss(S, 0.07, 0.14)[:, None]
            )
            n = (
                np.exp(-(((fr - 0.47) / 0.105) ** 2))
                * (ss(S, 0.150, 0.175) * (1 - ss(S, 0.235, 0.27)))[:, None]
            )
            X = X - np.sign(X) * (g * 0.00050 + n * 0.0010)
            dark *= (1 - 0.28 * g) * (1 - 0.90 * n)
        Yw = mid[:, None] + (1 if up else -1) * (Y + sl)
        p = np.stack([X, Yw, np.broadcast_to(z[:, None], X.shape)], -1)
        q = p.copy()
        q[..., 1] = 0
        str_ = (
            wob(p * [260, 420, 9], 1.0, 5 + up) * 0.5 + wob(p * [120, 200, 30], 1.0, 8 + up) * 0.5
        )
        S_ = S[:, None]
        if up:
            r = ss(fr, 0.42, 0.95)
            c0 = np.array([0.46, 0.325, 0.115])
            c1 = np.array([0.110, 0.082, 0.050])
            c2 = np.array([0.52, 0.36, 0.13])
            c3 = np.array([0.33, 0.31, 0.135])
            col = c0 + (c2 - c0) * ss(S_, 0.55, 1.0)[..., None]
            col = col + (c3 - col) * (0.85 * (1 - ss(S_, 0.10, 0.34)))[..., None]
            col = col + (c1 - col) * (
                r * (0.92 - 0.55 * ss(S_, 0.55, 0.97)) * (0.85 + 0.25 * str_)
            )[..., None].clip(0, 1)
        else:
            c0 = np.array([0.60, 0.355, 0.095])
            c1 = np.array([0.50, 0.33, 0.16])
            c2 = np.array([0.55, 0.38, 0.14])
            col = c0 + (c1 - c0) * (1 - ss(S_, 0.08, 0.35))[..., None]
            col = col + (c2 - col) * ss(S_, 0.6, 1.0)[..., None]
        col = np.broadcast_to(col, p.shape) * (1 + 0.13 * str_)[..., None]
        sk = np.array([0.42, 0.395, 0.215]) if up else np.array([0.56, 0.50, 0.40])
        col = (
            col
            + (sk - col)
            * (
                (1 - ss(S_ + 0.05 * wob(p * [1, 1, 0.2], 420.0, 31), 0.02, 0.185))
                * (0.92 if up else 0.8)
            )[..., None]
        )
        col = col * dark[..., None]
        # inwards, so that the slit has depth
        i0 = np.stack(
            [
                p[:, 0] + np.stack([wd * 0.35, np.full(k, (0.0006 if up else -0.0006)), 0 * z], -1),
                p[:, -1]
                + np.stack([-wd * 0.35, np.full(k, (0.0006 if up else -0.0006)), 0 * z], -1),
            ],
            1,
        )
        p = np.concatenate([i0[:, :1], p, i0[:, 1:]], 1)
        col = np.concatenate([col[:, :1] * 0.1, col, col[:, -1:] * 0.1], 1)
        M = m + 2
        i = np.arange(k * M).reshape(k, M)
        t = np.concatenate(
            [
                np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:]], -1).reshape(-1, 3),
                np.stack([i[:-1, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 3),
            ]
        )
        v = p.reshape(-1, 3)
        g = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
        c_ = v[t].mean(1) - np.array([0, 0.8375, 0])
        c_[:, 2] = 0
        t = t if (g * c_).sum() > 0 else t[:, ::-1]
        nn = np.zeros_like(v)
        g = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
        [np.add.at(nn, t[:, j], g) for j in range(3)]
        P.append(v)
        Q.append(unit(nn))
        Cc.append(col.reshape(-1, 3))
        F.append(t + o)
        B.append(np.full(len(v), 19 if up else 22))
        o += len(v)
    return (
        np.concatenate(P),
        np.concatenate(Q),
        np.concatenate(Cc),
        np.concatenate(F),
        np.concatenate(B),
    )


def build(fine=False, seed=4):
    """fine: a face that fills the picture"""
    b = Beast("dier-reiger")
    g = np.random.default_rng(seed)
    d = b.d
    t = d["tri"]
    p = b.p + [0, 0.95, 0]
    uv = d["uv"]
    U = uv[t].reshape(len(t), -1) * 1024
    im = lin(prints_("dier-reiger")[int(d["layer"][0])][0][..., 2::-1] / 255.0).astype("f4")
    on = (U[:, 0::2].max(1) <= 510) & (U[:, 1::2].max(1) <= 709) & (U[:, 1::2].min(1) >= 514)
    old = (
        (U[:, 0::2].min(1) >= 300)
        & (U[:, 0::2].max(1) <= 418)
        & (U[:, 1::2].min(1) >= 960)
        & (p[t][:, :, 2].max(1) < -0.2)
        & (p[t][:, :, 1].min(1) > 0.75)
    )
    keep = t[~old]
    s = t[on]
    c = p[s].mean(1)
    s = s[~((np.abs(c[:, 0]) > 0.012) & (c[:, 1] < 0.36))]
    A = 0.5 * np.linalg.norm(np.cross(p[s[:, 1]] - p[s[:, 0]], p[s[:, 2]] - p[s[:, 0]]), axis=1)
    yy = p[s].mean(1)[:, 1]

    def scatter(k, w):
        j = g.choice(len(s), k, p=w / w.sum())
        r = np.sqrt(g.random(k))
        q = g.random(k)
        return j, np.stack([1 - r, r * (1 - q), r * q], 1)

    mixv = lambda V, j, w: np.einsum("nk,nkc->nc", w, V[s[j]])
    sj, sb = scatter(240000 if fine else 120000, A * (1 + 6 * (yy > 0.58)))
    SP = mixv(p, sj, sb)
    SN = unit(mixv(b.n, sj, sb))
    tr = cKDTree(SP)
    photo = lambda u: cv2.remap(
        im,
        (u[:, 0] * 1024 - 0.5).astype("f4")[None],
        (u[:, 1] * 1024 - 0.5).astype("f4")[None],
        cv2.INTER_LINEAR,
    )[0]
    eye = np.array([0.0275, 0.8522, -0.2700])
    V = []
    N_ = []
    K = []
    T_ = []
    J = []
    W = []
    M = []
    o = 0

    def add(v, n, col, tri, jo, we, code):
        nonlocal o
        V.append(v)
        N_.append(n)
        K.append(col)
        T_.append(tri + o)
        J.append(jo)
        W.append(we)
        M.append(np.full(len(v), code))
        o += len(v)

    def cards(k, w, L, Wd, lift, rows_, hw, tone, way, keepf=None, ink=None, code=99, curl=0.0):
        j, q = scatter(k, w)
        P = mixv(p, j, q)
        n = unit(mixv(b.n, j, q))
        uu = np.einsum("nk,nkc->nc", q, uv[s[j]])
        col = photo(uu)
        if keepf is not None:
            h = keepf(P, n, col)
            j, q, P, n, uu, col = j[h], q[h], P[h], n[h], uu[h], col[h]
        k = len(P)
        f = way(P, n) + g.normal(0, 0.085, (k, 3))
        f = unit(f - (f * n).sum(1, keepdims=True) * n)
        sd = np.cross(n, f)
        l = L(P) * g.uniform(0.72, 1.28, k)
        wd = Wd(P) * g.uniform(0.75, 1.25, k)
        li = lift * g.uniform(0.25, 1.8, k)
        root = s[j][np.arange(k), q.argmax(1)]
        col = col * g.uniform(0.93, 1.045, (k, 1))
        if ink is not None:
            col = ink(P, n, col)
        vv = []
        nv = []
        cv = []
        for r, u in enumerate(rows_):
            x = P + f * (l * u)[:, None]
            _, i = tr.query(x, workers=2)
            m = SN[i]
            x = (
                x
                - m * np.einsum("ij,ij->i", x - SP[i], m)[:, None] * (1 - curl)
                + m * (0.00065 + li * u**1.3)[:, None]
            )
            for sg in (-1, 1) if hw[r] else (0,):
                vv.append(
                    x + sd * (sg * hw[r] * wd / 2)[:, None] - m * (abs(sg) * wd * 0.10)[:, None]
                )
                nv.append(unit(m + sd * (sg * 0.26) + f * 0.08 + g.normal(0, 0.03, m.shape)))
                cv.append(col * tone[r])
        c = len(vv)
        tri = (
            [[0, 1, 3], [0, 3, 2], [2, 3, 4]]
            if c == 5
            else [[0, 1, 3], [0, 3, 2], [2, 3, 5], [2, 5, 4], [4, 5, 6]]
        )
        ev = lambda x: np.stack(x, 1).reshape(-1, 3)
        add(
            ev(vv),
            ev(nv),
            ev(cv).clip(0.004, 0.95),
            (np.array(tri)[None] + c * np.arange(k)[:, None, None]).reshape(-1, 3),
            np.repeat(b.J[root], c, 0),
            np.repeat(b.W[root], c, 0),
            code,
        )
        return k

    def way(P, n):  # backwards over the head, then down the neck
        k = ss(P[:, 1] - 0.30 * (P[:, 2] + 0.23), 0.772, 0.822)[:, None]
        h = np.stack([0 * k[:, 0], -0.18 - 0.9 * ss(P[:, 2], -0.225, -0.185), np.ones(len(P))], 1)
        ne = np.tile([0, -1.0, 0.10], (len(P), 1))
        return unit(h) * k + unit(ne) * (1 - k)

    headk = lambda P: ss(P[:, 1] - 0.30 * (P[:, 2] + 0.23), 0.772, 0.815)

    def bare(P, n, col):  # no feathers on the yellow skin before the eye, nor on the eye
        yel = (col[:, 0] + col[:, 1]) / 2 - 1.35 * col[:, 2]
        q = P * [0, 1, 1] + np.abs(P) * [1, 0, 0]
        e = np.linalg.norm((q - eye) * [0.6, 1, 1], axis=1)
        lore = (P[:, 2] < -0.262) & (yel > 0.045) & (P[:, 1] < 0.862)
        return ~lore & (e > 0.0072) & (P[:, 2] > -0.3085)

    def tint(P, n, col):
        l = col.mean(1, keepdims=True)
        nk = (1 - headk(P))[:, None]
        col = col * (1 - 0.55 * nk) + l * np.array([1.0, 0.985, 0.955]) * 0.55 * nk
        side = np.clip(np.abs(n[:, 0]), 0, 1)[:, None] * nk * ss(P[:, 1], 0.56, 0.64)[:, None]
        col = (
            col
            * (1 - side * (0.17 + 0.10 * wob(P, 60.0, 3)[:, None]) * np.array([1.05, 1.0, 0.90]))
            * (1 + 0.05 * wob(P, 170.0, 4))[:, None]
        )
        x = np.abs(P[:, 0])
        sg = np.sign(P[:, 0])
        dash = np.sin(
            P[:, 1] * 2 * np.pi / 0.027 + 1.5 * sg + 1.1 * np.sin(P[:, 1] * 61.0)
        ) + 0.55 * wob(P * [1, 0.3, 1], 330.0, 6)
        st = (
            (n[:, 2] < -0.45)
            & (P[:, 1] < 0.775)
            & (P[:, 1] > 0.44)
            & (np.abs(x - 0.0078 - 0.004 * ss(P[:, 1], 0.60, 0.46)) < 0.0044)
            & (dash > 0.12)
        )
        col[st] = np.array([0.030, 0.031, 0.036]) * g.uniform(0.7, 1.9, (st.sum(), 1))
        return col

    three = (0.0, 0.62, 1.0)
    hw3 = (0.62, 1.0, 0.0)
    tn3 = (0.83, 0.97, 1.02)
    z_ = p[s].mean(1)[:, 2]
    hd = yy > 0.775
    nk = (yy > 0.575) & ~hd
    up = yy > 0.60
    if fine:
        n1 = cards(
            30000,
            A * hd,
            lambda P: 0.0088 + 0.0062 * (1 - headk(P)),
            lambda P: 0.00068 + 0.00035 * (1 - headk(P)),
            0.00050,
            three,
            hw3,
            tn3,
            way,
            bare,
            tint,
        )
        n2 = cards(
            24000,
            A * (nk & up),
            lambda P: 0.0165,
            lambda P: 0.00115,
            0.00075,
            three,
            hw3,
            tn3,
            way,
            bare,
            tint,
        )
        n3 = cards(
            3600,
            A * (hd | (nk & up)),
            lambda P: 0.0085 + 0.004 * (1 - headk(P)),
            lambda P: 0.00026,
            0.0042,
            three,
            (0.8, 0.7, 0.0),
            (0.97, 1.02, 1.05),
            way,
            bare,
            tint,
            curl=0.4,
        )
        n4 = cards(
            3000,
            A * (yy > 0.50) * (yy < 0.60),
            lambda P: 0.021,
            lambda P: 0.0026,
            0.0010,
            three,
            hw3,
            tn3,
            way,
            bare,
            tint,
        )
    else:
        n1 = cards(
            9000,
            A * hd,
            lambda P: 0.0098 + 0.0062 * (1 - headk(P)),
            lambda P: 0.00118 + 0.0004 * (1 - headk(P)),
            0.00065,
            three,
            hw3,
            tn3,
            way,
            bare,
            tint,
        )
        n2 = cards(
            10500,
            A * nk,
            lambda P: 0.0185,
            lambda P: 0.00178,
            0.0009,
            three,
            hw3,
            tn3,
            way,
            bare,
            tint,
        )
        n3 = cards(
            900,
            A * (hd | nk),
            lambda P: 0.010,
            lambda P: 0.00050,
            0.0040,
            three,
            (0.8, 0.7, 0.0),
            (0.97, 1.02, 1.05),
            way,
            bare,
            tint,
            curl=0.4,
        )
        n4 = 0
    # the body as it was; and long loose plumes at the foot of the neck
    seven = (0.0, 0.5, 0.86, 1.0)
    bk = lambda P, n: np.clip(n[:, 1], 0, 1)
    j = cards(
        6400,
        A * (yy <= 0.585),
        lambda P: 0.030,
        lambda P: 0.0078,
        0.0020,
        seven,
        (0.55, 1.0, 0.72, 0.0),
        (0.78, 0.90, 0.98, 1.0),
        lambda P, n: np.tile([0, -0.30, 1.0], (len(P), 1)),
        None,
        None,
        code=99,
    )
    n5 = cards(
        520,
        A * ((yy > 0.47) & (yy < 0.60) & (z_ < -0.15)),
        lambda P: 0.062,
        lambda P: 0.0024,
        0.0052,
        seven,
        (0.6, 1.0, 0.55, 0.0),
        (0.86, 0.95, 1.0, 1.02),
        lambda P, n: np.tile([0, -1.0, -0.02], (len(P), 1)),
        None,
        tint,
        curl=0.5,
    )
    # the beak and the corner of the mouth
    v, n, col, tri, bo = beak(*((150, 40) if fine else (70, 20)))
    jo = np.zeros((len(v), 4), int)
    jo[:] = bo[:, None]
    we = np.zeros((len(v), 4))
    we[:, 0] = 1.0
    add(v, n, col.clip(0.004, 0.95), tri, jo, we, 98)
    for sx in (-1, 1):
        u = np.linspace(0, 1, 40)
        z = -0.3090 + 0.0440 * u
        y = 0.8387 - 0.0006 * u - 0.0046 * u**2.0
        x = np.stack([sx * np.full(40, 0.018), y, z], 1)
        side_ = np.sign(SP[:, 0]) == sx
        tk = cKDTree(SP[side_][:, 1:])
        _, i = tk.query(x[:, 1:], k=6)
        x[:, 0] = SP[side_][i, 0].mean(1)
        n = unit(SN[side_][i].mean(1))
        h = (0.00036 * (1 - u) ** 0.8 + 0.00002)[:, None] * np.array([0, 1.0, 0])
        a = x + n * 0.00035
        vq = np.stack([a - h, a + h], 1).reshape(-1, 3)
        i = np.arange(39) * 2
        tri = np.concatenate([np.stack([i, i + 1, i + 3], 1), np.stack([i, i + 3, i + 2], 1)])
        gq = np.cross(vq[tri[0, 1]] - vq[tri[0, 0]], vq[tri[0, 2]] - vq[tri[0, 0]])
        tri = tri if gq[0] * sx > 0 else tri[:, ::-1]
        jo = np.full((80, 4), 19)
        we = np.zeros((80, 4))
        we[:, 0] = 1.0
        add(
            vq,
            np.repeat(n, 2, 0),
            np.repeat(
                np.array([[0.055, 0.045, 0.028]]) * (1 - u[:, None])
                + np.array([[0.20, 0.18, 0.12]]) * u[:, None],
                2,
                0,
            ),
            tri,
            jo,
            we,
            98,
        )
    # crest: thin, from inside the black cap
    x = np.linspace(0, 1, 23)
    for q, (sx, ln, dr, w0, y0) in enumerate(
        (
            (-0.0050, 0.178, 0.080, 0.0027, 0.8705),
            (0.0058, 0.160, 0.093, 0.0025, 0.8700),
            (0.0010, 0.118, 0.050, 0.0021, 0.8715),
            (-0.0085, 0.086, 0.052, 0.0018, 0.8665),
            (0.0092, 0.078, 0.056, 0.0018, 0.8660),
            (0.0030, 0.066, 0.034, 0.0016, 0.8700),
        )
    ):
        cc = np.stack(
            [
                sx * (1 + 1.5 * x),
                y0 - 0.012 * x - dr * x**1.9 + 0.004 * np.sin(x * 4 + q),
                -0.243 + ln * x,
            ],
            1,
        )
        wd = w0 * np.sin(np.pi * np.clip(x**0.7 * 0.93 + 0.05, 0, 1)) ** 0.75 + 0.00012
        for a in (0.25, 1.35):
            e = np.array([np.cos(a), np.sin(a), 0])
            nn = np.array([-np.sin(a), np.cos(a), 0.15])
            vq = np.stack([cc - e * wd[:, None] / 2, cc + e * wd[:, None] / 2], 1).reshape(-1, 3)
            i = np.arange(22) * 2
            tri = np.concatenate([np.stack([i, i + 1, i + 3], 1), np.stack([i, i + 3, i + 2], 1)])
            jo = np.full((46, 4), 18)
            we = np.zeros((46, 4))
            we[:, 0] = 1.0
            add(vq, np.tile(unit(nn), (46, 1)), np.full((46, 3), 0.013), tri, jo, we, 97)
    v, n, col, tri, jo, we, cd = (np.concatenate(q) for q in (V, N_, K, T_, J, W, M))
    n0 = len(b.p)
    b.p = np.concatenate([b.p, v - [0, 0.95, 0]])
    b.n = np.concatenate([b.n, n])
    b.J = np.concatenate([b.J, jo])
    b.W = np.concatenate([b.W, we])
    ink = np.concatenate([enc8(col), cd[:, None].astype(float)], 1)
    b.d = {
        **d,
        "p": b.p,
        "uv": np.concatenate([uv, np.zeros((len(v), 2))]),
        "ink": np.concatenate([d["ink"].astype(float), ink]),
        "layer": np.concatenate([d["layer"], np.full(len(v), d["layer"][0])]),
        "tri": np.concatenate([keep, tri + n0]),
    }
    print("heron", len(tri), "new triangles", (n1, n2, n3, n4, n5))
    return b


_b = {}


def bird(fine=False):
    if fine not in _b:
        _b[fine] = build(fine)
    return _b[fine]


def leeg(f, group=16):
    """take the records of the heron out of a clip, in place; the meshes stay in the file, unused"""
    import struct

    with open(f, "r+b") as w:
        assert w.read(4) == b"MSET"
        _, n = struct.unpack("<IQ", w.read(12))
        h = json.loads(w.read(n))
        at = 16 + n
        at += -at % 16
        fr = h["frames"]
        w.seek(at + fr["o"])
        T = np.frombuffer(w.read(8 * fr["n"]), "<u4").reshape(-1, 2).copy()
        a = at + fr["o"] + 8 * fr["n"]
        k = int(T[-1].sum())
        w.seek(a)
        r = np.frombuffer(w.read(112 * k), "<u4").reshape(-1, 28)
        L = [r[s : s + c] for s, c in T]
        L = [q[(q[:, 3] != group) | (q[:, 2] >= 8)] for q in L]
        out = k - sum(map(len, L))
        T[:, 1] = [len(q) for q in L]
        T[:, 0] = np.r_[
            0, np.cumsum(T[:-1, 1])
        ]  # no gaps: the loader reads as many records as the counts add up to
        w.seek(at + fr["o"])
        w.write(T.tobytes())
        w.write(np.concatenate(L).tobytes())
        return out


FINE = {"s05", "foto1"}


def bake(name):
    """the heron of a shot in a clip of its own"""
    import clips as K
    from clip import Clip

    if name[:4] == "foto":
        import stills
    s = K.SH[name]
    n = s["n"]
    ck = s["clock"]
    for a in range(0, n, 30):  # a clip counts its own frames from 0
        e = min(n, a + 30)
        C = Clip(e - a)
        K.put_beast(
            C,
            bird(name in FINE),
            [(ck(i, n), ck(i + 0.5, n)) for i in range(a, e)],
            s["heron"],
            lambda t: (K.Ry(K.yaw_of(-K.LEFT)), K.HER),
        )
        f = f"{K.ROOT}clips/vol/reiger-{name}-{a:03d}.mset"
        C.save(f + ".t")
        os.replace(f + ".t", f)


if __name__ == "__main__":
    import glob
    from clips import ROOT

    for q in sys.argv[1:]:
        bake(q)
        for f in sorted(glob.glob(f"{ROOT}clips/vol/{q}-[0-9]*.mset")):
            print(os.path.basename(f), "records out", leeg(f))
