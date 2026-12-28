"""steen.py: bricks and stones as geometry. Every brick has its own size, tilt, height, worn edges and colour."""

import sys
import numpy as np, cv2
from mset import lin


def noise2(shape, cells, rng, oct=4, gain=0.5):
    """tileable value noise, -1..1"""
    out = np.zeros(shape, "f4")
    a = 1
    tot = 0
    for o in range(oct):
        c = (max(1, int(cells[0] * 2**o)), max(1, int(cells[1] * 2**o)))
        g = rng.uniform(-1, 1, c).astype("f4")
        g = np.pad(g, ((2, 3), (2, 3)), "wrap")
        sy, sx = shape[0] / c[0], shape[1] / c[1]
        y = (np.arange(shape[0]) + 0.5) / sy + 2 - 0.5
        x = (np.arange(shape[1]) + 0.5) / sx + 2 - 0.5
        out += a * cv2.remap(
            g,
            np.tile(x.astype("f4"), (shape[0], 1)),
            np.tile(y.astype("f4")[:, None], (1, shape[1])),
            cv2.INTER_CUBIC,
        )
        tot += a
        a *= gain
    return out / tot


def fbm(x, y, seed=0, oct=4, gain=0.5):
    """smooth noise at scattered points (value noise on a hashed lattice), about -1..1"""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    out = 0
    a = 1
    tot = 0

    def h(i, j, s):
        v = np.sin(i * 127.1 + j * 311.7 + s * 74.7) * 43758.5453
        return (v - np.floor(v)) * 2 - 1

    for o in range(oct):
        X, Y = x * 2**o + o * 17.3, y * 2**o - o * 9.1
        i, j = np.floor(X), np.floor(Y)
        u, v = X - i, Y - j
        u = u * u * (3 - 2 * u)
        v = v * v * (3 - 2 * v)
        s = seed + o * 13
        out = out + a * (
            (h(i, j, s) * (1 - u) + h(i + 1, j, s) * u) * (1 - v)
            + (h(i, j + 1, s) * (1 - u) + h(i + 1, j + 1, s) * u) * v
        )
        tot += a
        a *= gain
    return out / tot


def bricks(
    c,
    ax,
    ay,
    up,
    L,
    W,
    rng,
    depth=0.016,
    round_=0.0045,
    chip=0.0022,
    tilt=0.012,
    lift=0.0022,
    nu=3,
    nv=1,
    warp=0.0010,
):
    """c (n,3) centres of the top face, unit axes ax (length), ay (width), up; L,W arrays or numbers. -> p, uv(metres), tri, brick index"""
    n = len(c)
    L = np.broadcast_to(np.asarray(L, float), (n,))
    W = np.broadcast_to(np.asarray(W, float), (n,))

    # unit rows: skirt, rim, inner edge, interior.., inner edge, rim, skirt
    def row(S, k):
        r = round_
        q = np.linspace(-1, 1, k + 2)[1:-1] if k else np.zeros(0)
        h = S / 2
        return np.stack([-h, -h, -h + r] + [(h - r) * a for a in q] + [h - r, h, h], 1)

    U, V = row(L, nu), row(W, nv)
    mu, mv = U.shape[1], V.shape[1]
    z = lambda m: np.array([-depth, -round_ * 0.8, 0] + [0] * (m - 6) + [0, -round_ * 0.8, -depth])
    X = np.repeat(U[:, :, None], mv, 2)
    Y = np.repeat(V[:, None], mu, 1)
    Zz = np.minimum(z(mu)[:, None], z(mv)[None])
    Z = np.broadcast_to(Zz, X.shape).copy()
    edge = (Zz < 0) & (Zz > -depth * 0.9)
    corner = np.zeros((mu, mv), bool)
    corner[1, 1] = corner[1, -2] = corner[-2, 1] = corner[-2, -2] = 1
    r1 = rng.random(X.shape)
    ch = np.where(r1 > 0.80, rng.random(X.shape), 0) * chip * 2.2 + rng.random(X.shape) * chip * 0.6
    sx = (
        np.sign(X) * (np.arange(mu) <= 2)[None, :, None]
        + np.sign(X) * (np.arange(mu) >= mu - 3)[None, :, None]
    )
    sy = np.sign(Y) * ((np.arange(mv) <= 2) | (np.arange(mv) >= mv - 3))[None, None]
    k = (edge * 1.0 + corner * 1.6)[None]
    X = X - sx * ch * k
    Y = Y - sy * ch * k
    Z = (
        Z
        - ch * k * 0.7
        + (Zz > -1e-9)[None] * rng.normal(0, warp, X.shape)
        - (corner[None] * rng.random(X.shape) * 0.002)
    )
    t = rng.normal(0, tilt, (n, 2))
    Z = (
        Z
        + X * t[:, 0, None, None]
        + Y * t[:, 1, None, None]
        + rng.normal(0, lift, n)[:, None, None]
    )
    P = (
        c[:, None, None]
        + X[..., None] * ax[:, None, None]
        + Y[..., None] * ay[:, None, None]
        + Z[..., None] * up[:, None, None]
    )
    o = rng.random((n, 2)) * 8
    uv = np.stack([X + o[:, 0, None, None], Y + o[:, 1, None, None]], -1)
    i = np.arange(mu * mv).reshape(mu, mv)
    q = np.stack(
        [i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, :-1], i[1:, 1:], i[:-1, 1:]], -1
    ).reshape(-1, 3)
    hand = np.einsum("ij,ij->i", np.cross(ax, ay), up) > 0
    tri = (
        np.where(hand[:, None, None], q[None], q[None, :, ::-1])
        + (np.arange(n) * mu * mv)[:, None, None]
    ).reshape(-1, 3)
    return P.reshape(-1, 3), uv.reshape(-1, 2), tri, np.repeat(np.arange(n), mu * mv)


def vnormals(p, tri):
    n = np.zeros((len(p), 3))
    f = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])
    for k in range(3):
        for a in range(3):
            n[:, a] += np.bincount(tri[:, k], f[:, a], len(p))
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)


def herring(n0, n1, t0, t1, p=0.0545, k=4, rot=45.0):
    """herringbone of k:1 bricks at rot degrees: centres (m,2), angle of the long axis"""
    R = np.radians(rot)
    c, s = np.cos(R), np.sin(R)
    M = np.array([[c, -s], [s, c]])
    C = np.array([[a, b] for a in (n0, n1) for b in (t0, t1)]) @ M
    lo, hi = np.floor(C.min(0) / p).astype(int) - k, np.ceil(C.max(0) / p).astype(int) + k
    I, J = np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]), indexing="ij")
    m = (I - J) % (2 * k)
    h = m == 0
    v = m == 2 * k - 1  # first cell of a lying brick; lowest cell of a standing brick
    ch = np.stack([(I[h] + k / 2) * p, (J[h] + 0.5) * p], 1)
    cv = np.stack([(I[v] + 0.5) * p, (J[v] + k / 2) * p], 1)
    c_ = np.concatenate([ch, cv]) @ M.T
    a = np.r_[np.full(len(ch), R), np.full(len(cv), R + np.pi / 2)]
    ok = (c_[:, 0] > n0) & (c_[:, 0] < n1) & (c_[:, 1] > t0) & (c_[:, 1] < t1)
    return c_[ok], a[ok]


def klei(rng, S=1024):
    """fired clay close up, half a metre: BGR albedo multiplier, height"""
    a = noise2((S, S), (24, 24), rng, 5, 0.62)
    b = noise2((S, S), (150, 150), rng, 3, 0.6)
    pit = np.clip(noise2((S, S), (90, 90), rng, 2) - 0.42, 0, 1) * 3
    gr = rng.normal(0, 1, (S, S)).astype("f4")
    gr = cv2.GaussianBlur(gr, (0, 0), 0.9)
    gr /= gr.std()
    h = 0.35 * a + 0.25 * b + 0.10 * gr - 1.3 * np.clip(pit, 0, 0.6)
    l = 0.80 + 0.10 * a + 0.07 * b + 0.035 * gr - 0.25 * np.clip(pit, 0, 0.8)
    c = np.dstack([l * (1 - 0.02 * b), l, l * (1 + 0.03 * a)])
    return np.clip(c, 0, 1), h


def nrm(h, k):
    gx = -(np.roll(h, -1, 1) - np.roll(h, 1, 1)) * k
    gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * k
    g = np.sqrt(1 + gx * gx + gy * gy)
    return gx / g, gy / g
