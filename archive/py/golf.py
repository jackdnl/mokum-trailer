"""golf.py: rings on calm water after small knocks, exact linear waves (gravity + surface tension), and patches of moving water."""

import sys
from clip import *
import watervlak
from scipy.special import j0

TAU = np.arange(0, 9.01, 1 / 48)
RR = np.arange(0, 13, 0.006)
_K = {}


def kernel(a):
    """height (time, radius) after a unit knock of radius a metres"""
    if a not in _K:
        k = np.linspace(0.4, min(4.2 / a, 420), 1400)
        dk = k[1] - k[0]
        w = np.sqrt(9.81 * k + 7.2e-5 * k**3)
        S = np.exp(-((k * a) ** 2) / 2) * k * k / w / (2 * np.pi) * dk
        J = j0(np.outer(RR, k)).astype("f4")
        Tt = (
            np.sin(np.outer(TAU, w)) * np.exp(-np.outer(TAU, 2 * 2.2e-5 * k * k + 0.05)) * S
        ).astype("f4")
        h = Tt @ J.T
        _K[a] = h / np.abs(h[4:]).max()
    return _K[a]


def rings(X, Y, t, ev):
    """ev: [(time, x, y, radius, height)] -> height and slopes"""
    H = np.zeros_like(X)
    GX = np.zeros_like(X)
    GY = np.zeros_like(X)
    for t0, x, y, a, h in ev:
        u = (t - t0) * 48
        if u <= 0 or u >= len(TAU) - 1.01:
            continue
        K = kernel(a)
        i = int(u)
        f = u - i
        p = (K[i] * (1 - f) + K[i + 1] * f) * h
        d = np.gradient(p, RR)
        dx, dy = X - x, Y - y
        r = np.hypot(dx, dy)
        H += np.interp(r, RR, p, right=0)
        g = np.interp(r, RR, d, right=0) / np.maximum(r, 1e-4)
        GX += g * dx
        GY += g * dy
    return H, GX, GY


SEA = dict(a=[0.010, 0.013, 0.009], r=0.0, bior=1.333)


def patch(C, tt, clock, rect, ev, mat, cell=0.03, group=1, slab=0.0, edge=2.2, skip=None):
    """a rectangle (n0,n1,t0,t1) of water with rings; clock(car or shot time)->seconds; slab: closed volume this deep"""
    n0, n1, t0, t1 = rect
    a = np.linspace(n0, n1, int((n1 - n0) / cell) + 1)
    b = np.linspace(t0, t1, int((t1 - t0) / cell) + 1)
    A, B = np.meshgrid(a, b, indexing="ij")
    i = np.arange(A.size).reshape(A.shape)
    tr = np.stack(
        [i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, :-1], i[1:, 1:], i[:-1, 1:]], -1
    ).reshape(-1, 3)
    uv = np.stack([A / 6.0, B / 6.0], -1).reshape(-1, 2)
    e = np.minimum(np.minimum(A - n0, n1 - A), np.minimum(B - t0, t1 - B))
    fade = np.clip(e / 0.6, 0, 1)
    fade = fade * fade * (3 - 2 * fade)

    def at(q):
        H, gx, gy = rings(A, B, q, ev)
        H = H * fade
        P = (W0 + A[..., None] * N + B[..., None] * T + (WATER + H)[..., None] * UP).reshape(-1, 3)
        n = (UP - (gx * fade)[..., None] * N - (gy * fade)[..., None] * T).reshape(-1, 3)
        return P, n / np.linalg.norm(n, axis=1, keepdims=True)

    P, _ = at(-1)
    f = np.cross(P[tr[0, 1]] - P[tr[0, 0]], P[tr[0, 2]] - P[tr[0, 0]])
    tr = tr if f[1] > 0 else tr[:, ::-1]
    box = None
    if slab:
        box = bed(n0, n1, t0, t1, slab, edge)
    last = None
    for f, (t_a, t_b) in enumerate(tt):
        P, n = at(clock(t_a))
        Q, m = at(clock(t_b))
        still = np.abs(P - Q).max() < 1e-7
        if still and last is not None:
            me = last
        else:
            me = C.mesh(P, n, uv, tr, p2=None if still else Q, n2=None if still else m)
            last = me if still else None
        C.rec(f, me, mat(f) if callable(mat) else mat, (I3, np.zeros(3)), group=group)
    return box


def bed(n0, n1, t0, t1, slab, edge):
    """a dark bed that comes up to the surface at the edges: no visible border -> p,tri,normals"""
    c0 = 0.12
    a = np.linspace(n0, n1, int((n1 - n0) / c0) + 1)
    b = np.linspace(t0, t1, int((t1 - t0) / c0) + 1)
    A, B = np.meshgrid(a, b, indexing="ij")
    e = np.minimum(np.minimum(A - n0, n1 - A), np.minimum(B - t0, t1 - B))
    k = np.clip(e / edge, 0, 1)
    Y = -0.002 - slab * k * k * (3 - 2 * k)
    p = (W0 + A[..., None] * N + B[..., None] * T + (WATER + Y)[..., None] * UP).reshape(-1, 3)
    i = np.arange(A.size).reshape(A.shape)
    t = np.stack(
        [i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, :-1], i[1:, 1:], i[:-1, 1:]], -1
    ).reshape(-1, 3)
    g = np.cross(p[t[0, 1]] - p[t[0, 0]], p[t[0, 2]] - p[t[0, 0]])
    t = t if g[1] > 0 else t[:, ::-1]
    return p, t, mset.normals(p, t)


def ring(O_, I_):
    """flat water between two rectangles (n0,n1,t0,t1) -> p,n,uv,tri with the same ripple picture"""
    P = []
    Q = []
    for a, b, c, d in (
        (O_[0], I_[0], O_[2], O_[3]),
        (I_[1], O_[1], O_[2], O_[3]),
        (I_[0], I_[1], O_[2], I_[2]),
        (I_[0], I_[1], I_[3], O_[3]),
    ):
        k = len(P)
        P += [(a, c), (b, c), (b, d), (a, d)]
        Q += [(k, k + 1, k + 2), (k, k + 2, k + 3)]
    P = np.array(P)
    t = np.array(Q)
    p = W0 + P[:, :1] * N + P[:, 1:] * T + WATER * UP
    g = np.cross(p[t[0, 1]] - p[t[0, 0]], p[t[0, 2]] - p[t[0, 0]])
    return p, np.tile(UP, (len(p), 1)), P / 6.0, t if g[1] > 0 else t[:, ::-1]


def leaf_mesh(n=14, L=0.075, W=0.045, curl=0.30):
    """one curled leaf, z along the length -> p,uv,tri"""
    u = np.linspace(0, 1, n)
    v = np.linspace(-1, 1, 9)
    A, B = np.meshgrid(u, v, indexing="ij")
    x = B * W / 2
    z = (A - 0.5) * L
    y = curl * (x**2) * 18 + 0.10 * L * np.cos(A * np.pi * 2) * 0.3 + 0.004 * np.sin(A * 9 + B * 3)
    i = np.arange(A.size).reshape(A.shape)
    t = np.stack(
        [i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, :-1], i[1:, 1:], i[:-1, 1:]], -1
    ).reshape(-1, 3)
    return np.stack([x, y, z], -1).reshape(-1, 3), np.stack([(B + 1) / 2, A], -1).reshape(-1, 2), t


if __name__ == "__main__":
    import cv2

    x = np.linspace(-3, 3, 360)
    X, Y = np.meshgrid(x, x)
    ims = []
    for t in (0.15, 0.4, 0.8, 1.5, 2.5, 4.0):
        H, gx, gy = rings(X, Y, t, [(0, 0, 0, 0.03, 0.006)])
        ims.append(np.clip(128 + gx * 1800, 0, 255).astype("u1"))
        print(t, "h max mm", np.abs(H).max() * 1e3, "slope", np.abs(gx).max())
    cv2.imwrite(ROOT + "views/golf.jpg", np.vstack([np.hstack(ims[:3]), np.hstack(ims[3:])]))
