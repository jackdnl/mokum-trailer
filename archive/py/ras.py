"""ras.py: small numba z-buffer rasteriser for quick looks at meshes and simulations"""

import numpy as np, numba as nb


@nb.njit(cache=True)
def _tri(P, T, C, Z, I, W, H):
    for k in range(len(T)):
        a, b, c = P[T[k, 0]], P[T[k, 1]], P[T[k, 2]]
        if a[2] <= 0.02 or b[2] <= 0.02 or c[2] <= 0.02:
            continue
        x0 = max(0, int(np.floor(min(a[0], b[0], c[0]))))
        x1 = min(W - 1, int(np.ceil(max(a[0], b[0], c[0]))))
        y0 = max(0, int(np.floor(min(a[1], b[1], c[1]))))
        y1 = min(H - 1, int(np.ceil(max(a[1], b[1], c[1]))))
        if x0 > x1 or y0 > y1:
            continue
        d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(d) < 1e-12:
            continue
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                u = ((b[1] - c[1]) * (x + 0.5 - c[0]) + (c[0] - b[0]) * (y + 0.5 - c[1])) / d
                v = ((c[1] - a[1]) * (x + 0.5 - c[0]) + (a[0] - c[0]) * (y + 0.5 - c[1])) / d
                w = 1 - u - v
                if u < -1e-6 or v < -1e-6 or w < -1e-6:
                    continue
                z = u / a[2] + v / b[2] + w / c[2]
                if z > Z[y, x]:
                    Z[y, x] = z
                    I[y, x] = C[k]


def camera(eye, aim, fov, W, H):
    eye = np.asarray(eye, float)
    f = np.asarray(aim, float) - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 1, 0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    k = H / 2 / np.tan(np.radians(fov) / 2)

    def proj(p):
        q = np.asarray(p, float) - eye
        z = q @ f
        zz = np.where(np.abs(z) < 1e-6, 1e-6, z)
        return np.stack([W / 2 + q @ r / zz * k, H / 2 - q @ u / zz * k, z], 1)

    return proj


def draw(meshes, eye, aim, fov=35, W=960, H=540, light=(0.4, 0.8, 0.45), bg=(60, 56, 52), ss=1):
    """meshes: list of (p,tri,rgb 0..1) -> BGR u8"""
    W2, H2 = W * ss, H * ss
    pr = camera(eye, aim, fov, W2, H2)
    Z = np.zeros((H2, W2))
    I = np.full((H2, W2), -1, "i8")
    cols = []
    o = 0
    L = np.asarray(light, float)
    L /= np.linalg.norm(L)
    for p, t, c in meshes:
        t = np.asarray(t).reshape(-1, 3)
        if not len(t):
            continue
        p = np.asarray(p, float)
        n = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        s = 0.35 + 0.65 * np.abs(n @ L)
        col = np.asarray(c, float)
        col = col[None] if col.ndim == 1 else col
        cols.append(np.clip(col * s[:, None], 0, 1))
        _tri(pr(p), t.astype("i8"), np.arange(o, o + len(t)), Z, I, W2, H2)
        o += len(t)
    C = np.vstack(cols + [np.zeros((1, 3))])
    im = C[I]
    im[I < 0] = np.array(bg)[::-1] / 255.0
    im = (im[..., ::-1] * 255).astype("u1")
    if ss > 1:
        import cv2

        im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
    return im
