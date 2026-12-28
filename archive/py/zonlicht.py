"""zonlicht.py: orthographic shadow map of the static stage along the real sun; lit(points) -> 0..1. Run it for a map from above."""

import sys
from anim import *

RES = 6000
SPAN = 300.0  # metres across
U = np.cross(SUN, UP)
U /= np.linalg.norm(U)
V_ = np.cross(U, SUN)
C = W0 + np.array([0, 8, 0])


def proj(p):
    q = p - C
    return np.stack(
        [(q @ U) / SPAN * RES + RES / 2, (q @ V_) / SPAN * RES + RES / 2, 1 / (2000 - (q @ SUN))], 1
    )  # bigger = nearer to the sun


@nb.njit(cache=True)
def _dep(P, T_, Z, W, H):
    for k in range(len(T_)):
        a, b, c = P[T_[k, 0]], P[T_[k, 1]], P[T_[k, 2]]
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
                if u < 0 or v < 0 or w < 0:
                    continue
                z = u * a[2] + v * b[2] + w * c[2]
                if z > Z[y, x]:
                    Z[y, x] = z


_Z = {}


def smap(skip=None, key="all"):
    if key not in _Z:
        V, T_, _ = stage()
        keep = np.ones(len(T_), bool) if skip is None else ~skip(V[T_[:, 0]])
        Z = np.zeros((RES, RES), "f8")
        _dep(proj(V), T_[keep], Z, RES, RES)
        _Z[key] = Z
    return _Z[key]


def lit(p, Z=None, bias=0.35):
    Z = smap() if Z is None else Z
    q = proj(np.asarray(p, float))
    x = q[:, 0].astype(int)
    y = q[:, 1].astype(int)
    ok = (x > 1) & (x < RES - 2) & (y > 1) & (y < RES - 2)
    o = np.ones(len(q))
    d = 2000 - 1 / q[:, 2]  # along the sun
    s = np.zeros(ok.sum())
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            z = Z[y[ok] + j, x[ok] + i]
            dz = np.where(z > 0, 2000 - 1 / np.maximum(z, 1e-9), -1e9)
            s += dz < d[ok] + bias
    o[ok] = s / 9
    return o


if __name__ == "__main__":
    n0, n1, t0, t1 = -80, 34, -85, 45
    st = 0.25
    A, B = np.meshgrid(np.arange(n0, n1, st), np.arange(t0, t1, st))
    L = []
    for y, nm in ((0.02, "ground and water"), (0.9, "at 1 m")):
        Y = np.where(A > 0, WATER + 0.02, ROAD + y)
        p = W0 + A.reshape(-1, 1) * N + B.reshape(-1, 1) * T + Y.reshape(-1, 1) * UP
        l = lit(p).reshape(A.shape)
        im = np.where((A > 0)[..., None], np.array([90, 70, 40]), np.array([70, 80, 90])) * (
            0.35 + 1.5 * l[..., None]
        )
        im = np.clip(im, 0, 255).astype("u1")[::-1].copy()
        px = lambda n, t: (int((n - n0) / st), int((t1 - t) / st))
        for q in np.arange(0, 4.3, 0.1):
            pp = (
                C1.carpose(q)[1]
                if "C1" in globals()
                else Crash("lang").carpose(q)[1]
                if q == 0
                else None
            )
        L.append(cv2.putText(im, nm, (8, 20), 0, 0.6, (255, 255, 255), 1))
    import shots

    for im in L:
        for q in np.arange(-1, 4.3, 0.1):
            d = shots.C0.carpose(q)[1] - W0
            cv2.circle(im, px(d @ N, d @ T), 2, (60, 60, 255), -1)
        d = shots.HER - W0
        cv2.circle(im, px(d @ N, d @ T), 4, (255, 255, 255), 2)
        cv2.line(im, px(0, t0), px(0, t1), (0, 200, 0), 1)
        for m in range(-80, 40, 10):
            cv2.putText(im, str(m), px(m, t0 + 1), 0, 0.35, (255, 255, 255), 1)
        for m in range(-80, 50, 10):
            cv2.putText(im, str(m), px(n0, m), 0, 0.35, (255, 255, 255), 1)
    cv2.imwrite(ROOT + "views/zonlicht.jpg", np.hstack(L), [1, 92])
    print(
        {
            q: lit(np.array([p])).round(2)
            for q, p in dict(
                heron=shots.HER + UP * 0.5,
                rail=w(0, 0.5, 0),
                splash=w(9, -1.0, 8),
                roof=w(12.7, -1.6, 11.7),
                tower=np.array([-440, 50, -287.5]),
            ).items()
        }
    )
