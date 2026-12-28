"""hoogte.py: ground height sampler from the game's ground tiles (vertical rays by grid of triangles)"""

from film_paths import ROOT as _root
import sys
from stad import *


class Ground:
    def __init__(s, x0, z0, x1, z1, cell=0.1, folders=("grond",)):
        s.x0, s.z0, s.cell = x0, z0, cell
        s.w = int((x1 - x0) / cell)
        s.h = int((z1 - z0) / cell)
        s.y = np.full((s.h, s.w), np.nan, "f4")
        s.l = np.full((s.h, s.w), -1, "i2")
        for f in folders:
            for i, j, t in tiles(f, x0, z0, x1, z1):
                p = t["p"]
                T = t["tri"]
                q = p[T]
                n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
                nl = np.linalg.norm(n, axis=1)
                up = np.abs(n[:, 1]) > 0.5 * np.maximum(nl, 1e-9)
                T = T[up]
                q = q[up]
                lay = t["layer"][T[:, 0]]
                a = np.floor((q[:, :, 0].min(1) - x0) / cell).astype(int)
                b = np.ceil((q[:, :, 0].max(1) - x0) / cell).astype(int)
                c = np.floor((q[:, :, 2].min(1) - z0) / cell).astype(int)
                d = np.ceil((q[:, :, 2].max(1) - z0) / cell).astype(int)
                for k in np.nonzero((b >= 0) & (a < s.w) & (d >= 0) & (c < s.h))[0]:
                    A, B, C = q[k]
                    xs = np.arange(max(a[k], 0), min(b[k] + 1, s.w))
                    zs = np.arange(max(c[k], 0), min(d[k] + 1, s.h))
                    if not len(xs) or not len(zs):
                        continue
                    X, Z = np.meshgrid(x0 + (xs + 0.5) * cell, z0 + (zs + 0.5) * cell)
                    D = (B[2] - C[2]) * (A[0] - C[0]) + (C[0] - B[0]) * (A[2] - C[2])
                    if abs(D) < 1e-9:
                        continue
                    u = ((B[2] - C[2]) * (X - C[0]) + (C[0] - B[0]) * (Z - C[2])) / D
                    v = ((C[2] - A[2]) * (X - C[0]) + (A[0] - C[0]) * (Z - C[2])) / D
                    w = 1 - u - v
                    m = (u >= -1e-4) & (v >= -1e-4) & (w >= -1e-4)
                    if not m.any():
                        continue
                    Y = u * A[1] + v * B[1] + w * C[1]
                    S = s.y[zs[0] : zs[-1] + 1, xs[0] : xs[-1] + 1]
                    L = s.l[zs[0] : zs[-1] + 1, xs[0] : xs[-1] + 1]
                    g = m & (~(S >= Y))
                    S[g] = Y[g]
                    L[g] = lay[k]

    def at(s, x, z):
        i = np.clip(((np.asarray(x) - s.x0) / s.cell).astype(int), 0, s.w - 1)
        j = np.clip(((np.asarray(z) - s.z0) / s.cell).astype(int), 0, s.h - 1)
        return s.y[j, i]


if __name__ == "__main__":
    import cv2

    G = Ground(-440, -560, -330, -470)
    np.savez_compressed(_root + "sets/hoogte.npz", y=G.y, l=G.l, x0=G.x0, z0=G.z0, cell=G.cell)
    y = G.y
    im = np.nan_to_num((y + 1.5) / 3.2, nan=0)
    v = cv2.applyColorMap((np.clip(im, 0, 1) * 255).astype("u1"), cv2.COLORMAP_TURBO)
    v[np.isnan(y)] = 20
    for x in range(-440, -329, 10):
        cv2.putText(v, str(x), (int((x + 440) * 10) + 2, 12), 0, 0.4, (255, 255, 255), 1)
        cv2.line(v, (int((x + 440) * 10), 0), (int((x + 440) * 10), v.shape[0]), (90, 90, 90), 1)
    for z in range(-560, -469, 10):
        cv2.putText(v, str(z), (2, int((z + 560) * 10) - 2), 0, 0.4, (255, 255, 255), 1)
        cv2.line(v, (0, int((z + 560) * 10)), (v.shape[1], int((z + 560) * 10)), (90, 90, 90), 1)
    cv2.imwrite(_root + "views/hoogte.png", v)
    s = np.arange(0, 75, 2.5)
    dx, dz = np.array([0.9655, -0.26])
    print("along path from (-425,-505):")
    print(
        [
            (
                round(-425 + dx * q, 1),
                round(-505 + dz * q, 1),
                None
                if np.isnan(G.at(-425 + dx * q, -505 + dz * q))
                else round(float(G.at(-425 + dx * q, -505 + dz * q)), 2),
            )
            for q in s
        ]
    )
