"""meet.py: where things stand in a frame. pr(cam,point,aspect) -> (x 0..1, y 0..1, depth); sun(cam,aspect)"""

import sys
from shots import *


def pr(c, p, A=16 / 9):
    e, a = np.asarray(c["e"], float), np.asarray(c["a"], float)
    f = (a - e) / np.linalg.norm(a - e)
    r = np.cross(f, UP)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    h = np.tan(np.radians(c["fov"] / 2))
    q = np.asarray(p, float) - e
    z = q @ f
    return 0.5 + 0.5 * (q @ r) / (z * h * A), 0.5 - 0.5 * (q @ u) / (z * h), z


def sun(c, A=16 / 9):
    return pr(c, np.asarray(c["e"], float) + SUN * 1000, A)[:2]


def box(c, crash, t, A=16 / 9):
    """the car in the frame: left, right, top, bottom, headlights"""
    R, p = crash.carpose(t)
    P = np.array(
        [
            pr(c, R @ np.array([x, y, z]) + p, A)
            for x in (-0.88, 0.88)
            for y in (0.15, 0.62, 1.05)
            for z in (-2.35, 2.35)
        ]
        + [pr(c, R @ np.array([x, 1.42, z]) + p, A) for x in (-0.62, 0.62) for z in (-1.6, 0.35)]
    )
    L = [pr(c, R @ np.array([x, 0.622, 2.14]) + p, A)[:2] for x in (-0.555, 0.555)]
    return P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max(), L


if __name__ == "__main__":
    n = sys.argv[1]
    s = SH[n]
    A = s.get("aspect", 16 / 9)
    for i in (
        [int(x) for x in sys.argv[2].split(",")]
        if len(sys.argv) > 2
        else range(0, s["n"], max(1, s["n"] // 8))
    ):
        t, c = state(n, i)
        b = box(c, C0, t, A)
        print(
            i,
            "t %.3f" % t,
            "sun %.2f %.2f" % sun(c, A),
            "car x %.2f..%.2f y %.2f..%.2f" % b[:4],
            "lamps",
            " ".join("%.2f,%.2f" % q for q in b[4]),
        )
