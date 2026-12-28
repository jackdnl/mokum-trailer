"""plons.py run=<name> [t0=4.04 track=lang] [solver args...]: start state of the car from the crash track, run the water, or view it.
view=<name> frames=0,10,20 : contact sheet of a run. Sim axes: x = N, y up, z = -T, origin E0."""

import sys
import os, struct, subprocess, numpy as np
from crash import *

M = np.stack([N, UP, -T])  # local -> sim


def start(track, t0, out):
    tr = Track(track)
    c = tr.ix["car"]
    p, q = tr.at(c, t0)
    f = t0 / tr.dt
    i = int(f)
    u = f - i
    v = tr.v[i, c] * (1 - u) + tr.v[i + 1, c] * u
    w = tr.w[i, c] * (1 - u) + tr.w[i + 1, c] * u
    X = M @ (p - E0)
    R = M @ qmat(q)
    Q = qfrom(R)
    open(out, "w").write(
        " ".join("%.9g" % x for x in [*X, *Q, *(M @ v), *(M @ w), 1350, 2050, 2300, 520]) + "\n"
    )
    return X, R, M @ v


class Water:
    def __init__(s, f):
        b = open(f, "rb").read()
        mg, nv, nt, na, nf, _ = struct.unpack("<6i", b[:24])
        c = np.frombuffer(b, "<f8", 14, 24)
        o = 24 + 112
        s.t, s.X, s.q, s.V, s.W = c[0], c[1:4], c[4:8], c[8:11], c[11:14]
        V_ = np.frombuffer(b, "<f4", nv * 10, o).reshape(-1, 10)
        o += nv * 40
        s.p, s.n, s.v, s.foam = V_[:, :3], V_[:, 3:6], V_[:, 6:9], V_[:, 9]
        s.tri = np.frombuffer(b, "<u4", nt * 3, o).reshape(-1, 3)
        o += nt * 12
        s.spray = np.frombuffer(b, "<f4", na * 7, o).reshape(-1, 7)
        o += na * 28
        s.bub = np.frombuffer(b, "<f4", nf * 4, o).reshape(-1, 4)


def dots(im, z, P, eye, aim, fov, W, H, rgb, a=0.5):
    """additive dots with a depth test; z buffer from ras is optional"""
    f = aim - eye
    f = f / np.linalg.norm(f)
    r = np.cross(f, [0, 1.0, 0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    d = P - eye
    Z = d @ f
    k = 0.5 * H / np.tan(np.radians(fov) / 2)
    x = (W / 2 + k * (d @ r) / Z).astype(int)
    y = (H / 2 - k * (d @ u) / Z).astype(int)
    ok = (Z > 0.1) & (x >= 0) & (x < W) & (y >= 0) & (y < H)
    cnt = np.zeros((H, W), np.float32)
    np.add.at(cnt, (y[ok], x[ok]), 1)
    w = 1 - np.exp(-a * cnt)[..., None]
    return im * (1 - w) + np.array(rgb[::-1]) * 255 * w


def view(name, frames, out, views=None, W=640, H=360):
    import ras, cv2, klap

    car = klap.carmesh()
    ims = []
    q = lambda *a: (np.array(a, float), np.array([[0, 1, 2], [0, 2, 3]]))
    for fr in frames:
        w = Water(f"{ROOT}sim/{name}/w{fr:04d}.bin")
        R = qmat(w.q)
        ms = [((v - CG) @ R.T + w.X, t, c) for v, t, c in car]
        fo = np.clip(w.foam * 0.02, 0, 1)[w.tri].mean(1)
        col = np.array([0.10, 0.20, 0.21]) * (1 - fo[:, None]) + fo[:, None] * 0.9
        ms += [
            (
                w.p,
                w.tri[(fo >= a) & (fo < b)],
                tuple(np.array([0.10, 0.20, 0.21]) * (1 - m) + 0.92 * m),
            )
            for a, b, m in (
                (-1, 0.1, 0),
                (0.1, 0.3, 0.2),
                (0.3, 0.55, 0.42),
                (0.55, 0.8, 0.67),
                (0.8, 2, 0.9),
            )
        ]
        for z in np.arange(-18, 4, 2.0):
            ms.append(
                (
                    *q([0, BED, z], [0, STRIP, z], [0, STRIP, z + 2], [0, BED, z + 2]),
                    (0.45, 0.25, 0.2),
                )
            )
            ms.append(
                (
                    *q([-3, STRIP, z], [-3, STRIP, z + 2], [0, STRIP, z + 2], [0, STRIP, z]),
                    (0.55, 0.53, 0.5),
                )
            )
        ims.append(
            np.hstack(
                [
                    cv2.putText(
                        np.clip(
                            dots(
                                ras.draw(
                                    ms, np.array(e, float), np.array(a, float), f, W, H
                                ).astype(np.float32),
                                None,
                                w.spray[:, :3],
                                np.array(e, float),
                                np.array(a, float),
                                f,
                                W,
                                H,
                                (1, 1, 1),
                                0.35,
                            ),
                            0,
                            255,
                        ).astype(np.uint8),
                        "%.3f" % w.t,
                        (6, 18),
                        0,
                        0.5,
                        (255, 255, 255),
                        1,
                    )
                    for e, a, f in (
                        views
                        or [
                            ((4.5, -1.2, 1.5), (8.5, -1.5, -7), 60),
                            ((22, 1.5, -16), (8.5, -1.2, -7), 48),
                        ]
                    )
                ]
            )
        )
    cv2.imwrite(out, np.vstack(ims), [1, 88])


if __name__ == "__main__":
    a = dict(x.split("=", 1) for x in sys.argv[1:])
    if "run" in a:
        n = a.pop("run")
        d = f"{ROOT}sim/{n}"
        os.makedirs(d, exist_ok=True)
        print(start(a.pop("track", "lang"), float(a.pop("t0", "4.04")), d + "/car.txt"))
        subprocess.run(
            [
                ROOT + "sim/plons",
                f"hull={ROOT}sim/romp.sdf",
                f"car={d}/car.txt",
                f"dir={d}",
                *[f"{k}={v}" for k, v in a.items()],
            ],
            check=True,
            env={
                **os.environ,
                "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "6"),
                "OMP_PROC_BIND": "false",
                "OMP_WAIT_POLICY": "passive",
            },
        )
    if "view" in a:
        view(
            a["view"],
            [int(x) for x in a["frames"].split(",")],
            a.get("out", f"{ROOT}out/{a['view']}.jpg"),
        )
