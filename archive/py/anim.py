"""anim.py: fast raster previews of takes (no light transport, only sun, sky and the real sky picture behind) -> mp4 or sheet"""

import sys
from film import *
import lees, ras, cv2, numba as nb

SK = None


def sky():
    global SK
    if SK is None:
        SK = cv2.resize(
            cv2.imread(ROOT + "sets/lucht.hdr", cv2.IMREAD_UNCHANGED),
            (1024, 512),
            interpolation=cv2.INTER_AREA,
        )[..., ::-1]
    return SK


def shade(V, T_, C):
    n = np.cross(V[T_[:, 1]] - V[T_[:, 0]], V[T_[:, 2]] - V[T_[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    s = np.abs(n @ SUN)
    u = 0.6 + 0.4 * np.abs(n[:, 1])
    return C * (
        0.55 * u[:, None] * np.array([0.9, 1.0, 1.12]) + s[:, None] * np.array([1.5, 1.05, 0.65])
    )


def stage(files=("held", "stad", "spul", "west", "westspul", "water", "verte")):
    f = ROOT + "cache/anim-" + "-".join(files) + ".npz"
    if os.path.exists(f) and all(
        not os.path.exists(f"{ROOT}sets/lo/{q}.mset")
        or os.path.getmtime(f) > os.path.getmtime(f"{ROOT}sets/lo/{q}.mset")
        for q in files
    ):
        d = np.load(f)
        return d["V"].astype(float), d["T"].astype("i8"), d["C"]
    L = []
    for q in files:
        if q in ("held", "water"):
            continue
        v, t, c = lees.merge(lees.M(f"{ROOT}sets/lo/{q}.mset").static())
        L.append((v, t, shade(v, t, c)))
        print(q, len(t))

    def grid(a0, a1, b0, b1, st, g, col):
        A, B = np.meshgrid(
            np.arange(a0, a1 + st / 2, st), np.arange(b0, b1 + st / 2, st), indexing="ij"
        )
        v = g(A, B).reshape(-1, 3)
        i = np.arange(A.size).reshape(A.shape)
        t = np.stack(
            [i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, :-1], i[1:, 1:], i[:-1, 1:]], -1
        ).reshape(-1, 3)
        r = np.random.default_rng(1).uniform(0.85, 1.15, (len(t) // 2, 1)).repeat(2, 0)
        L.append((v, t, shade(v, t, np.tile(np.array(col), (len(t), 1)) * r)))

    W_ = lambda n, y, t: (
        W0 + n[..., None] * N + t[..., None] * T + (np.zeros_like(n) + y)[..., None] * UP
    )
    grid(-9.6, -1.62, -13.2, 8.2, 0.25, lambda n, t: W_(n, ROAD, t), (0.09, 0.07, 0.065))
    grid(-1.62, 0.04, -17.6, 18, 0.25, lambda n, t: W_(n, STRIP, t), (0.16, 0.15, 0.14))
    grid(-3, -0.02, -17.6, 18, 0.25, lambda y, t: W_(0 * y, y, t), (0.09, 0.05, 0.04))
    grid(0.1, 45, -60, 60, 0.7, lambda n, t: W_(n, WATER, t), (0.035, 0.05, 0.055))
    V, T_, C = lees.merge(L)
    np.savez(f, V=V.astype("f4"), T=T_.astype("i4"), C=C.astype("f4"))
    return V, T_, C.astype("f4")


@nb.njit(cache=True)
def _keep(P, T_, W, H, small, out):
    """mark triangles that touch the picture and are not far below a pixel (tiny ones: keep a share, by area)"""
    for k in range(len(T_)):
        if out[k]:
            continue
        a, b, c = P[T_[k, 0]], P[T_[k, 1]], P[T_[k, 2]]
        if a[2] <= 0.02 or b[2] <= 0.02 or c[2] <= 0.02:
            continue
        x0 = min(a[0], b[0], c[0])
        x1 = max(a[0], b[0], c[0])
        y0 = min(a[1], b[1], c[1])
        y1 = max(a[1], b[1], c[1])
        if x1 < -40 or x0 > W + 40 or y1 < -40 or y0 > H + 40:
            continue
        s = max(x1 - x0, y1 - y0)
        if s < small and ((k * 2654435761) & 1023) > 1024 * (s / small) ** 2:
            continue
        out[k] = True


def cull(st, cams, W, H, small=1.2):
    V, T_, C = st
    m = np.zeros(len(T_), bool)
    for c in cams:
        _keep(ras.camera(c["e"], c["a"], c["fov"], W, H)(V), T_, W, H, small, m)
    t = T_[m]
    u, i = np.unique(t, return_inverse=True)
    return V[u], i.reshape(-1, 3).astype("i8"), C[m]


def still(st, cam, W, H):
    """depth and index of the static stage for one camera"""
    pr = ras.camera(np.asarray(cam["e"], float), np.asarray(cam["a"], float), cam["fov"], W, H)
    Z = np.zeros((H, W))
    I = np.full((H, W), -1, "i8")
    ras._tri(pr(st[0]), st[1], np.arange(len(st[1])), Z, I, W, H)
    return Z, I


def shoot(st, dyn, cam, W=640, H=360, drops=None, base=None):
    """st: static stage, dyn: list of (V,T,C) already placed; base: still() of the same camera"""
    e, a, fov = np.asarray(cam["e"], float), np.asarray(cam["a"], float), cam["fov"]
    pr = ras.camera(e, a, fov, W, H)
    V, T_, C = st
    Z, I = (q.copy() for q in base) if base is not None else still(st, cam, W, H)
    cols = [C]
    o = len(T_)
    if dyn:
        v, t, c = lees.merge(dyn)
        ras._tri(pr(v), t.astype("i8"), np.arange(o, o + len(t)), Z, I, W, H)
        cols.append(shade(v, t, c).astype("f4"))
    C = np.concatenate(cols)
    f = a - e
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 1, 0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    k = H / 2 / np.tan(np.radians(fov) / 2)
    Y, X = np.mgrid[0:H, 0:W]
    d = f + ((X + 0.5 - W / 2) / k)[..., None] * r + ((H / 2 - Y - 0.5) / k)[..., None] * u
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    S = sky()
    ui = ((0.5 + np.arctan2(d[..., 0], d[..., 2]) / (2 * np.pi)) * 1024).astype(int) % 1024
    vi = np.clip((np.arccos(np.clip(d[..., 1], -1, 1)) / np.pi * 512).astype(int), 0, 511)
    im = np.where((I >= 0)[..., None], C[np.maximum(I, 0)], S[vi, ui])
    g = d @ SUN
    im = im + np.where((I < 0) & (g > 0.99996), 40.0, 0.0)[..., None]
    if drops is not None and len(drops):
        q = pr(drops)
        ok = (q[:, 2] > 0.1) & (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
        x, y, z = q[ok].T
        x = x.astype(int)
        y = y.astype(int)
        m = 1 / z > Z[y, x]
        cnt = np.zeros((H, W))
        np.add.at(cnt, (y[m], x[m]), 1.0)
        im = im + (1 - np.exp(-cnt * 0.5))[..., None] * 0.8
    im = im * cam.get("ex", 2.4) * 0.62
    im = im * (2.51 * im + 0.03) / (im * (2.43 * im + 0.59) + 0.14)
    im = (np.clip(im, 0, 1)[..., ::-1] ** (1 / 2.2) * 255).astype("u1")
    if cam.get("roll"):
        im = cv2.warpAffine(
            im, cv2.getRotationMatrix2D((W / 2, H / 2), np.degrees(cam["roll"]), 1.0), (W, H)
        )
    return im


def movie(frames, out, fps=24):
    h, w = frames[0].shape[:2]
    p = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            out,
        ],
        stdin=subprocess.PIPE,
    )
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    p.wait()


def sheet(fr, out, cols=4, lab=None):
    v = [
        cv2.putText(
            f.copy(), str(i if lab is None else lab[i]), (6, 18), 0, 0.5, (255, 255, 255), 1
        )
        for i, f in enumerate(fr)
    ]
    while len(v) % cols:
        v.append(np.zeros_like(v[0]))
    cv2.imwrite(
        out, np.vstack([np.hstack(v[i : i + cols]) for i in range(0, len(v), cols)]), [1, 90]
    )


class Quick:
    """crash objects for the raster view without writing a clip"""

    def __init__(s, crash):
        s.c = crash
        S = deuk.shell()
        col = dict(
            paint=(0.33, 0.015, 0.018),
            glass=(0.10, 0.13, 0.15),
            amber=(1, 0.25, 0.01),
            red=(0.5, 0.01, 0.01),
            white=(0.8, 0.8, 0.8),
            lens=(0.8, 0.8, 0.85),
            chrome=(0.6, 0.6, 0.6),
        )
        s.B = []
        st = [0, 3.3, 3.36, 3.6, 4.35]
        D = dict(zip(st, deuk.dent(st, name="anim")))
        s.D = {
            t: [
                (d[0], q[4], np.tile(np.array(col.get(q[1], (0.02, 0.02, 0.022))), (len(q[4]), 1)))
                for d, q in zip(D[t], S)
                if q[0] != 13 and q[1] not in ("cloth", "trim", "under", "glass")
            ]
            for t in st
        }
        _, W = volvo.parts()
        s.W = [
            [
                (
                    p,
                    t,
                    np.tile(
                        np.array((0.02, 0.02, 0.02) if f == "rubber" else (0.45, 0.45, 0.45)),
                        (len(t), 1),
                    ),
                )
                for f, p, n, t in W[j]
            ]
            for j in range(4)
        ]
        s.K = Clip(1)
        s.bk = []
        import kits

        for b in range(10):
            nm, c = BIKES[b]
            d, h, bb, base = kits.kit_(nm, min(1, len(kits.kit_(nm)[1]["lods"]) - 1))
            pc = lin(kits.rgb(c))
            part = d["part"][d["tri"][:, 0]]
            for suf, m, off in (
                ("", ~np.isin(part, (1, 3)), (0, 0.58, 0.05)),
                ("F", part == 1, (0, 0.36, -0.58)),
                ("R", part == 3, (0, 0.36, 0.58)),
            ):
                t = d["tri"][m]
                s.bk.append(
                    (
                        crash.tr.ix.get(f"fiets{b}{suf}"),
                        np.array(off),
                        d["p"].astype(float),
                        t,
                        np.tile(pc * 0.6 + 0.02, (len(t), 1)),
                    )
                )
        p, _, t = lathe(
            [
                (0, 0.545),
                (0.034, 0.52),
                (0.030, 0.47),
                (0.027, 0.38),
                (0.027, -0.36),
                (0.04, -0.45),
                (0.08, -0.5),
            ],
            8,
        )
        s.post = (p, t, np.tile([0.03, 0.06, 0.04], (len(t), 1)))

    def at(s, t, wheels=True):
        c = s.c
        R, p = c.carpose(t)
        k = max(q for q in s.D if q <= t + 1e-6) if t > 0 else 0
        out = [(v @ R.T + p, tr, col) for v, tr, col in s.D[k]]
        for j in range(4):
            X = mul((R, p), c.wheel(j, t))
            out += [(v @ X[0].T + X[1], tr, col) for v, tr, col in s.W[j]]
        for i, n in enumerate(c.tr.names):
            if n.startswith("post"):
                A = c.body(i, t)
                out.append((s.post[0] @ A[0].T + A[1], s.post[1], s.post[2]))
            elif n.startswith("bar"):
                A = c.body(i, t)
                r = BARS[int(n.split(".")[1])][1]
                L = POST / 10
                q, _, tr = tube(np.array([[0, 0, L], [0, 0, -L]]), r, 5)
                out.append((q @ A[0].T + A[1], tr, np.tile([0.03, 0.06, 0.04], (len(tr), 1))))
        for i, off, v, tr, col in s.bk:
            if i is None:
                continue
            A = c.body(i, t)
            out.append(((v - off) @ A[0].T + A[1], tr, col))
        return out
