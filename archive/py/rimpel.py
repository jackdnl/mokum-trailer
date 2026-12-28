"""rimpel.py [FILE..]: the ripple picture of the canal. Calm water has slopes of about one percent; in 8 bits that left 13 steps and the
reflections fell apart into blocks. So the picture is stored strong (rms slope K) and the material scales it down (ns). With files: puts the
new picture into finished sets and clips; their heads keep their length, the picture goes at the end. Only the standard library is needed for that."""

from film_paths import ROOT as _root
import os, sys, json, struct

ROOT = _root
K = 0.30
SIZE = 12.0
UV = 6.0 / SIZE
JPG = ROOT + "cache/rimpel.jpg"
OLD = {68792: 0.011, 89879: 0.018, 119934: 0.035}  # length of the old pictures -> their slope
_F = {}


def field(t):
    """slopes x,y at time t in seconds: every wave runs at its own speed (gravity and surface tension); ruffled patches and glassy ones, a few metres across, drift along"""
    import numpy as np, scipy.fft as F

    S = 2048
    if not _F:
        r = np.random.default_rng(4)
        k = np.fft.fftfreq(S, SIZE / S)
        X, Y = np.meshgrid(k, k)
        K_ = np.hypot(X, Y)
        lo, hi, wind = 0.05, 1.2, (1.0, 0.25)
        H = np.zeros((S, S), complex)
        m = (K_ > 1 / hi) & (K_ < 1 / lo)
        d = (X[m] * wind[0] + Y[m] * wind[1]) / K_[m] / np.hypot(*wind)
        g = r.normal(size=K_.shape) + 1j * r.normal(size=K_.shape)
        H[m] = (
            K_[m] ** -2.6
            * np.exp(-((lo * K_[m] / 1.6) ** 2))
            * (0.25 + 0.75 * d * d)
            * np.where(d > 0, 1.0, 0.55)
            * g[m]
        )
        q = 2 * np.pi * K_
        h = S // 2 + 1
        flip = lambda a: np.roll(a[::-1, ::-1], 1, (0, 1))
        A = (
            np.fft.fft2(np.random.default_rng(12).normal(size=(S, S)))
            * np.exp(-((K_ * 2.6) ** 2))
            * (K_ > 0)
        )
        A /= np.fft.ifft2(A).real.std()
        cut = lambda a, ty: a[:, :h].astype(ty)
        _F.update(
            H=cut(H, "c8"),
            B=cut(np.conj(flip(H)), "c8"),
            w=cut(np.sqrt(9.81 * q + 7.2e-5 * q**3), "f4"),
            x=cut(2j * np.pi * X, "c8"),
            y=cut(2j * np.pi * Y, "c8"),
            A=cut(A, "c8"),
            X=cut(X, "f4"),
            Y=cut(Y, "f4"),
        )
        gx, gy = raw(0.0)
        _F["q"] = K / float(np.sqrt((gx**2 + gy**2).mean()))
    gx, gy = raw(t)
    return gx * _F["q"], gy * _F["q"]


def raw(t):
    import numpy as np, scipy.fft as F

    e = np.exp(-1j * ((_F["w"] * t) % (2 * np.pi))).astype("c8")
    P = (_F["H"] * e + _F["B"] * np.conj(e)) * 0.5
    up = lambda a: F.irfft2(a, (2048, 2048), workers=2)
    A = np.exp(
        0.33
        * up(_F["A"] * np.exp(-2j * np.pi * (_F["X"] * 0.30 + _F["Y"] * 0.08) * t).astype("c8"))
    )
    return up(_F["x"] * P) * A, up(_F["y"] * P) * A


def picture(t=None):
    """encoded normal map; without t the still one"""
    if t is None and os.path.exists(JPG):
        return open(JPG, "rb").read()
    import cv2, numpy as np

    gx, gy = field(t or 0.0)
    g = 1 / np.sqrt(1 + gx * gx + gy * gy)
    ok, e = cv2.imencode(
        ".jpg",
        np.clip(np.round(np.dstack([g, gy * g, -gx * g]) * 127.5 + 127.5), 0, 255).astype("u1"),
        [
            1,
            97 if t is None else 94,
            cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
            cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444,
        ],
    )
    if t is None:
        open(JPG, "wb").write(e.tobytes())
        print("ripples: steepest %.2f, %d kB" % (np.hypot(gx, gy).max(), len(e) // 1000))
    return e.tobytes()


def mat(slope):
    return dict(ns=round(slope / K, 5), uv=UV)


def tidy(x):
    return (
        float("%.6g" % x)
        if isinstance(x, float)
        else [tidy(v) for v in x]
        if isinstance(x, list)
        else x
    )


def patch(f, b):
    with open(f, "r+b") as h:
        magic, v, n = struct.unpack("<4sIQ", h.read(16))
        assert magic == b"MSET"
        d = json.loads(h.read(n))
        base = (16 + n + 15) // 16 * 16
        U = []
        for i, s in enumerate(d["images"], 1):
            if s["n"] not in OLD:
                continue
            M = [m for m in d["mats"] if m.get("tn") == i]
            if not M or not all(1.333 in (m.get("bior"), m.get("ior")) for m in M):
                continue
            U.append((s, OLD[s["n"]], M))
        if not U:
            return 0
        body = None
        if os.path.getsize(f) < 8e6:
            h.seek(base)
            body = h.read()
        size = (
            (len(body) + 15) // 16 * 16
            if body is not None
            else (os.path.getsize(f) - base + 15) // 16 * 16
        )
        for s, sl, M in U:
            s.update(o=size, n=len(b))
            for m in M:
                m.update(mat(sl))
        d["mats"] = [{a: tidy(x) for a, x in m.items()} for m in d["mats"]]
        c = json.dumps(d, separators=(",", ":")).encode()
        if body is None:
            assert len(c) <= n, (f, len(c), n)
            h.seek(base + size)
            h.write(b)
            h.flush()
            os.fsync(h.fileno())
            h.seek(16)
            h.write(c + b" " * (n - len(c)))
    if body is not None:
        with open(f + ".nieuw", "wb") as h:
            h.write(b"MSET" + struct.pack("<IQ", v, len(c)) + c)
            h.write(b"\0" * (-(16 + len(c)) % 16) + body + b"\0" * (size - len(body)) + b)
        os.replace(f + ".nieuw", f)
    return sum(len(M) for *_, M in U)


if __name__ == "__main__":
    b = picture()
    for f in sys.argv[1:]:
        print(os.path.basename(f), patch(f, b), "materials")
