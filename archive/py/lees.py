"""lees.py: read sets and clips back as coloured triangles, for quick raster previews"""

from film_paths import ROOT as _root
import sys
import json, struct, numpy as np, cv2, functools

ROOT = _root


class M:
    def __init__(s, path):
        s.b = np.memmap(path, "u1", "r")
        n = struct.unpack("<Q", s.b[8:16].tobytes())[0]
        s.h = json.loads(s.b[16 : 16 + n].tobytes())
        s.o = (16 + n + 15) // 16 * 16
        s._t = {}

    def raw(s, o, n, dt):
        return np.frombuffer(s.b[s.o + o : s.o + o + n * np.dtype(dt).itemsize].tobytes(), dt)

    @functools.lru_cache(None)
    def tex(s, k):
        im = s.h["images"][k - 1]
        a = cv2.imdecode(s.raw(im["o"], im["n"], "u1"), cv2.IMREAD_COLOR)
        f = 512 / max(a.shape[:2])
        a = cv2.resize(a, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else a
        return (a[..., ::-1] / 255.0) ** 2.2

    def tri(s, m, a, mode=0):
        """mesh m in finish a -> vertices, triangles, linear colour per triangle"""
        k = (m, a)
        if k in s._t:
            return s._t[k]
        q, f = s.h["meshes"][m], s.h["mats"][a]
        V = s.raw(q["vo"], q["vc"] * 8, "<f4").reshape(-1, 8)
        t = s.raw(q["io"], q["ic"], "<u4").reshape(-1, 3).astype("i8")
        c = np.tile(np.array(f.get("a", [0.5] * 3), float), (len(t), 1))
        uv = V[t, 6:8].mean(1) * f.get("uv", 1.0)

        def look(i):
            T = s.tex(i)
            x = ((uv[:, 0] % 1) * T.shape[1]).astype(int) % T.shape[1]
            y = ((1 - uv[:, 1] % 1) * T.shape[0]).astype(int) % T.shape[0]
            return T[y, x]

        if f.get("ta"):
            c = c * look(f["ta"])
        if q.get("pn"):
            c = c * s.raw(q["po"], q["pn"] * 8, "<f4").reshape(-1, 8)[t, :3].mean(1)
        if f.get("m", 0) > 0.5:
            c = c * 0.4 + 0.1
        if f.get("tal"):
            keep = look(f["tal"])[:, 0] ** (1 / 2.2) >= 0.45
            t, c = t[keep], c[keep]
        s._t[k] = (V[:, :3].astype(float), t, c)
        return s._t[k]

    def static(s, skip=lambda P: False):
        r = s.h["inst"]
        n = r["n"]
        R = s.raw(r["o"], n * 16, "<f4").reshape(-1, 16)
        I = R.view("<u4")
        out = []
        for i in range(n):
            v, t, c = s.tri(int(I[i, 12]), int(I[i, 13]))
            m = R[i, :12].reshape(4, 3).astype(float)
            out.append((v @ m[:3] + m[3], t, c))
        return out

    def frame(s, f, close=0.0):
        q = s.h["frames"]
        T = s.raw(q["o"], q["n"] * 2, "<u4").reshape(-1, 2)
        a, n = T[f]
        r = s.raw(q["o"] + q["n"] * 8 + int(a) * 112, int(n) * 28, "<f4").reshape(-1, 28)
        I = r.view("<u4")
        out = []
        for i in range(n):
            if I[i, 2] == 8:
                continue
            v, t, c = s.tri(int(I[i, 0]), int(I[i, 1]))
            m = r[i, 4:16].reshape(4, 3).astype(float)
            out.append((v @ m[:3] + m[3], t, c))
        return out


def merge(L):
    V, T_, C, o = [], [], [], 0
    for v, t, c in L:
        V.append(v)
        T_.append(t + o)
        C.append(c)
        o += len(v)
    return np.concatenate(V), np.concatenate(T_), np.concatenate(C)
