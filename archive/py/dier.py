"""dier.py: the game's animals moved by the game's own recorded motions (skinning of src/engine/moves.ts)"""

from film_paths import ROOT as _root
import sys
from kits import *
import json, functools

SRC = _root + "assets/dieren/"


@functools.lru_cache(1)
def table():
    j = json.load(open(SRC + "beweging.json"))
    return j["clips"], np.fromfile(SRC + "beweging.bin", "<f2").reshape(j["height"], j["width"], 4)


def rows(clip, t):
    """bone matrices (48,3,4) of a motion at t seconds; loops when the motion does"""
    C, B = table()
    c = C[clip]
    f = t * c.get("fps", 30)
    n = c["frames"]
    f = f % n if c["loop"] else float(np.clip(f, 0, n - 1.001))
    i = int(f)
    u = f - i
    j = (i + 1) % n if c["loop"] else min(i + 1, n - 1)
    g = lambda k: B[c["y"] + k, c["x"] : c["x"] + 144].astype("f8").reshape(48, 3, 4)
    return g(i) * (1 - u) + g(j) * u


def dur(clip):
    c = table()[0][clip]
    return c["frames"] / c.get("fps", 30)


class Beast:
    def __init__(s, kit_name, lod=0):
        s.name = kit_name
        s.d, s.h, _, _ = kit_(kit_name, lod)
        d = s.d
        s.p = d["p"].astype("f8") - [0, 0.95, 0]
        s.n = d["n"].astype("f8")
        s.J = d["joints"].astype(int)
        s.W = d["weights"].astype("f8")
        s.W /= np.maximum(s.W.sum(1, keepdims=True), 1e-9)

    def pose(s, M, look=0.0, nod=0.0):
        """M: (48,3,4) -> positions, normals; look turns head and neck of a heron (radians, + = its left), nod tips the head down"""
        if look or nod:
            M = turn(M, look, nod)
        m = np.einsum("vk,vkij->vij", s.W, M[s.J])
        p = np.einsum("vij,vj->vi", m[:, :, :3], s.p) + m[:, :, 3] + [0, 0.95, 0]
        n = np.einsum("vij,vj->vi", m[:, :, :3], s.n)
        return p, n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)

    def bone(s, M, b, at):
        return M[b, :, :3] @ (np.asarray(at, float) - [0, 0.95, 0]) + M[b, :, 3] + [0, 0.95, 0]


NECK = {
    13: 0.08,
    14: 0.22,
    15: 0.42,
    16: 0.60,
    17: 0.80,
    18: 0.95,
    19: 1.0,
    20: 1.0,
    21: 1.0,
    22: 1.0,
    23: 1.0,
    47: 1.0,
}


def about(R, c):  # rotation about a point -> 3x4
    c = np.asarray(c, float) - [0, 0.95, 0]
    return np.concatenate([R, (c - R @ c)[:, None]], 1)


def after(X, M):
    return np.concatenate([X[:, :3] @ M[:, :3], (X[:, :3] @ M[:, 3] + X[:, 3])[:, None]], 1)


def turn(M, look, nod=0.0):
    M = M.copy()
    rest = lambda b, p: (
        M[b, :, :3] @ (np.array(p, float) - [0, 0.95, 0]) + M[b, :, 3] + [0, 0.95, 0]
    )
    base = rest(13, [0, 0.56, -0.18])
    head = rest(18, [0, 0.83, -0.21])
    for b, k in NECK.items():
        a = look * k
        c, q = np.cos(a), np.sin(a)
        X = about(np.array([[c, 0, q], [0, 1, 0], [-q, 0, c]]), base)
        if nod and b >= 18:
            c, q = np.cos(-nod), np.sin(-nod)
            X = after(X, about(np.array([[1, 0, 0], [0, c, -q], [0, q, c]]), head)) if True else X
        M[b] = after(X, M[b])
    return M


def full(M):
    q = np.zeros((len(M), 4, 4))
    q[:, :3] = M
    q[:, 3, 3] = 1
    return q


def one_leg(t, up=1.0, ts=0.0):
    """upright neck of the standing motion on the one leg of the resting motion; up 1 = long neck, 0 = hunched"""
    R = rows("reiger-rust", t)
    S = rows("reiger-sta", ts + t * 0.25 if ts else 0.0)
    A = full(R)[1] @ np.linalg.inv(full(S)[1])  # carry the upper body over on the trunk
    M = R.copy()
    X = (A @ full(S))[:, :3]
    for b in (10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 42, 43, 45, 47):
        M[b] = R[b] * (1 - up) + X[b] * up
    return M


def blend(A, B, k):
    return A * (1 - k) + B * k


if __name__ == "__main__":
    import ras, cv2

    kitn, clips = sys.argv[1], sys.argv[2].split(",")
    b = Beast(kitn)
    print({k: v.shape for k, v in b.d.items() if hasattr(v, "shape")})
    ink = lin(b.d["ink"][b.d["tri"][:, 0], :3] / 255.0)
    skin = prints_(kitn)
    uv = b.d["uv"]
    t = b.d["tri"]
    l = b.d["layer"][t[:, 0]].astype(int)
    col = np.zeros((len(t), 3))
    for q in np.unique(l):
        im = skin[min(q, len(skin) - 1)][0]
        u = uv[t[l == q]].mean(1)
        col[l == q] = (
            im[
                (np.clip(u[:, 1] % 1, 0, 0.999) * im.shape[0]).astype(int),
                (np.clip(u[:, 0] % 1, 0, 0.999) * im.shape[1]).astype(int),
                :3,
            ][:, ::-1]
            / 255.0
        )
    R = []
    for c in clips:
        r = []
        for k in range(7):
            T = k / 7 * dur(c) if table()[0][c]["loop"] else k / 6 * dur(c)
            p, _ = b.pose(rows(c, T))
            ok = (
                np.linalg.norm(np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]), axis=1)
                > 1e-9
            )
            ims = ras.draw(
                [
                    (p, t[ok], col[ok] * 1.25),
                    (
                        np.array([[-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1.0]]),
                        np.array([[0, 2, 1], [0, 3, 2]]),
                        (0.3, 0.3, 0.32),
                    ),
                ],
                (2.6, 1.0, -1.5),
                (0, 0.5, 0),
                30,
                340,
                330,
                ss=2,
            )
            r.append(cv2.putText(ims, f"{c} {T:.2f}s", (6, 16), 0, 0.45, (255, 255, 255), 1))
        R.append(np.hstack(r))
        p, _ = b.pose(rows(c, 0))
        print(c, "s=%.2f" % dur(c), "box", p.min(0).round(2), p.max(0).round(2))
    cv2.imwrite(sys.argv[3], np.vstack(R), [1, 88])
