"""schuim.py [test] FILE..: foam in finished splash clips. Bubbles that lie on the canal become flat flecks instead of standing white balls, and lonely ones shrink. Works in place on both poses; the file keeps its size. A clip that is done carries the mark "schuim" in its header."""

import sys, json, struct, os, numpy as np
from scipy.spatial import cKDTree

WATER = -2.20


def sm(x, a, b):
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def flat(V, water):
    """V (poses,n,6,8): the balls"""
    c = V[0, :, :, :3].mean(1)
    h = c[:, 1] - water
    tr = cKDTree(c)
    near = tr.query_ball_point(c, 0.10, return_length=True, workers=4)
    low = 1 - sm(h, 0.12, 0.55)
    alone = 1 - sm(near, 6, 45)
    s = 1 - 0.72 * low
    k = 1 - low * (0.52 * alone + 0.10)
    n = len(c)
    for q in V:
        m = q[:, :, :3].mean(1, keepdims=True)
        d = (q[:, :, :3] - m) * k[:, None, None]
        d[:, :, 1] *= s[:, None]
        q[:, :, :3] = m + d
        e = q[:, :, 3:6].copy()
        e[:, :, 1] /= s[:, None]
        q[:, :, 3:6] = e / np.linalg.norm(e, axis=2, keepdims=True)
    return n, low.mean(), (low * alone > 0.5).mean()


def main(files):
    for f in files:
        with open(f, "r+b") as h:
            magic, v, n = struct.unpack("<4sIQ", h.read(16))
            assert magic == b"MSET"
            raw = h.read(n)
            d = json.loads(raw)
            base = (16 + n + 15) & ~15
            if d.get("schuim"):
                print(os.path.basename(f), "is done already")
                continue
            F = [
                i
                for i, m in enumerate(d["mats"])
                if abs(m["a"][0] - 0.93) < 1e-4
                and abs(m["a"][1] - 0.945) < 1e-4
                and abs(m["a"][2] - 0.95) < 1e-4
                and abs(m.get("r", 0) - 0.9) < 1e-4
            ]
            M = np.memmap(f, "u1", "r+")
            fr = d["frames"]
            T = np.frombuffer(
                M[base + fr["o"] : base + fr["o"] + fr["n"] * 8].tobytes(), "<u4"
            ).reshape(-1, 2)
            tot = int(T[:, 1].sum())
            R = np.frombuffer(
                M[
                    base + fr["o"] + fr["n"] * 8 : base + fr["o"] + fr["n"] * 8 + tot * 112
                ].tobytes(),
                "<u4",
            ).reshape(-1, 28)
            G = R.view("<f4")
            S = sorted({int(r[0]) for r in R if r[1] in F and r[2] not in (8, 9)})
            out = []
            for i in S:
                m = d["meshes"][i]
                assert m["ic"] == m["vc"] * 4 and m["vc"] % 6 == 0, m
                g = [q for q in range(tot) if R[q, 0] == i and R[q, 2] not in (8, 9)]
                assert (
                    np.abs(G[g[0], 4:16] - np.r_[1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]).max() < 1e-6
                )
                o = base + m["vo"]
                V = (
                    np.frombuffer(M[o : o + m["poses"] * m["vc"] * 32].tobytes(), "<f4")
                    .reshape(m["poses"], -1, 6, 8)
                    .copy()
                )
                a = flat(V, WATER)
                assert np.isfinite(V).all()
                M[o : o + m["poses"] * m["vc"] * 32] = np.frombuffer(V.tobytes(), "u1")
                out.append(a)
            M.flush()
            del M
            d["schuim"] = 1
            for m in d["mats"]:
                m["a"] = [round(x, 6) for x in m["a"]]
            c = json.dumps(d, separators=(",", ":")).encode()
            assert len(c) <= n, (f, len(c), n)
            h.seek(16)
            h.write(c + b" " * (n - len(c)))
        print(
            os.path.basename(f),
            "foam materials",
            len(F),
            "meshes",
            len(S),
            "balls",
            sum(a[0] for a in out),
            "low %.2f alone %.2f" % (np.mean([a[1] for a in out]), np.mean([a[2] for a in out]))
            if out
            else "",
            flush=True,
        )


if __name__ == "__main__":
    main(sys.argv[1:])
