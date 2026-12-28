"""voeg.py : the sand sheet under the bricks climbed the kerb of the traffic island at its last row of points and showed as slivers in the stone.
Points that stand out above their neighbours go down again. In place, in held.mset and held-na.mset; a second run changes nothing."""

from film_paths import ROOT as _root
import sys, json, struct, numpy as np
from scipy.spatial import cKDTree

H = _root + "sets/"
for f in ("held.mset", "held-na.mset"):
    p = H + f
    with open(p, "rb") as h:
        _, _, n = struct.unpack("<4sIQ", h.read(16))
        d = json.loads(h.read(n))
    base = (16 + n + 15) & ~15
    M = np.memmap(p, "u1", "r+")
    for r in np.frombuffer(
        M[base + d["inst"]["o"] : base + d["inst"]["o"] + 64 * d["inst"]["n"]].tobytes(), "<u4"
    ).reshape(-1, 16):
        a = d["mats"][r[13]]
        if a.get("r") != 0.75 or abs(a["a"][0] - 0.03) > 1e-6:
            continue
        m = d["meshes"][r[12]]
        o = base + m["vo"]
        V = np.frombuffer(M[o : o + m["vc"] * 32].tobytes(), "<f4").reshape(-1, 8).copy()
        t = cKDTree(V[:, [0, 2]])
        y = V[:, 1].copy()
        ref = np.array([np.median(y[i]) for i in t.query_ball_point(V[:, [0, 2]], 0.36, workers=2)])
        up = y > ref + 0.012
        V[up, 1] = ref[up] - 0.006
        print(
            f,
            "mesh",
            r[12],
            "points",
            len(V),
            "lowered",
            int(up.sum()),
            "by at most %.3f m" % (y - V[:, 1]).max(),
        )
        M[o : o + m["vc"] * 32] = np.frombuffer(V.tobytes(), "u1")
    M.flush()
