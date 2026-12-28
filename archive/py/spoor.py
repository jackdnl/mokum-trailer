"""spoor.py [NAME..]: the skid marks while they are being made. The bricks with rubber on them (held.py, lay_) half a millimetre above the clean ones, each from the moment a locked tyre passes -> clips/vol/spoor-NAME.mset, a second clip next to the shot's own. After the crash the street set held-na has them all."""

import sys, os

os.environ.setdefault("LO", "0")
from clip import *
import held, shots, pickle
from steen import klei, nrm

F_ = ROOT + "cache/spoor.pkl"


def rubber():
    if not os.path.exists(F_) or os.path.getmtime(F_) < os.path.getmtime(ROOT + "archive/py/held.py"):
        held.NA = True
        held.CATCH = []
        held.build(Set())
        pickle.dump(held.CATCH, open(F_, "wb"))
    return pickle.load(open(F_, "rb"))


def put(C, tt):
    rng = np.random.default_rng(7)
    kc, kh = klei(rng)
    nx, ny = nrm(kh, 1.5)
    ta = C.image((kc * 255).astype("u1"), 92, key="klei", lo=512)
    tn = C.normal(nx, ny, key="klein")
    M = [
        C.mat(
            **{
                **dict(a=[1, 1, 1], r=0.62, ta=ta, tn=tn, uv=2.0, ns=0.8, cior=1.33),
                **held.RUBBER,
                "sw": g,
            }
        )
        for g in held.GLOSS
    ]
    L = []
    n = 0
    for G in rubber():
        p = G["p"] + UP * 0.0005
        for f, (a, b) in enumerate(tt):
            prev = tt[f - 1][0] if f else -1.0
            m = (G["when"] < a) & (G["when"] >= prev)
            for k in range(3):
                q = m & (G["cl"] == k)
                if q.any():
                    v, i = np.unique(G["tri"][q], return_inverse=True)
                    L.append(
                        (
                            f,
                            C.mesh(p[v], G["n"][v], G["uv"][v], i.reshape(-1, 3), paint=G["c"][v]),
                            M[k],
                        )
                    )
                    n += int(q.sum())
    for f in range(len(tt)):
        for g, mesh, mat in L:
            if g <= f:
                C.rec(f, mesh, mat, (I3, np.zeros(3)))
    print("meshes", len(L), "triangles", n)


if __name__ == "__main__":
    for q in sys.argv[1:] or [k for k in shots.ORDER + shots.VERT if shots.SH[k].get("rubber")]:
        s = shots.SH[q]
        n = s["n"]
        C = Clip(n)
        put(C, [(s["clock"](i, n), s["clock"](i + 0.5, n)) for i in range(n)])
        if not any(C.fr):
            C.rec(
                0,
                C.mesh(np.zeros((3, 3)), np.tile(UP, (3, 1)), None, [[0, 1, 2]]),
                0,
                (I3, np.array([0, -50.0, 0])),
            )
        C.save(f"{ROOT}clips/vol/spoor-{q}.mset")
