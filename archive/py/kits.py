"""kits.py: game kits (.sk) -> meshes and finishes of a Set. Colours as src/engine/gl/solid.frag does it."""

import sys
from stad import *
from mset import *
import functools

kit_ = functools.lru_cache(64)(kit)
prints_ = functools.lru_cache(24)(prints)


def enc(l):
    l = np.clip(l, 0, 1)
    return np.where(l <= 0.0031308, l * 12.92, 1.055 * l ** (1 / 2.4) - 0.055)


def rgb(c):
    return np.array([(c >> 16) & 255, (c >> 8) & 255, c & 255]) / 255.0


import json as _j

FACTS = {}
FP = DISK + "feiten.json"
if os.path.exists(FP):
    FACTS = _j.load(open(FP))


def facts(name, l):
    """small facts of a print, kept on disk so that a cached kit needs no decoding: mask in use, metal in use"""
    k = f"{name}|{l}"
    if k not in FACTS:
        skin, pore, _ = prints_(name)[l]
        FACTS[k] = [
            int(skin[::4, ::4, 3].max()) if skin.shape[2] == 4 else -1,
            int(pore[::4, ::4, 0].min()),
            int(pore[::4, ::4, 0].max()),
            len(prints_(name)),
        ]
        _j.dump(FACTS, open(FP + ".t%d" % os.getpid(), "w"))
        os.replace(FP + ".t%d" % os.getpid(), FP)
    return FACTS[k]


def finish(S, name, l, surf, paint, uvmin=0.0, trans=0.5, tone=None, wet=0.0):
    """material for one print of a kit in one paint colour"""
    pk = kit_(name)[1]["prints"]
    pk = name if not isinstance(pk, str) else pk
    l = min(l, facts(name, 0)[3] - 1)
    am, m0, m1, _ = facts(name, l)
    key = (pk, l, surf)
    pc = int(paint)
    used = am > 5 if surf == 94 else (255 - m0) > 5 if surf == 95 else False
    k2 = key + (pc if used else -1, tone)
    get = lambda: prints_(name)[l]

    def skin_():
        skin, pore, _ = get()
        mask = None if not used else skin[..., 3] if surf == 94 else 255 - pore[..., 0]
        p = lin(rgb(pc))[::-1] if used else np.ones(3)
        t = np.ones(3) if tone is None else np.asarray(tone, float)[::-1]
        if not used and tone is None:
            return skin[..., :3]
        L = lin(np.arange(256) / 255.0)[:, None]
        M = np.arange(256)[None] / 255.0
        s = np.empty(skin.shape[:2] + (3,), "u1")
        for c in range(3):
            T = (enc(L * (1 - M + M * p[c]) * t[c]) * 255 + 0.5).astype("u1")
            s[..., c] = T[skin[..., c], mask] if used else T[:, 0][skin[..., c]]
        return s

    if surf == 42:
        return dict(a=[0.02, 0.02, 0.022], r=0.05)
    m = dict(
        a=[1, 1, 1],
        r=1.0,
        ta=S.image(skin_, 92, key=k2 + ("a",)),
        tn=S.nmap(lambda: get()[1], key + ("n",)),
        tr1=S.image(lambda: get()[1][..., 2], 90, key=key + ("r",)),
    )
    if surf == 95:
        m.update(tal=S.image(lambda: get()[0][..., 3], 90, key=key + ("c",)), acut=0.45, dt=trans)
    elif m1 > 76:
        m.update(m=1.0, tm=S.image(lambda: get()[1][..., 0], 90, key=key + ("m",)))
    if wet:
        m.update(wet=wet)
    return m


def parts(S, name, lod=0, paint=0xFFFFFF, trans=0.5, tone=None, keep=None, wet=0.0, cache={}):
    """[(mesh id, mat id)] of a kit; keep(d,tri)->mask picks triangles"""
    k = (S.uid, name, lod, int(paint), trans, tone, keep and keep.__name__)
    if k in cache:
        return cache[k]
    d, h, b, base = kit_(name, lod)
    out = []
    surf = np.round(d["ink"][:, 3]).astype(int)
    t = d["tri"]
    ls = d["layer"][t[:, 0]].astype(int)
    ss = surf[t[:, 0]]
    ok = np.ones(len(t), bool) if keep is None else keep(d, t)
    for l in np.unique(ls):
        for q in np.unique(ss[ls == l]):
            tr = t[(ls == l) & (ss == q) & ok]
            if not len(tr):
                continue
            mk = (S.uid, "mesh", name, lod, int(l), int(q), keep and keep.__name__)
            if mk not in cache:
                v, inv = np.unique(tr, return_inverse=True)
                u = d["uv"][v]
                cache[mk] = S.mesh(
                    d["p"][v],
                    d["n"][v],
                    np.stack([u[:, 0], 1 - u[:, 1]], 1),
                    inv.reshape(-1, 3),
                    paint=lin(d["ink"][v, :3] / 255.0),
                )
            fk = (S.uid, "mat", name, int(l), int(q), int(paint), trans, tone)
            if fk not in cache:
                cache[fk] = S.mat(
                    **finish(S, name, int(l), int(q), paint, trans=trans, tone=tone, wet=wet)
                )
            out.append((cache[mk], cache[fk]))
    cache[k] = out
    return out


def add(S, name, x, y, z, yaw=0, size=1, paint=0xFFFFFF, lod=0, group=1, m=None, **k):
    for a, b in parts(S, name, lod, paint, **k):
        S.put(a, b, place(x, y, z, yaw, size) if m is None else m, group)
