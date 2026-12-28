"""stad.py: read the game's real-city data (read only) into numpy. Metres: x east, y up, z south."""

from film_paths import ROOT as _root
import gzip, json, struct, math, functools
from pathlib import Path
import numpy as np

PAK = Path(_root + "assets/pakken")
ECHT = Path(_root + "assets")


def world(lat, lon):
    return (lon - 4.89) * 68107.2856086885, (lat - 52.372) * -111274.41012912561


def latlon(x, z):
    return 52.372 - z / 111274.41012912561, 4.89 + x / 68107.2856086885


def tm(path):
    b = Path(path).read_bytes()
    assert b[:4] == b"TMS1"
    n = struct.unpack("<I", b[4:8])[0]
    h = json.loads(b[8 : 8 + n])
    raw = gzip.decompress(b[8 + n :])
    v = h["v"]
    o = 0

    def take(dt, c):
        nonlocal o
        a = np.frombuffer(raw, dt, v * c, o)
        o += a.nbytes
        return a.reshape(v, c) if c > 1 else a

    uv = take("<f4", 2)
    p = take("<u2", 3)
    nn = take("i1", 3)
    c = take("u1", 3)
    l = take("u1", 1)
    m = take("u1", 1)
    o += -o & 3
    if h.get("light"):
        o += v * 4
    t = np.frombuffer(raw, "<i4", h["i"], o)
    t = np.cumsum(t.astype("i8")).astype("i4").reshape(-1, 3)
    return dict(
        p=np.array(h["lo"]) + p / 65535 * np.array(h["span"]),
        n=nn / 127.0,
        uv=uv,
        rgb=c / 255.0,
        layer=l,
        mat=m,
        tri=t,
        obj=h["o"],
        props=h.get("props") or {},
    )


def tiles(folder, x0, z0, x1, z1):
    for i in range(math.floor(x0 / 96), math.floor(x1 / 96) + 1):
        for j in range(math.floor(z0 / 96), math.floor(z1 / 96) + 1):
            f = PAK / folder / f"{i}_{j}.tm"
            if f.exists():
                yield i, j, tm(f)


def sk(name, lod=0):
    """One detail level of a kit: dict p,uv,n,ink,layer,tri,(part) + head and raw prints bytes."""
    f = PAK / "scans" / f"{name}.sk"
    b = f.read_bytes()
    assert b[:4] == b"SCN1"
    n = struct.unpack("<I", b[4:8])[0]
    h = json.loads(b[8 : 8 + n])
    base = 8 + n
    L = h["lods"][min(lod, len(h["lods"]) - 1)]
    return h, base, b, L


@functools.lru_cache(1)
def atlas():
    return json.load(open(ECHT / "atlas.json"))


def inboedel(x0, z0, x1, z1):
    """Street furniture rows inside a box: list of (kit,x,y,z,yaw,size,color,seed)."""
    out = []
    for i in range(math.floor(x0 / 768), math.floor(x1 / 768) + 1):
        for j in range(math.floor(z0 / 768), math.floor(z1 / 768) + 1):
            f = PAK / "inboedel" / f"{i}_{j}.mk"
            if not f.exists():
                continue
            for t, lists in json.loads(gzip.decompress(f.read_bytes())).items():
                for k, r in lists.items():
                    a = np.array(r, float).reshape(-1, 7)
                    for q in a[
                        (a[:, 0] >= x0) & (a[:, 0] <= x1) & (a[:, 2] >= z0) & (a[:, 2] <= z1)
                    ]:
                        out.append((k, *q))
    return out


def houses(x0, z0, x1, z1):
    out = []
    for h in atlas()["houses"]:
        r = np.array(h["p"][0]).reshape(-1, 2)
        if (
            (r[:, 0].max() > x0)
            & (r[:, 0].min() < x1)
            & (r[:, 1].max() > z0)
            & (r[:, 1].min() < z1)
        ):
            out.append((h, r))
    return out


def gevels(i, j):
    """Photographed fronts of one tile: list of (shape, loader(level)->BGR(A) image). level 3 = 64 px/m, 4 = lowest 4 m at 128 px/m."""
    import cv2

    f = PAK / "gevels" / f"{i}_{j}.gv"
    if not f.exists():
        return []
    b = f.read_bytes()
    mag, n = struct.unpack("<II", b[:8])
    assert mag == 0x33564547
    F = json.loads(b[8 : 8 + n])["f"]
    ix = json.load(open(PAK / "gevels" / "index.json"))
    start = 8 + n
    tot = [sum(s["t"][3 * l] for s in F) for l in range(5)]
    at = [start]
    for l in range(4):
        at.append(at[-1] + tot[l])
    out = []
    for s in F:
        fr = list(at)
        for l in range(5):
            at[l] += s["t"][3 * l]

        def load(l, fr=tuple(fr), s=s):
            if not s["t"][3 * l]:
                return None
            return cv2.imdecode(
                np.frombuffer(b, np.uint8, s["t"][3 * l], fr[l]), cv2.IMREAD_UNCHANGED
            )

        out.append((s, load))
    return out


def kit(name, lod=0):
    """Kit with one level decoded: (dict p uv n ink layer tri part, head, bytes, base)"""
    f = PAK / "scans" / f"{name}.sk"
    b = f.read_bytes()
    n = struct.unpack("<I", b[4:8])[0]
    h = json.loads(b[8 : 8 + n])
    base = 8 + n
    if not h["lods"]:
        return None, h, b, base
    L = h["lods"][min(lod, len(h["lods"]) - 1)]
    raw = gzip.decompress(b[base + L["at"] : base + L["at"] + L["n"]])
    v = L["v"]
    o = 0

    def take(dt, c):
        nonlocal o
        a = np.frombuffer(raw, dt, v * c, o)
        o += a.nbytes
        return a.reshape(v, c) if c > 1 else a

    lo, hi = np.array(h["box"][:3]), np.array(h["box"][3:])
    ulo, uhi = np.array(h["uv"][:2]), np.array(h["uv"][2:])
    p = lo + take("<u2", 3) / 65535 * (hi - lo)
    uv = ulo + take("<u2", 2) / 65535 * (uhi - ulo)
    nn = take("i1", 3) / 127.0
    ink = take("u1", 4)
    lay = take("u1", 1)
    d = dict(p=p, uv=uv, n=nn, ink=ink, layer=lay)
    if L.get("rig"):
        d["joints"] = take("u1", 4)
        d["weights"] = take("u1", 4)
    if L.get("parts"):
        d["part"] = take("u1", 1)
    o += -o & 3
    d["tri"] = (
        np.frombuffer(raw, "<u4" if v > 65535 else "<u2", L["i"], o).astype("i4").reshape(-1, 3)
    )
    return d, h, b, base


def prints(name, pre=None):
    """List of (skin RGBA, pore rough/ny/metal/nx, full id) for a kit; follows borrowed prints."""
    import cv2

    _, h, b, base = kit(name) if json else None
    if isinstance(h["prints"], str):
        return prints(h["prints"])
    out = []
    for q in h["prints"]:
        g = lambda k: (
            cv2.imdecode(np.frombuffer(b, np.uint8, q[k][1], base + q[k][0]), cv2.IMREAD_UNCHANGED)
            if q.get(k)
            else None
        )
        out.append((g("skin"), g("pore"), q.get("full")))
    return out
