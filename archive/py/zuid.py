"""zuid.py sets/zuid.mset : the canal beyond the city box, so that the view under the bridge ends in trees and houses and not in open water.
From the game's own data like stadset.py, but only a strip along the water, 230 to 900 m south of the crash, with small pictures. World metres."""

from film_paths import ROOT as _root
import os, sys

os.environ["MSET_MAX"] = "256"
from crash import *
from kits import *
import gevel, time, struct, json, collections
from scipy.spatial import cKDTree

R = _root
W0 = E0 + O
DROP = -1.27 - WATER
t_ = time.time()
nt = lambda p: ((p - W0) @ N, (p - W0) @ T)
WIDE, S0, S1 = (
    62.0,
    215.0,
    900.0,
)  # half width of the strip round the middle of the canal, from and to along it (metres south)


def strip(p, m=0.0):
    n, t = nt(p)
    return (abs(n - 13) < WIDE + m) & (-t > S0 - m) & (-t < S1 + m)


def load(f):
    with open(f, "rb") as h:
        _, _, n = struct.unpack("<4sIQ", h.read(16))
        d = json.loads(h.read(n))
    return d, (16 + n + 15) & ~15, np.memmap(f, "u1", "r")


def points(files, cond=lambda m: True):
    out = []
    for f in files:
        d, base, M = load(R + "sets/" + f)
        for r in np.frombuffer(
            M[base + d["inst"]["o"] : base + d["inst"]["o"] + 64 * d["inst"]["n"]], "<f4"
        ).reshape(-1, 16):
            U = r.view("<u4")
            if not cond(d["mats"][U[13]]):
                continue
            m = d["meshes"][U[12]]
            V = np.frombuffer(M[base + m["vo"] : base + m["vo"] + m["vc"] * 32], "<f4").reshape(
                -1, 8
            )[:, :3]
            out.append(V @ r[:9].reshape(3, 3) + r[9:12])
    return np.concatenate(out)


def origins(files):
    out = []
    for f in files:
        d, base, M = load(R + "sets/" + f)
        out.append(
            np.frombuffer(
                M[base + d["inst"]["o"] : base + d["inst"]["o"] + 64 * d["inst"]["n"]], "<f4"
            )
            .reshape(-1, 16)[:, 9:12]
            .copy()
        )
    return np.concatenate(out)


have = points(["stad.mset", "west.mset"], lambda m: m.get("r") == 0.82)
have = have[strip(have, 60)]
HF = cKDTree(have[have[:, 1] > 2.5][:, [0, 2]])
HT = cKDTree(origins(["spul.mset", "westspul.mset", "iep.mset"])[:, [0, 2]])
ground = points(["stad.mset", "west.mset"], lambda m: m.get("r") == 1.0)
ground = ground[strip(ground, 120)]
HG = cKDTree(ground[:, [0, 2]])
print("there already:", len(have), len(ground), "%.0fs" % (time.time() - t_), flush=True)
TL = [
    (i, j)
    for i in range(-12, -3)
    for j in range(-6, 8)
    if strip(np.array([(i + 0.5) * 96, 0, (j + 0.5) * 96]), 68)
]


class S_(Set):
    def image(s, a, q=93, png=False, key=None, lo=None):
        return Set.image(s, a, q, png, key, 4096 if lo == 2048 else lo)


S = S_()
import stad


def one(f, i, j):
    p = stad.PAK / f / f"{i}_{j}.tm"
    return stad.tm(p) if p.exists() else None


WET = dict(grond=dict(cc=1.0, cr=0.17, cior=1.33), stoepen=dict(cc=0.6, cr=0.25, cior=1.33))
cnt = collections.Counter()
for f, pk in (
    ("grond", "grond-prints"),
    ("kades", "kades-prints"),
    ("daken", "daken-prints"),
    ("stoepen", "grond-prints"),
):
    P = prints_(pk)
    G = {}
    for i, j in TL:
        t = one(f, i, j)
        if t is None:
            continue
        V = np.concatenate([t["p"], t["n"], t["uv"], t["rgb"]], 1).astype(float)
        tr = t["tri"]
        c = V[tr][:, :, :3].mean(1)
        ok = strip(c)
        if ok.any():  # what the other sets have already stays there
            d, _ = HG.query(c[:, [0, 2]], distance_upper_bound=2.5)
            near = np.isfinite(d)
            frac = near[ok].mean()
            if frac > 0.75:
                ok &= False
        tr = tr[ok]
        if not len(tr):
            continue
        lay = t["layer"][tr[:, 0]]
        cnt[f] += len(tr)
        for l in np.unique(lay):
            G.setdefault(int(l), []).append((V, tr[lay == l]))
    for l, L in G.items():
        Vs, Ts, o = [], [], 0
        for V, tr in L:
            k, inv = np.unique(tr, return_inverse=True)
            V, tr = V[k], inv.reshape(-1, 3)
            if f == "kades":
                y = V[:, 1]
                V[:, 1] = (
                    np.where(y < -0.3, -0.3 + (y + 0.3) * (1 + DROP / 0.97), y) if l != 7 else y
                )
            Vs.append(V)
            Ts.append(tr + o)
            o += len(V)
        V, tr = np.concatenate(Vs), np.concatenate(Ts)
        skin, po, _ = P[min(l, len(P) - 1)]
        c = lin(V[:, 8:11])
        if f == "grond":
            c = c * np.array([0.62, 0.60, 0.60])
        k = dict(a=[1, 1, 1], r=0.75, ta=S.image(skin[..., :3], key=(pk, l, "a")), **WET.get(f, {}))
        if f == "kades" and l == 7:
            k.update(tal=S.image(skin[..., 3], 90, key=(pk, l, "c")), acut=0.45, dt=0.3)
        S.put(
            S.mesh(
                V[:, :3], V[:, 3:6], np.stack([V[:, 6], 1 - V[:, 7]], 1), tr, paint=np.clip(c, 0, 1)
            ),
            S.mat(**k),
        )
print(dict(cnt), "ground %.0fs" % (time.time() - t_), flush=True)
raw = stad.gevels
num = [0, 0]


def far(i, j):
    if (i, j) not in TL:
        return []
    out = []
    for s, l in raw(i, j):
        ax, az, bx, bz = [v * 0.01 for v in s["p"]]
        m = np.array([(ax + bx) / 2, 0, (az + bz) / 2])
        n, t = nt(m)
        num[0] += 1
        if not strip(m) or abs(n - 13) > 52:
            continue
        if HF.query(m[[0, 2]])[0] < 1.2:
            continue  # stands there already
        num[1] += 1
        out.append((s, lambda lv, l=l: (l(2) if l(2) is not None else l(3)) if lv == 3 else None))
    return out


gevel.gevels = far
gevel.build(S, -1200, -600, -300, 800)
print("fronts", num, "%.0fs" % (time.time() - t_), flush=True)
k = collections.Counter()
for q, x, y, z, yaw, size, c, seed in stad.inboedel(-1200, -600, -300, 800):
    p = np.array([x, y, z])
    n, t = nt(p)
    b = q.split("-")[0]
    if size < 0.05 or not strip(p) or abs(n - 13) > 34 or HT.query([x, z])[0] < 0.6:
        continue
    if b not in ("iep", "linde", "plataan", "kastanje", "lantaarn", "wagen"):
        continue
    h = kit_(q)[1]
    try:
        add(
            S,
            q,
            x,
            y,
            z,
            yaw,
            size,
            int(c),
            len(h["lods"]) - 1 if b in ("wagen", "lantaarn") else min(2, len(h["lods"]) - 1),
            1,
        )
        k[b] += 1
    except Exception as e:
        print("!", q, e)
g = np.random.default_rng(9)
yN = float(np.arctan2(T[0], T[2]))
B = 0
for t in np.arange(-260, -820, -19.0):
    for n0 in (21.6, 3.1):
        if g.random() < 0.42:
            continue
        q = ["ark-1", "ark-3", "ark-4", "ark-5", "schip-1", "schip-2"][int(g.integers(0, 6))]
        p = W0 + N * n0 + T * (t + g.uniform(-3, 3))
        add(
            S,
            q,
            p[0],
            WATER - 0.01,
            p[2],
            yN + (math.pi if g.random() < 0.5 else 0) + g.normal(0, 0.012),
            1.0,
            [0x3F5A4A, 0x202022, 0x5A3A2C, 0x44506A, 0x6A6454][int(g.integers(0, 5))],
            len(kit_(q)[1]["lods"]) - 1,
            1,
        )
        B += 1
print(dict(k), "boats", B, "%.0fs" % (time.time() - t_))
S.save(sys.argv[1])
