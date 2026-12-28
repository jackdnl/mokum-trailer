"""deuk.py : the Volvo's shell, finely divided at the nose, dented by the engine's CrumpleCage with the hits of the crash track.
shell() -> parts; dent(times) -> list of (parts positions, normals, strain, crease, scrape). Car space."""

import sys
from crash import *
import volvo, functools

CACHE = ROOT + "cache/"


def split(p, n, t, hf, rounds=9):
    """divide triangles until every edge is shorter than hf(midpoint); no cracks because only edge ends decide"""
    p, n, t = p.astype(float), n.astype(float), t.copy()
    for _ in range(rounds):
        e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
        u, inv = np.unique(e, axis=0, return_inverse=True)
        inv = inv.ravel().reshape(3, -1).T
        L = np.linalg.norm(p[u[:, 0]] - p[u[:, 1]], axis=1)
        m = L > hf((p[u[:, 0]] + p[u[:, 1]]) / 2)
        if not m.any():
            break
        # split only edges that are long compared with the rest of their triangle, keeps triangles well shaped
        ml = np.zeros(len(u))
        tl = L[inv]
        np.maximum.at(ml, inv.ravel(), np.repeat(tl.max(1), 3))
        m &= L > 0.55 * ml
        id_ = np.full(len(u), -1)
        id_[m] = len(p) + np.arange(m.sum())
        p = np.concatenate([p, (p[u[m, 0]] + p[u[m, 1]]) / 2])
        q = n[u[m, 0]] + n[u[m, 1]]
        n = np.concatenate([n, q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)])
        k = id_[inv]
        c = (k >= 0).sum(1)
        out = [t[c == 0]]
        for r in range(3):  # one edge
            s = (c == 1) & (k[:, r] >= 0)
            a, b, d = t[s, r], t[s, (r + 1) % 3], t[s, (r + 2) % 3]
            x = k[s, r]
            out += [np.stack([a, x, d], 1), np.stack([x, b, d], 1)]
            s = (c == 2) & (k[:, r] < 0)
            a, b, d = t[s, r], t[s, (r + 1) % 3], t[s, (r + 2) % 3]
            x, y = k[s, (r + 1) % 3], k[s, (r + 2) % 3]
            out += [np.stack([a, b, x], 1), np.stack([a, x, y], 1), np.stack([y, x, d], 1)]
        s = c == 3
        a, b, d = t[s].T
        x, y, z = k[s].T
        out += [
            np.stack([a, x, z], 1),
            np.stack([x, b, y], 1),
            np.stack([z, y, d], 1),
            np.stack([x, y, z], 1),
        ]
        t = np.concatenate(out)
    return p, n, t


def fine(m):
    z, x = m[:, 2], np.abs(m[:, 0])
    h = np.where(z > 0.55, 0.030, np.where((x > 0.72) & (z > -2.3), 0.055, 0.16))
    return np.where((z < -2.0), 0.07, h)


@functools.lru_cache(1)
def shell():
    f = CACHE + "shell.npz"
    B, _ = volvo.parts()
    ids = [(k, fn) for k, fn, p, n, t in B]
    if os.path.exists(f):
        d = np.load(f)
        return [(k, fn, d[f"p{i}"], d[f"n{i}"], d[f"t{i}"]) for i, (k, fn) in enumerate(ids)]
    out = []
    D = {}
    for i, (k, fn, p, n, t) in enumerate(B):
        P, N_, T_ = split(
            p,
            n,
            t,
            fine if fn not in ("cloth", "trim", "under") else (lambda m: np.full(len(m), 0.14)),
        )
        out.append((k, fn, P, N_, T_))
        D.update({f"p{i}": P.astype("f4"), f"n{i}": N_.astype("f4"), f"t{i}": T_.astype("i4")})
    np.savez(f, **D)
    return shell.__wrapped__()


import os


def vn(p, t):
    n = np.zeros((len(p), 3))
    f = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    for k in range(3):
        for a in range(3):
            n[:, a] += np.bincount(t[:, k], f[:, a], len(p))
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)


@functools.lru_cache(1)
def welded():
    """one vertex list for the normals: corners that share a place move together"""
    S = shell()
    out = []
    for k, fn, p, n, t in S:
        q = np.round(p.astype(float) * 2e4).astype("i8")
        _, inv = np.unique(q, axis=0, return_inverse=True)
        out.append(inv.ravel())
    return out


def hits(track="lang", gain=3.2, cut=22.0, water=True):
    tr = Track(track)
    C = tr.con[(tr.con[:, 1] == 0) | (tr.con[:, 2] == 0)].astype(float)
    H = []
    for r in C:
        o = int(r[2] if r[1] == 0 else r[1])
        if o < 0 or r[9] < cut or r[0] > 4.0:
            continue
        p, q = tr.at(0, r[0])
        R = qmat(q)
        l = R.T @ (r[3:6] - p) + CG
        d = R.T @ (r[6:9] * (1 if r[1] == 0 else -1))
        bike = tr.names[o].startswith("fiets")
        side = abs(d[0]) > 0.7 and l[2] < 1.6
        H.append(
            dict(
                t=float(r[0]),
                p=F(l),
                d=F(d),
                j=float(r[9] * gain * (1.0 if bike else 1.8) * (0.35 if side else 1.0)),
                r=0.30 if side else 0.46,
                slip=float(r[11]),
                ease=0.014,
            )
        )
    if water:  # nose hits the canal: pressure over bumper, lamps and bonnet
        H += [
            dict(
                t=4.118,
                p=[-0.45, 0.42, 2.28],
                d=[0.05, 0.12, -1.0],
                j=2300.0,
                r=0.75,
                slip=0.0,
                ease=0.035,
            ),
            dict(
                t=4.135,
                p=[0.35, 0.45, 2.28],
                d=[-0.05, 0.10, -1.0],
                j=1900.0,
                r=0.75,
                slip=0.0,
                ease=0.04,
            ),
            dict(
                t=4.16,
                p=[-0.2, 0.86, 1.75],
                d=[0.0, -1.0, -0.25],
                j=2600.0,
                r=0.80,
                slip=0.0,
                ease=0.05,
            ),
            dict(
                t=4.19,
                p=[0.35, 0.90, 1.25],
                d=[0.0, -1.0, -0.1],
                j=1700.0,
                r=0.70,
                slip=0.0,
                ease=0.05,
            ),
        ]
    return sorted(H, key=lambda h: h["t"])


def dent(times, H=None, name="deuk", **k):
    S = shell()
    P = np.concatenate([p for _, _, p, _, _ in S])
    N_ = np.concatenate([n for _, _, _, n, _ in S])
    np.concatenate([P, N_], 1).astype("<f4").tofile(f"{CACHE}{name}.shell")
    plan = dict(
        lo=[-0.90, 0.12, -2.45],
        hi=[0.90, 1.45, 2.40],
        nx=19,
        ny=14,
        nz=49,
        y=170.0,
        s=1.0,
        hard=1.5,
        b=0.42,
        max=0.34,
        seed=11,
        amp=0.030,
        freq=6.0,
        shared=False,
        zones=[
            dict(lo=[-1, 0, -2.5], hi=[1, 2, 0.62], s=5.0, y=700.0, m=1.0, b=0.25),
            dict(lo=[-0.33, 0.2, 0.8], hi=[0.33, 0.62, 1.75], s=3.0, y=800.0, m=1.0, b=0.1),
            dict(lo=[-1, 0.70, 0.7], hi=[1, 1.1, 2.25], s=0.75, y=110.0, m=0.9, b=0.62),
        ],
        hits=hits() if H is None else H,
        times=[float(t) for t in times],
    )
    plan.update(k)
    json.dump(plan, open(f"{CACHE}{name}.json", "w"))
    r = subprocess.run(
        [
            ROOT + "bloodshot/target/mokum_deuk",
            f"{CACHE}{name}.json",
            f"{CACHE}{name}.shell",
            f"{CACHE}{name}.out",
        ],
        capture_output=True,
        text=True,
    )
    if r.returncode:
        raise SystemExit(r.stderr)
    A = np.fromfile(f"{CACHE}{name}.out", "<f4").reshape(len(times), len(P), 6)
    W = welded()
    res = []
    for a in A:
        o = 0
        L = []
        for i, (kk, fn, p, n, t) in enumerate(S):
            q = a[o : o + len(p)].astype(float)
            o += len(p)
            w = W[i]
            m = w.max() + 1
            t2 = w[t]
            f = np.zeros((m, 3))
            f[w] = p
            g = np.zeros((m, 3))
            g[w] = q[:, :3]
            mv = np.abs(g - f).max() > 1e-5
            nn = (
                n
                if not mv
                else (lambda z: z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-9))(
                    n + (vn(g, t2) - vn(f, t2))[w]
                )
            )
            L.append((q[:, :3] if mv else p, nn, q[:, 3], q[:, 4], q[:, 5]))
        res.append(L)
    return res


if __name__ == "__main__":
    import time, ras, cv2

    t0 = time.time()
    S = shell()
    print("shell", sum(len(s[4]) for s in S), "tris %.1fs" % (time.time() - t0))
    T_ = [3.2, 3.30, 3.36, 3.45, 4.0, 4.3]
    D = dent(T_)
    print("dent %.1fs" % (time.time() - t0))
    col = dict(
        paint=(0.65, 0.08, 0.08),
        glass=(0.35, 0.45, 0.5),
        plastic=(0.18, 0.18, 0.18),
        black=(0.08, 0.08, 0.08),
        amber=(1, 0.5, 0),
        red=(0.8, 0, 0),
        white=(1, 1, 1),
        lens=(0.9, 0.95, 1),
        chrome=(0.8, 0.8, 0.8),
    )
    ims = []
    for t, L in zip(T_, D):
        m = [(q[0], s[4], col.get(s[1], (0.3, 0.3, 0.3))) for q, s in zip(L, S)]
        mx = max(np.abs(q[0] - s[2]).max() for q, s in zip(L, S))
        row = [
            ras.draw(m, np.array(e, float), np.array(a, float), f, 560, 340)
            for e, a, f in (
                ((2.6, 1.7, 5.2), (0, 0.6, 1.5), 32),
                ((-3.0, 1.3, 4.6), (0, 0.6, 1.4), 32),
                ((0, 1.0, 6.5), (0, 0.6, 1.5), 24),
            )
        ]
        cv2.putText(row[0], "%.2f max %.2f" % (t, mx), (6, 18), 0, 0.5, (255, 255, 255), 1)
        ims.append(np.hstack(row))
    cv2.imwrite(ROOT + "out/deuk.jpg", np.vstack(ims), [1, 90])
    print("%.1fs" % (time.time() - t0))
