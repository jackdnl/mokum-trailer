"""wrak.py : what falls into the canal. Bikes and railing pieces of the crash run get water drag once they are in; writes
sim/lang-nat.npz (new poses) and sim/lang-puin.bin (points with their speed for the water solver, clock 0 = T0)."""

import sys
from crash import *
import os

T0 = float(os.environ.get("T0W", "3.80"))


def main():
    tr = Track("lang")
    dt = tr.dt
    nf = tr.nf
    W0 = E0 + O
    P = np.array(tr.p, float) + O
    Q = np.array(tr.q, float)
    V = np.array(tr.v, float)
    Wa = np.array(tr.w, float)
    names = tr.names
    h = lambda p: (p - W0) @ UP
    groups = {}
    for i, n in enumerate(names):
        if n.startswith("fiets"):
            groups.setdefault(n.rstrip("FR"), []).append(i)
        elif n.startswith("bar"):
            groups.setdefault(".".join(n.split(".")[:2]), []).append(i)
        elif n.startswith("post"):
            groups.setdefault(n, []).append(i)
    mv = np.abs(P[-1] - P[0]).max(1) > 0.05
    rec = []
    wet = {}
    for g, ids in groups.items():
        ids = [i for i in ids if mv[i]]
        if not ids:
            continue
        # split into pieces that still hang together when they get wet
        left = list(ids)
        parts = []
        while left:
            a = [left.pop(0)]
            grow = True
            while grow:
                grow = False
                for j in list(left):
                    k = nf - 1
                    c = [
                        np.abs(
                            np.linalg.norm(P[int(4.2 / dt), i] - P[int(4.2 / dt), j])
                            - np.linalg.norm(P[0, i] - P[0, j])
                        )
                        for i in a
                    ]
                    if min(c) < 0.22:
                        a.append(j)
                        left.remove(j)
                        grow = True
            parts.append(a)
        for a in parts:
            c = P[:, a].mean(1)
            n = (c - W0) @ N
            y = h(c)
            ok = (n > 0.1) & (y < WATER - 0.02)
            if not ok.any():
                continue
            k = int(np.argmax(ok))
            bike = g.startswith("fiets")
            cd = 6.5 if bike else 5.0
            v0 = V[k, a].mean(0)
            w0 = Wa[k, a].mean(0)
            s0 = np.linalg.norm(v0)
            vh = v0 / max(s0, 1e-6)
            term = 0.75 if bike else 1.1
            for m in range(k + 1, nf):
                u = (m - k) * dt
                d = vh * np.log1p(cd * s0 * u) / cd + np.array([0, -1, 0]) * term * (
                    u - (1 - np.exp(-4 * u)) / 4
                )
                bed = BED + 0.25 - WATER
                dy = max(d[1], bed)
                d = np.array([d[0], dy, d[2]])
                an = np.linalg.norm(w0)
                th = an * (1 - np.exp(-7 * u)) / 7
                ax = w0 / max(an, 1e-9)
                R = rotv(ax, th)
                for i in a:
                    P[m, i] = c[k] + d + R @ (P[k, i] - c[k])
                    Q[m, i] = qfrom(R @ qmat(Q[k, i]))
            wet[g] = wet.get(g, []) + [round(k * dt, 3)]
    V2 = np.zeros_like(P)
    V2[1:-1] = (P[2:] - P[:-2]) / (2 * dt)
    # points for the solver
    rng = np.random.default_rng(2)
    pts = {}
    for i, n in enumerate(names):
        if not mv[i]:
            continue
        if n.startswith("bar"):
            L = POST / 5
            pts[i] = (np.array([[0, 0, z * L] for z in (-0.33, 0, 0.33)]), 0.0055 * 2)
        elif n.startswith("post"):
            pts[i] = (np.array([[0, y, 0] for y in (-0.4, -0.15, 0.1, 0.4)]), 0.016)
        elif n[-1] in "FR" and n.startswith("fiets"):
            a = np.arange(12) / 12 * 2 * np.pi
            pts[i] = (np.stack([0 * a, 0.33 * np.cos(a), 0.33 * np.sin(a)], 1), 0.012)
        elif n.startswith("fiets"):
            pts[i] = (
                np.array(
                    [
                        [0, 0.0, 0.05],
                        [0, 0.28, -0.42],
                        [0, -0.18, 0.0],
                        [0, 0.25, 0.3],
                        [0, 0.36, 0.32],
                        [0.25, 0.45, -0.35],
                        [-0.25, 0.45, -0.35],
                        [0, 0.1, 0.55],
                        [0, 0.05, -0.25],
                        [0, -0.3, 0.05],
                    ]
                ),
                0.022,
            )
    out = []
    k0 = int(round(T0 / dt))
    M = np.stack([N, UP, -T])
    for m in range(k0, nf):
        for i, (q, ar) in pts.items():
            y = P[m, i] @ UP
            if y > WATER + 0.9 or y < WATER - 1.2 or (P[m, i] - W0) @ N < -0.3:
                continue
            p = q @ qmat(Q[m, i]).T
            w_ = Wa[m, i] * (1 if m * dt < 9 else 0)
            X = (p + P[m, i] - W0) @ M.T
            v = V2[m, i] @ M.T
            for x in X:
                out.append((m * dt - T0, *x, *v, ar))
    a = np.array(out, "<f4")
    a[:, 2] += 0
    a.tofile(ROOT + "sim/lang-puin.bin")
    np.savez(ROOT + "sim/lang-nat.npz", p=(P - O).astype("f4"), q=Q.astype("f4"))
    print(
        "records",
        len(a),
        "groups in water",
        {k: v for k, v in sorted(wet.items(), key=lambda q: min(q[1]))},
    )


def rotv(ax, th):
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


if __name__ == "__main__":
    main()
