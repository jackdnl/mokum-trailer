"""vis.py: a fish comes down with the water and slaps on the street, on the beats of the music; the heron has it (shot s12).
Times are car time: 48 frames of the film to a second. `vis.py out.jpg f1,f2..` draws a quick sketch of the choreography."""

import sys
import numpy as np, dier
from shots import HER, LEFT, D, UP, sm, Ry, Rx, Rz

at = lambda f: 4.35 + f / 48.0
LAND, HOP, LAST, GRAB = at(20), at(30), at(37), at(40)
SIZE = 0.50
GRIP = np.array([0, 0, -0.15]) * SIZE  # it is held just behind the head
yaw = lambda g: float(np.arctan2(-g[0], -g[2]))
WH = (Ry(yaw(-LEFT)), HER)  # the heron stands here
# ---- the bird ----------------------------------------------------------------------------------------------------------------
PIVOT = {
    24: (-0.04, 0.44, 0.02),
    25: (-0.04, 0.30, 0.05),
    26: (-0.045, 0.03, 0.05),
    27: (-0.045, 0.012, 0.02),
    28: (0.04, 0.44, 0.02),
    29: (0.04, 0.30, 0.05),
    30: (0.045, 0.03, 0.05),
    31: (0.045, 0.012, 0.02),
}


def slerp(A, B, k):
    R = B @ A.T
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    a = np.arccos(c)
    if a < 1e-6:
        return A
    x = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(a))
    a *= k
    K = np.array([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]])
    return (np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K) @ A


_piv = None


def pivots():
    """a joint for every bone: the end of its vertices nearest to the trunk"""
    global _piv
    if _piv is None:
        b = dier.Beast("dier-reiger")
        _piv = np.zeros((48, 3))
        r = b.p + [0, 0.95, 0]
        for j in range(48):
            m = ((b.J == j) & (b.W > 0.5)).any(1)
            _piv[j] = r[m].mean(0) if m.any() else [0, 0.5, 0]
        for j, c in PIVOT.items():
            _piv[j] = c
        for j, c in {
            13: (0, 0.56, -0.13),
            14: (0, 0.58, -0.20),
            15: (0, 0.64, -0.21),
            16: (0, 0.70, -0.20),
            17: (0, 0.76, -0.20),
            18: (0, 0.81, -0.20),
            19: (0, 0.83, -0.21),
            22: (0, 0.83, -0.22),
            23: (0, 0.83, -0.21),
            47: (0, 0.83, -0.21),
        }.items():
            _piv[j] = c
        _piv = _piv - [0, 0.95, 0]
    return _piv


def mingle(A, B, k):
    """from pose A to pose B with whole bones: rotation on the arc, joints in a straight line"""
    if k <= 0:
        return A.copy()
    if k >= 1:
        return B.copy()
    C = pivots()
    M = np.zeros_like(A)
    for j in range(48):
        if abs(np.linalg.det(A[j, :, :3])) < 1e-6 or abs(np.linalg.det(B[j, :, :3])) < 1e-6:
            M[j] = A[j] * (1 - k) + B[j] * k
            continue
        R = slerp(A[j, :, :3], B[j, :, :3], k)
        p = (A[j, :, :3] @ C[j] + A[j, :, 3]) * (1 - k) + (B[j, :, :3] @ C[j] + B[j, :, 3]) * k
        M[j, :, :3] = R
        M[j, :, 3] = p - R @ C[j]
    return M


def foot(M, j=27):
    c = np.array([-0.045, 0.0, 0.02]) * (1 if j == 27 else [-1, 1, 1]) - [0, 0.95, 0]
    return M[j, :, :3] @ c + M[j, :, 3]


_side = None


def side():
    """the foot it stands on while it rests"""
    global _side
    if _side is None:
        M = dier.rows("reiger-rust", 1.0)
        _side = 27 if foot(M, 27)[1] < foot(M, 31)[1] else 31
    return _side


def bird(t):
    f = (t - 4.35) * 48
    look = 0.74 * sm(t, at(1), at(9))
    A = dier.turn(
        dier.one_leg(t + 5, 0.85 + 0.15 * sm(t, at(0), at(9))),
        look,
        0.20 - 0.25 * sm(t, at(2), at(10)),
    )
    k = sm(t, at(21), at(27))
    if k <= 0:
        return A
    tau = (
        0.3 + 0.78 * sm(t, at(22), at(35))
        if f < 36
        else 1.08 + 0.107 * min(1, (f - 36) / 4) ** 1.5
        if f < 40
        else 1.187
    )
    B = dier.rows("reiger-steek", tau)
    if f >= 40:
        u = sm(t, at(40), at(43))
        B = mingle(B, dier.rows("reiger-steek", 1.54 + 0.44 * sm(t, at(40.8), at(50.5))), u)
        q = sm(t, at(43), at(52))
        if q > 0:
            B = dier.turn(B, -0.38 * q, 0.16 * q)
    s = side()
    B = B.copy()
    d = foot(A, s) - foot(B, s)
    B[:, :, 3] += [d[0], 0, d[2]]
    return mingle(A, B, k)


def beak(t):
    """the upper bill as a rigid frame in the world: 4x4"""
    M = bird(t)[19]
    X = np.eye(4)
    X[:3, :3] = M[:, :3]
    X[:3, 3] = M[:, 3] + [0, 0.95, 0] - M[:, :3] @ [0, 0.95, 0]
    W = np.eye(4)
    W[:3, :3] = WH[0]
    W[:3, 3] = WH[1]
    return W @ X


def bill(t, back=0.045):
    """the point between the two halves of the bill, a little behind the tip"""
    M = bird(t)
    u = (
        M[19, :, :3] @ (np.array([0, 0.836, -0.437 + back]) - [0, 0.95, 0])
        + M[19, :, 3]
        + [0, 0.95, 0]
    )
    l = (
        M[22, :, :3] @ (np.array([0, 0.833, -0.437 + back]) - [0, 0.95, 0])
        + M[22, :, 3]
        + [0, 0.95, 0]
    )
    return WH[0] @ ((u + l) / 2) + WH[1], np.linalg.norm(u - l)


# ---- the fish ----------------------------------------------------------------------------------------------------------------
_f = []


def fish():
    if not _f:
        _f.append(dier.Beast("dier-voorn"))
    return _f[0]


def bend(t):
    c = lambda a, b: np.cos(np.pi * np.clip((t - a) / (b - a), 0, 1))
    if t < LAND:
        return 0.24 * np.cos(2 * np.pi * 4.4 * (t - LAND))
    if t < HOP:
        return 0.24 * c(LAND, HOP)
    if t < LAST:
        return -0.24 * c(HOP, LAST)
    if t < GRAB:
        return 0.24 * np.cos(2 * np.pi * (t - LAST) * 3.0)
    u = t - GRAB
    return 0.24 * np.cos(2 * np.pi * 3.0 * (GRAB - LAST) + 2 * np.pi * 5.6 * u) * np.exp(-u * 1.1)


def body(t, p, n):
    """the roach in its own space (nose -z), bent sideways, fins flat, half size"""
    b = bend(t)
    z = p[:, 2] / 0.33
    x = p[:, 0]
    x = np.sign(x) * (np.minimum(abs(x), 0.05) + 0.3 * np.maximum(abs(x) - 0.05, 0))
    q = np.stack([x + b * 0.33 * (z * z - 0.36), p[:, 1] - 0.02, p[:, 2]], 1)
    s = 2 * b * z
    m = n.copy()
    m[:, 2] -= s * n[:, 0]
    return q * SIZE, m / np.linalg.norm(m, axis=1, keepdims=True)


ROLF, ROL = (
    [20, 22, 26, 30, 32, 35, 37, 40],
    [34, 42, 64, 38, 44, 62, 46, 50],
)  # it rocks on its belly edge, so that we see its flank and its tail
LIE = lambda nose: np.stack(
    [UP, np.cross(-nose, UP), -nose], 1
)  # on its side: columns = sideways, back, tail


def lying(t):
    """turn and place on the street (the lowest point touches it, or hangs over it during a hop)"""
    a = np.radians(np.interp((t - 4.35) * 48, [0, 20, 30, 37, 60], [-10, -10, 16, -14, -14]))
    nose = -LEFT * np.cos(a) + D * np.sin(a)
    R = LIE(nose)
    if t < LAND:
        s = LAND - t
        R = R @ Rx(12.5 * s) @ Rz(2.6 * s)
    return R @ Rz(-np.radians(np.interp((t - 4.35) * 48, ROLF, ROL)))


G0 = None


def place(t):
    global G0
    if G0 is None:
        G0 = bill(GRAB)[0] * [1, 0, 1] + UP * HER[1]
    if t < GRAB:
        R = lying(t)
        p, n = body(t, *fish().pose(dier.rows("karper-zwem", t * 1.5)))
        low = (p @ R.T)[:, 1].min()
        off = D * 0.20 * (1 - sm(t, LAND, LAST)) + (-LEFT) * (0.05 * (1 - sm(t, LAND, HOP)))
        if t < LAND:
            s = LAND - t
            h = 6.0 * s - 4.905 * s * s
            off = off + D * 4.4 * s - LEFT * 0.9 * s
            low = low * max(0, 1 - s / 0.05) - (0.0 if s < 0.05 else 0.0)
        elif t < HOP:
            h = 4.905 * (t - LAND) * (HOP - t)
        elif t < LAST:
            h = 4.905 * (t - HOP) * (LAST - t)
        else:
            h = 0.0
        return R, G0 - (R @ GRIP) * [1, 0, 1] * (1 if t >= LAND else 0) - (
            LIE(-LEFT * np.cos(np.radians(-10)) + D * np.sin(np.radians(-10))) @ GRIP
        ) * [1, 0, 1] * (0 if t >= LAND else 1) + off + UP * (h - low + 0.004)
    # held behind the head: it hangs from the bill, twists its flank to us, swings and beats its tail
    u = (t - GRAB) * 48
    X = (beak(t) @ np.linalg.inv(beak(GRAB)))[:3, :3]
    R0, o0 = place(GRAB - 1e-6)
    sw = -0.42 * np.sin(2 * np.pi * u / 17.0) * np.exp(-u * 0.055) * min(1, u / 3.0)
    R = axis(D, sw) @ X @ R0 @ Rz(-np.radians(TWIST) * sm(t, at(42), at(50)))
    c, _ = bill(t)
    d = o0 + R0 @ GRIP - bill(GRAB)[0]
    return R, c + d * max(0, 1 - u / 2.5) - R @ GRIP


def axis(x, a):
    K = np.array([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


TWIST = 38.0


def drops(seed=4):
    """water that the slaps throw up, and what drips from the bill: times, places, speeds, radii"""
    g = np.random.default_rng(seed)
    T = []
    P = []
    V = []
    R_ = []
    for t0, n, v in ((LAND, 150, 1.0), (HOP, 70, 0.62), (LAST, 40, 0.45), (GRAB, 46, 0.55)):
        o = place(t0 + 1e-4)[1]
        a = g.random(n) * 6.28
        r = g.uniform(0.25, 1.7, n) * v
        T.append(np.full(n, t0))
        P.append(
            o * [1, 0, 1]
            + UP * (HER[1] + 0.012)
            + (LEFT * np.cos(a)[:, None] + D * np.sin(a)[:, None])
            * g.uniform(0.02, 0.12, n)[:, None]
        )
        V.append(
            (LEFT * np.cos(a)[:, None] + D * np.sin(a)[:, None]) * r[:, None]
            + UP * (g.uniform(0.5, 2.7, n) * v)[:, None]
        )
        R_.append(np.clip(g.lognormal(np.log(0.0017), 0.45, n), 0.0006, 0.0045))
    n = 60
    t = at(41) + (at(60) - at(41)) * g.random(n)
    Q = [place(x) for x in t]
    T.append(t)
    P.append(
        np.array(
            [o + R @ np.array([0, g.uniform(-0.03, 0.02), g.uniform(-0.15, 0.16)]) for R, o in Q]
        )
    )
    V.append(g.normal(0, 0.22, (n, 3)) + LEFT * 0)
    R_.append(g.uniform(0.0010, 0.0024, n))
    return np.concatenate(T), np.concatenate(P), np.concatenate(V), np.concatenate(R_)


_d = []


def water(t):
    if not _d:
        _d.append(drops())
    T, P, V, r = _d[0]
    a = t - T
    ok = (a > 0) & (a < 0.8)
    p = P[ok] + V[ok] * a[ok, None] - UP * 4.905 * (a[ok] ** 2)[:, None]
    up = p[:, 1] > HER[1] + 0.002
    return p[up], (V[ok] - UP * 9.81 * a[ok, None])[up], r[ok][up]


def put(C, tt, group=1):
    from clips import put_beast, I3
    import plens

    k = len(C.mats)
    put_beast(
        C,
        fish(),
        tt,
        lambda t: (dier.rows("karper-zwem", t * 1.5), 0.0, 0.0),
        place,
        group=group,
        warp=body,
    )
    for m in C.mats[k:]:
        m.update(cc=1.0, cr=0.06, cior=1.33)
    w = C.mat(a=[0.9, 0.94, 0.95], r=0.02, cc=1.0, cr=0.0, cior=1.333, dt=0.5)
    for f, (a, b) in enumerate(tt):
        p, v, r = water(a)
        if len(p):
            V, nn, tr, V2 = plens.octa(C, p, v, r, 0, b - a, 1)
            C.rec(f, C.mesh(V, nn, None, tr, p2=V2, n2=nn), w, (I3, np.zeros(3)), group=group)


def sketch(out, F, w=640, h=360, zoom=1.0):
    import ras, cv2, shots
    from kits import lin, prints_

    b = dier.Beast("dier-reiger")
    I = []

    def skin(q):
        P = prints_(q.name)
        uv = q.d["uv"]
        t = q.d["tri"]
        l = q.d["layer"][t[:, 0]].astype(int)
        col = np.zeros((len(t), 3))
        for j in np.unique(l):
            im = P[min(j, len(P) - 1)][0]
            u = uv[t[l == j]].mean(1)
            col[l == j] = (
                im[
                    (np.clip(u[:, 1] % 1, 0, 0.999) * im.shape[0]).astype(int),
                    (np.clip(u[:, 0] % 1, 0, 0.999) * im.shape[1]).astype(int),
                    :3,
                ][:, ::-1]
                / 255.0
            )
        return t, col

    tb, cb = skin(b)
    tf, cf = skin(fish())
    q = np.array(
        [HER + LEFT * x + D * y + UP * 0.0 for x, y in ((-3, -2.4), (3, -2.4), (3, 3), (-3, 3))]
    )
    for f in F:
        t = at(f)
        c = shots.s12(f, 60, t)
        p, _ = b.pose(bird(t))
        p = p @ WH[0].T + WH[1]
        R, o = place(t)
        v, _ = body(t, *fish().pose(dier.rows("karper-zwem", t * 1.5)))
        v = v @ R.T + o
        im = ras.draw(
            [
                (p, tb, cb * 1.2),
                (v, tf, cf * 1.4),
                (q, np.array([[0, 2, 1], [0, 3, 2], [0, 1, 2], [0, 2, 3]]), (0.30, 0.29, 0.28)),
            ],
            c["e"],
            c["a"],
            c["fov"] / zoom,
            w,
            h,
            ss=2,
        )
        cv2.putText(im, f"f{f}", (6, 20), 0, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        I.append(im)
    while len(I) % 3:
        I.append(I[-1] * 0)
    cv2.imwrite(out, np.vstack([np.hstack(I[j : j + 3]) for j in range(0, len(I), 3)]), [1, 90])


if __name__ == "__main__":
    print(
        "foot",
        side(),
        "bill at the grab",
        np.round(bill(GRAB)[0] - HER, 3),
        "open %.3f" % bill(GRAB)[1],
        "at the end",
        np.round(bill(at(59))[0] - HER, 3),
        "open %.3f" % bill(at(59))[1],
    )
    sketch(sys.argv[1], [float(x) if "." in x else int(x) for x in sys.argv[2].split(",")])
