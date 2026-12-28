"""shots.py: the whole trailer: per shot the length, the clock, the camera, the heron and what is in it. 24 frames a second.
The cut follows a waltz: a beat is 10 frames, a bar 30, the film 37 bars. Lengths are in beats.
Quay frame (n,y,t): n over the water, t north along the quay. Car clock: railing 3.33 s, edge 3.48, water 4.10."""

import sys
from film import *
import dier

FPS = 24
D = N * 0.7009 + T * 0.7133
LEFT = -N * 0.7133 + T * 0.7009  # the way the car goes, and its left
_c = np.hypot(SUN[0], SUN[2]) / 1.333
SUNW = np.array(
    [
        SUN[0] / np.hypot(SUN[0], SUN[2]) * _c,
        np.sqrt(1 - _c * _c),
        SUN[2] / np.hypot(SUN[0], SUN[2]) * _c,
    ]
)  # to the sun, below the surface


def sm(t, a, b):
    return float(ease((t - a) / (b - a)))


# ---- the car before the crash: it aims at the heron and swerves in the last second -------------------------------------------
class Drive(Crash):
    ST, BEND, A0, A1 = (
        -0.99,
        1.7,
        2.08,
        2.80,
    )  # it follows the street (2.4 degrees off the simulated line, crossing it at BEND), swerves from A0 to A1

    def __init__(s, name="lang", swerve=True):
        super().__init__(name)
        s.sw = swerve
        f = f"{ROOT}sim/{name}-nat.npz"
        if os.path.exists(f):
            d = np.load(f)
            s.tr.p = d["p"]
            s.tr.q = d["q"]  # bikes and rails with water drag

    def off(s, t):
        """metres to the left of the simulated line"""
        if t < s.A0:
            return -s.ST * (t - s.BEND)
        if t >= s.A1:
            return 0.0
        h = s.A1 - s.A0
        u = (t - s.A0) / h
        x = -s.ST * (s.A0 - s.BEND)
        v = -s.ST * h
        return x * (1 - u * u * u * (10 - 15 * u + 6 * u * u)) + v * (
            u - 6 * u**3 + 8 * u**4 - 3 * u**5
        )

    def raw(s, t):
        if t < 0.8:  # before the simulation settles: straight back along the street at 23.6 m/s
            R, p = super().carpose(0.8)
            return R, p - D * 23.6 * (0.8 - t)
        return super().carpose(t)

    def carpose(s, t):
        R, p = s.raw(t)
        if not s.sw or t >= s.A1 + 0.01:
            return R, p
        h = 0.004
        o = s.off(t)
        v = (s.off(t + h) - s.off(t - h)) / (2 * h)
        acc = (s.off(t + h) - 2 * o + s.off(t - h)) / h / h * sm(t, s.A0 - 0.3, s.A0 + 0.1)
        psi = np.arctan2(-v, 24.0) * (
            1 + 0.15 * sm(t, s.A0, s.A0 + 0.2) * (1 - sm(t, s.A1 - 0.2, s.A1))
        )
        roll = acc * 0.0085
        c = CG
        Q = Ry(-psi)
        shake = 0.0035 * np.sin(t * 71) + 0.0025 * np.sin(t * 113 + 1)
        R2 = Q @ R @ Rz(roll) @ Rx(0.0035 * np.sin(t * 47) + 0.004 * np.sin(t * 23))
        return R2, p + LEFT * o + UP * shake + Q @ R @ c - R2 @ c

    def wheel(s, j, t):
        if t < 0.8:
            R, o = super().wheel(j, 0.8)
            return R @ Rx(-(0.8 - t) * 23.6 / 0.31), o
        R, o = super().wheel(j, t)
        if s.sw and t < s.A1:
            h = 0.01
            acc = (s.off(t + h) - 2 * s.off(t) + s.off(t - h)) / h / h
            roll = acc * 0.0085
            o = o + [0, -roll * o[0], 0]
            if j < 2:
                R = Ry(np.clip(acc * 0.010, -0.35, 0.35)) @ R
        return R, o


# ---- the heron -------------------------------------------------------------------------------------------------------------
P0 = Drive("lang").carpose(2.84)[1]
HER = P0 * [1, 0, 1] + UP * (ROAD + 0.012) + LEFT * 1.62
HYAW = float(np.arctan2(D @ np.array([0, 0, 1.0]) * 0 + LEFT[0], LEFT[2]))  # looks across the road


def heron_road(t):
    """the bird in the road at car time t -> (matrices, look, nod): it looks at the car, has seen enough, looks away"""
    l = (
        1.25 * (sm(t, -3.0, -2.55) - sm(t, -1.35, -0.85))
        + 0.30 * sm(t, 1.15, 1.35)
        - 0.30 * sm(t, 2.0, 2.3)
    )
    l += 0.05 * np.sin(t * 1.3)
    n = 0.22 + 0.10 * sm(t, -1.2, -0.9) - 0.05 * sm(t, 1.2, 1.4)
    return dier.one_leg(t + 5, 1.0 - 0.10 * sm(t, -0.9, -0.3)), l, n


def heron_rain(t):
    """after the splash: a long look at the white water, a fish comes down, the heron has it (the acting is in vis.py)"""
    import vis

    return vis.bird(t), 0.0, 0.0


LASTD = None
# ---- shots ------------------------------------------------------------------------------------------------------------------
SH = {}


def shot(name, beats, **k):
    def f(g):
        SH[name] = dict(name=name, n=int(round(beats * 10)), cam=g, **k)
        return g

    return f


def mix(a, b, k):
    return np.asarray(a, float) * (1 - k) + np.asarray(b, float) * k


def cam(e, a, fov, **k):
    return dict(e=np.asarray(e, float), a=np.asarray(a, float), fov=fov, **k)


RT = lambda a, b: lambda i, n: a + (b - a) * i / n  # plain clock from a to b


def dirn(left, up):
    l, u = np.radians(left), np.radians(up)
    return (-T * np.cos(l) + N * np.sin(l)) * np.cos(u) + UP * np.sin(
        u
    )  # degrees left of due south along the canal


S01E = (3.2, -1.42, 33.0)
BLADT = 1.25
BLAD = (3.80, 29.15)  # where and when the leaf lands


@shot(
    "s01",
    12,
    tide=1,
    clock=lambda i, n: i / FPS - 100,
    heron=None,
    bake="s01",
    sets="s01",
    note="mirror, leaf, tilt up",
)
def s01(i, n, t):
    k = ease((i / FPS - 2.05) / 2.4)
    e = w(*S01E)
    return cam(e, e + dirn(10.6 - 0.6 * (1 - k), -12.4 + 17.6 * k) * 30, 22 + 6 * k, ex=2.8)


@shot(
    "s02", 9, clock=RT(-3.95, -0.2), heron=heron_road, note="heron on one leg, car out of the sun"
)
def s02(i, n, t):
    u = i / n
    h = HER
    return cam(
        h + D * (7.4 - 1.0 * u) + LEFT * 0.22 + UP * 0.20,
        h + UP * (0.655 - 0.05 * u) - LEFT * (0.30 + 0.05 * u),
        12.0,
        lens=0.011,
    )


@shot("s03", 4, clock=RT(0.10, 1.767), heron=None, note="wheel, spray")
def s03(i, n, t):
    R, p = C0.carpose(t)
    k = i / n
    j = 0.007 * np.array([np.sin(t * 61), np.sin(t * 83 + 1), np.sin(t * 47 + 2)])
    return cam(
        R @ (np.array([1.75 - 0.25 * k, 0.36, -4.5 + 0.5 * k]) + j) + p,
        R @ np.array([0.30, 0.62, 0.0]) + p,
        40,
        ex=2.9,
    )


@shot(
    "s04",
    4,
    tide="los",
    clock=RT(0.80, 2.467),
    heron=None,
    note="from the bridge: the canal, then a whip pan with the car",
)
def s04(i, n, t):
    R, p = C0.carpose(t - 0.03)
    k = i / n
    q = p + UP * 0.55 + D * 1.2 * k
    f = w(-46, -0.2, -50)
    u = ease(k / 0.35)
    return cam(
        w(-8.6, 2.75, -22.6), q * u + (f * 0.45 + q * 0.55) * (1 - u), mix(20, 25, ease(k)), ex=3.6
    )


@shot(
    "s05",
    3,
    clock=RT(1.13, 2.38),
    heron=heron_road,
    fill=0.9,
    take=dict(bloom=0.026),
    note="heron head, headlights in the eye",
)
def s05(i, n, t):
    h = HER + UP * 0.845 - LEFT * 0.20
    return cam(
        h + D * (1.55 - 0.10 * i / n) - LEFT * 0.10 - UP * 0.10,
        h - LEFT * 0.06 - UP * 0.012,
        10.0,
        lens=0.0055,
    )


@shot(
    "s06",
    3,
    clock=RT(1.44, 2.64),
    heron=heron_road,
    take=dict(shut=0.5),
    note="the bonnet camera, as in the game: the bird grows, then swings away",
)
def s06(i, n, t):
    R, p = C0.carpose(t)
    k = ease(i / n)
    j = 0.004 * np.array([np.sin(t * 61), np.sin(t * 83 + 1), 0])
    e = R @ (np.array([0.0, 1.14, 0.74]) + j) + p
    d = R @ np.array([0.0, 0.0, 1.0]) - UP * np.tan(np.radians(2.5 + 1.9 * k))
    d /= np.linalg.norm(d)
    fl = d * [1, 0, 1]
    h = (HER - e) * [1, 0, 1]
    q = 0.85 * (1 - sm(t, 2.15, 2.55))
    d = (fl / np.linalg.norm(fl) * (1 - q) + h / np.linalg.norm(h) * q) * np.linalg.norm(
        fl
    ) + UP * d[1]
    return cam(e, e + d * 8, 34 - 10 * k, ex=2.8, lens=0.003, focus=float(np.linalg.norm(HER - e)))


@shot(
    "s07",
    2,
    clock=RT(2.2, 3.033),
    heron=heron_road,
    rubber=1,
    fill=0.9,
    mist=0.45,
    note="low by the legs, car passes",
)
def s07(i, n, t):
    k = ease(i / n)
    return cam(
        HER + D * (1.75) + UP * 0.20 - LEFT * 0.10,
        HER - D * 1.0 + UP * 0.42 - LEFT * mix(0.55, 0.95, k),
        50,
        lens=0.005,
        focus=2.1,
    )


@shot(
    "s08",
    2,
    clock=RT(2.462, 3.295),
    heron=heron_road,
    rubber=1,
    fill=0.9,
    glas=1,
    take=dict(bloom=0.026),
    note="through the railing: slide and hit",
)
def s08(i, n, t):  # camera and car rush at the same railing from both sides
    k = i / n
    q = k**1.6
    e = mix(w(6.4, 1.50, 4.6), w(3.30, 1.05, 1.20), q)
    return cam(
        e,
        mix(w(-3.6, 0.95, -3.7), w(-1.15, 0.90, -2.15), q),
        mix(17, 27, q),
        lens=0.0055 * (1 - 0.4 * q),
        focus=mix(np.linalg.norm(e - w(0.4, 0.5, 0.4)), np.linalg.norm(e - w(-0.6, 0.5, -1.6)), q),
    )


def jolt(c, i, *H):
    """the camera feels a blow: H = (frame, degrees, swings a second, seconds until it has died down to a third)"""
    e, a = c["e"], c["a"]
    d = a - e
    L = np.linalg.norm(d)
    r = np.cross(d / L, UP)
    r /= np.linalg.norm(r)
    u = np.cross(r, d / L)
    x = y = 0.0
    for f, g, hz, tau in H:
        s = (i - f) / FPS
        if s > 0:
            k = np.radians(g) * np.exp(-s / tau)
            y += k * np.sin(2 * np.pi * hz * s)
            x += 0.55 * k * np.sin(2 * np.pi * hz * 0.81 * s + 0.4) * min(1, s * 12)
    return {**c, "a": a + (r * x + u * y) * L}


WET = ((10.4, 0.36, 5.4, 0.33),)  # nose into the water
IRIS = lambda i: mix(
    2.4, 1.60, ease((i - 13) / 18)
)  # the lens stops down when the splash stands against the sun


@shot(
    "s09",
    2,
    tide="los",
    clock=RT(3.27, 3.41),
    heron=None,
    glas=1,
    fill=1.0,
    dust=0.40,
    take=dict(shut=0.45),
    note="impact, along the quay: bicycles, bottles, railing",
)
def s09(i, n, t):
    k = i / 40
    return jolt(
        cam(
            w(2.05, 0.30, -4.3 + 0.25 * k),
            w(-0.25, 0.74, -0.35 + 0.35 * k),
            43,
            lens=0.007,
            ex=2.85,
        ),
        i,
        (4, 0.16, 4.2, 0.25),
        (9, 0.40, 3.7, 0.42),
    )


@shot(
    "s09b",
    2,
    clock=RT(3.37, 3.53),
    heron=None,
    glas=1,
    fill=1.7,
    fillpos=(19, 2.5, 17),
    fillto=(2.0, 0.5, 0.4),
    fillsize=7.0,
    kick=[((6.4, -1.75, 3.4), (2.2, 0.35, 0.6), 1.1, 1.5)],
    dust=0.40,
    take=dict(shut=0.4),
    note="the nose comes at us, one lamp left; then silence",
)
def s09b(i, n, t):
    R, p = C0.carpose(t - 0.006)
    q = R @ np.array([0, 0.55, 1.7]) + p
    e = w(3.42, 0.02, 0.33)
    return jolt(
        cam(
            e,
            q * [1, 0, 1] + UP * (0.79 + 0.05 * i / n),
            50,
            lens=0.0045,
            focus=float(np.linalg.norm(R @ np.array([-0.1, 0.5, 2.25]) + p - e)),
        ),
        i,
        (0, 0.22, 3.7, 0.30),
        (13.5, 0.16, 3.2, 0.35),
    )


def ramp(*K):
    """clock through (second of the shot, car time) points, monotone cubic"""
    X = np.array([k[0] for k in K], float) * FPS
    Y = np.array([k[1] for k in K], float)
    d = np.diff(Y) / np.diff(X)
    m = np.r_[
        d[0], [0 if a * b <= 0 else 2 * a * b / (a + b) for a, b in zip(d[:-1], d[1:])], d[-1]
    ]

    def f(i, n):
        j = int(np.clip(np.searchsorted(X, i) - 1, 0, len(X) - 2))
        h = X[j + 1] - X[j]
        u = (i - X[j]) / h
        return float(
            Y[j] * (2 * u**3 - 3 * u * u + 1)
            + Y[j + 1] * (3 * u * u - 2 * u**3)
            + m[j] * h * (u**3 - 2 * u * u + u)
            + m[j + 1] * h * (u**3 - u * u)
        )

    return f


@shot(
    "s10",
    6.5,
    tide="los",
    clock=ramp((0, 3.39), (1.0, 3.495), (1.9, 3.64), (2.7083, 3.885)),
    heron=None,
    glas=1,
    dust=0.6,
    fill=1.6,
    fillpos=(21, -0.2, 9),
    fillto=(2.5, 0.6, 0.5),
    fillsize=3.4,
    kick=[((7.2, -1.7, 6.2), (4.2, 0.4, 3.2), 1.1, 1.3)],
    take=dict(shut=0.5),
    note="under the arc, slow, silence, then over our heads",
)
def s10(i, n, t):
    R, p = C0.carpose(t)
    c = p + R @ np.array([0, 0.55, 0.2])
    e = w(4.7, -1.80, 2.5)
    a0 = w(0.1, 0.30, -1.1)
    k = 0.86 * sm(t, 3.30, 3.66)
    d0 = (a0 - e) / np.linalg.norm(a0 - e)
    d1 = (c - e) / np.linalg.norm(c - e)
    d = d0 * (1 - k) + d1 * k
    d /= np.linalg.norm(d)
    m = sm(t, 3.70, 3.88)
    d = d * (1 - m) + np.array(LASTD) * m if LASTD is not None else d
    return cam(e, e + d * 3, 60 - 4 * sm(i / n, 0.1, 0.6), ex=3.0 + 0.35 * sm(t, 3.3, 3.5))


TOP = w(48.4, 86.6, -259.6)  # the top of the Westertoren


@shot(
    "s10b",
    3.5,
    tide="los",
    clock=ramp((0, 3.735), (1.4583, 3.905)),
    heron=None,
    glas=1,
    sets="kalm",
    dust=0.45,
    fill=1.3,
    fillpos=(20, 3, 24),
    fillto=(5, 0.3, 4),
    fillsize=6.0,
    note="the postcard: it hangs over the Prinsengracht, the Westertoren looks on",
)
def s10b(i, n, t):
    k = i / n
    return cam(w(10.0 - 0.25 * k, -1.62, 17.6), w(6.6 - 0.25 * k, -0.45, 3.5), 41, ex=2.7)


@shot(
    "s11",
    7,
    tide=1,
    clock=lambda i, n: 3.78 + 0.32 * min(1, i / 10) + 1.55 * max(0, i - 10) / 60,
    heron=None,
    water=1,
    bake="splash",
    fill=0.8,
    take=dict(shut=0.45, bloom=0.016),
    glas=1,
    note="the splash, against the sun",
)
def s11(i, n, t):
    k = i / n
    return jolt(
        cam(w(21.5, -1.72, 19.5), w(8.6, -0.35 + 0.9 * ease(k * 1.6), 7.4), 27, ex=IRIS(i)), i, *WET
    )


@shot(
    "s12",
    6,
    clock=RT(4.35, 5.6),
    heron=heron_rain,
    na=1,
    water=1,
    rain=1,
    vis=1,
    bake="splash",
    take=dict(shut=0.6),
    glas=1,
    note="heron, a fish comes down",
)
def s12(i, n, t):
    k = i / n
    return cam(
        HER - D * 2.9 + UP * 0.36 + LEFT * 0.35,
        HER + D * 4 + UP * (0.62 + 0.06 * k) - LEFT * 0.35,
        25,
        lens=0.0055,
        focus=2.95,
        ex=2.2,
    )


REST = (
    Ry(
        np.arctan2(
            (N * np.sin(np.radians(101)) + T * np.cos(np.radians(101)))[0],
            (N * np.sin(np.radians(101)) + T * np.cos(np.radians(101)))[2],
        )
    )
    @ Rx(0.035)
    @ Rz(-0.05),
    w(11.4, WATER - 0.05 - 1.43, 14.2),
)  # the car on its heap of bicycles
ROOF = REST[0] @ np.array([0.10, 1.418, -0.30]) + REST[1]
WIELT = 1.745  # the lone wheel leaves the quay


@shot(
    "s13",
    9,
    wier=1,
    clock=lambda i, n: i / FPS + 300,
    heron=None,
    bake="onder",
    sets="onder",
    take=dict(
        dome="../sets/onder.hdr",
        sun_to=[round(float(x), 6) for x in SUNW],
        sun=[4.6, 6.6, 2.4],
        sun_r=0.5,
        contrast=1.12,
        air=[
            0.046,
            0.066,
            0.60,
            64,
            13.0,
            0.45,
            0.55,
            *[round(float(x), 4) for x in w(12.0, -3.4, 15.0)],
            16.0,
            1.21,
            16.0,
        ],
        spp=64,
    ),
    note="under water, no parking",
)
def s13(i, n, t):
    u = i / FPS
    k = ease(u / 4.0)
    return cam(
        w(12.95 - 0.10 * k, -3.93 + 0.02 * np.sin(u * 1.3), 19.75 - 0.42 * k),
        w(12.50, -3.42 - 0.08 * k, 14.2),
        44,
        ex=1.7,
    )


def heron_gap(t):
    """it has not moved; after the plop it looks where the noise came from"""
    q = t - 100
    return dier.one_leg(t - 60, 1.0), -0.95 * sm(q, 2.74, 2.96), 0.20 + 0.22 * sm(q, 2.78, 3.02)


@shot(
    "s14",
    9,
    clock=lambda i, n: i / FPS + 100,
    heron=heron_gap,
    bake="gat",
    sets="s14",
    fill=0.55,
    glas=1,
    note="the gap, a wheel, plop",
)
def s14(i, n, t):
    k = i / n
    e = w(10.4 - 0.2 * k, 1.02, 13.9 - 0.2 * k)
    h = HER + UP * 0.50
    d = h - e
    d /= np.linalg.norm(d)
    r = np.cross(d, UP)
    return cam(e, h - r * 0.62 - UP * 0.40, 6.2, ex=2.5, lens=0.012)


@shot(
    "s15",
    15,
    tide=1,
    clock=lambda i, n: i / FPS + 200,
    heron=None,
    bake="dak",
    sets="s15",
    glas=1,
    note="Friday, 18:30",
)
def s15(i, n, t):
    # it ends where the roof lies in the dark reflection of the houses (red stays red) and both tail lights blink in the picture
    u = i / FPS
    k = ease((u - 2.45) / 3.1)
    q = ROOF - W0
    az = np.radians(46)
    e = mix(w(9.0, -1.86, 19.7), w(q @ N - 5.8 * np.sin(az), 0.0, q @ T + 5.8 * np.cos(az)), k)
    return cam(
        e,
        e + dirn(mix(16.4, 28.0, k), mix(4.2, -13.5, k)) * 20,
        mix(25, 45, k),
        ex=2.9,
        lens=0.007 * (1 - k),
        focus=float(np.linalg.norm(ROOF + UP * 0.5 - e)),
    )


@shot("s16", 12, clock=lambda i, n: -9, heron=None, card=1, note="title")
def s16(i, n, t):
    return cam(w(10, -1.5, 24), w(9, 1, 0), 30)


C0 = Drive("lang")
ORDER = [k for k in SH]
# ---- the vertical cut: pieces of the same timeline (beats a..b of a shot), with cameras of their own, 36 beats = 15 s ------------
VERT = []


def tall(name, of, a, b, **k):
    s = SH[of]
    A, B_ = int(round(a * 10)), int(round(b * 10))

    def f(g):
        SH[name] = {
            **s,
            **dict(
                name=name,
                of=of,
                first=A,
                n=B_ - A,
                cam=g,
                aspect=9 / 16,
                clock=(lambda i, n, A=A, s=s: s["clock"](i + A, s["n"])),
            ),
            **k,
        }
        VERT.append(name)
        return g

    return f


@tall("v1", "s02", 6, 9)
def v1(i, n, t):
    u = i / n
    h = HER
    return cam(
        h + D * (6.6 - 0.7 * u) + LEFT * 0.24 + UP * 0.20,
        h + UP * (0.60 + 0.02 * u) - LEFT * (0.10 + 0.03 * u),
        17.0,
        lens=0.010,
    )


@tall("v2", "s06", 0, 3)
def v2(i, n, t):
    R, p = C0.carpose(t)
    j = 0.004 * np.array([np.sin(t * 61), np.sin(t * 83 + 1), 0])
    h = HER + UP * 0.30
    k = ease(i / n)
    e = R @ (np.array([0.0, 1.14, 0.74]) + j) + p
    return cam(
        e,
        mix(R @ np.array([0.0, 1.55, 14.0]) + p, h + UP * 0.55, 1 - 0.34 * sm(t, 2.10, 2.60))
        - UP * 0.027 * k * np.linalg.norm(h - e),
        45 - 13 * k,
        ex=2.8,
        lens=0.003,
        focus=float(np.linalg.norm(h - e)),
    )


@tall("v3", "s07", 0, 2)
def v3(i, n, t):
    k = ease(i / n)
    return cam(
        HER + D * (2.05) + UP * 0.18 - LEFT * 0.02,
        HER - D * 1.0 + UP * 0.62 - LEFT * mix(0.38, 0.62, k),
        60,
        lens=0.005,
        focus=2.3,
    )


@tall("v4", "s08", 0, 2)
def v4(i, n, t):
    k = i / n
    q = k**1.6
    e = mix(w(6.9, 1.35, 5.5), w(3.30, 1.00, 1.60), q)
    return cam(
        e,
        mix(w(-3.6, 1.35, -3.7), w(-0.95, 1.10, -1.75), q),
        mix(40, 48, q),
        lens=0.0055 * (1 - 0.4 * q),
        focus=mix(np.linalg.norm(e - w(0.4, 0.5, 0.4)), np.linalg.norm(e - w(-0.6, 0.5, -1.6)), q),
    )


@tall("v5", "s09", 0, 2, tide=None)
def v5(i, n, t):
    R, p = C0.carpose(t - 0.012)
    q = R @ np.array([0, 0.55, 1.55]) + p
    q = q * [1, 0, 1] + UP * (0.66 + 0.10 * i / n)
    return jolt(
        cam(w(4.1, 0.42, -3.5), q, 50, lens=0.006, ex=3.0),
        i,
        (4, 0.16, 4.2, 0.25),
        (9, 0.40, 3.7, 0.42),
    )


@tall("v5b", "s09b", 0, 2)
def v5b(i, n, t):
    R, p = C0.carpose(t - 0.006)
    q = R @ np.array([0, 0.55, 1.7]) + p
    e = w(3.45, -0.02, 0.36)
    return jolt(
        cam(
            e,
            q * [1, 0, 1] + UP * (1.13 - 0.04 * i / n),
            74,
            lens=0.0045,
            focus=float(np.linalg.norm(R @ np.array([-0.1, 0.5, 2.25]) + p - e)),
        ),
        i,
        (0, 0.24, 3.7, 0.30),
        (13.5, 0.18, 3.2, 0.35),
    )


@tall("v6", "s10", 4, 6.5)
def v6(i, n, t):
    R, p = C0.carpose(t)
    c = p + R @ np.array([0, 0.55, 0.2])
    e = w(5.6, -1.86, 3.6)
    a0 = w(0.4, 0.55, -0.6)
    k = 0.80 * sm(t, 3.36, 3.66)
    d0 = (a0 - e) / np.linalg.norm(a0 - e)
    d1 = (c - e) / np.linalg.norm(c - e)
    d = d0 * (1 - k) + d1 * k
    return cam(e, e + d * 3, 78, ex=3.0 + 0.35 * sm(t, 3.3, 3.5))


@tall("v6b", "s10b", 0, 3.5)
def v6b(i, n, t):
    k = i / n
    return cam(w(6.0 - 0.12 * k, -1.60, 20.6), w(6.15 - 0.12 * k, 0.55, 3.5), 56, ex=2.7)


@tall("v7", "s11", 0, 7)
def v7(i, n, t):
    k = i / n
    return jolt(
        cam(w(20.6, -1.72, 18.4), w(8.6, 1.35 + 1.5 * ease(k * 1.6), 7.2), 50, ex=IRIS(i)), i, *WET
    )


_tw = None


@tall("v8", "s15", 4, 8)
def v8(i, n, t):
    k = i / n
    e = w(8.5, WATER + 2.72, 19.75 - 0.35 * k)
    return cam(
        e, e + dirn(20.0, -10.4) * 20, 61.5, ex=2.9
    )  # high enough to see the car under the water, both tail lights in the picture


@tall("v9", "s16", 4, 9)
def v9(i, n, t):
    return cam(w(10, -1.5, 24), w(9, 1, 0), 30)


def state(name, i):
    s = SH[name]
    t = s["clock"](i, s["n"])
    return t, s["cam"](i, s["n"], t)


if __name__ == "__main__":
    o = 0
    for k in ORDER:
        s = SH[k]
        print(k, "%5.2f s at %5.2f" % (s["n"] / FPS, o / FPS), s["note"])
        o += s["n"]
    print(
        "total %.2f" % (o / FPS),
        "vertical",
        [(k, SH[k]["n"]) for k in VERT],
        sum(SH[k]["n"] for k in VERT) / FPS,
    )
