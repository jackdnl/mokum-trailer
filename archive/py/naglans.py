"""naglans.py : a lens keeps some of the glow for a moment after the sun has left the picture. The glow of the renderer only knows what is inside
the picture, so in s04 and s09b it went out within two frames. The shape is fitted on the last frames that still have the sun (or its mirror
image) in them; here it follows the sun out of the picture and fades in a third of a second. Used by post.py before the grade."""

import numpy as np

COL = np.array([1.26, 1.0, 0.73])
NA = dict(
    s04=dict(
        w={
            12: 0.28,
            13: 0.90,
            14: 0.80,
            15: 0.69,
            16: 0.58,
            17: 0.47,
            18: 0.36,
            19: 0.26,
            20: 0.17,
            21: 0.09,
            22: 0.04,
        },
        sun=(198, 166),
        mir=(141, 387),
    ),  # strength and reach in pixels
    s09b=dict(
        w={13: 0.62, 14: 0.88, 15: 0.76, 16: 0.62, 17: 0.48, 18: 0.35, 19: 0.23},
        sun=(153, 257),
        mir=(19, 127),
    ),
)


def place(name, i, D, W=1920, H=1080):
    """where a direction falls in the picture, also outside it"""
    from shots import state, UP

    c = state(name, i)[1]
    e, a = c["e"], c["a"]
    f = a - e
    f = f / np.linalg.norm(f)
    r = np.cross(f, UP)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    z = D @ f
    h = np.tan(np.radians(c["fov"] / 2))
    return (0.5 + D @ r / z / h / (W / H) / 2) * W, (0.5 - D @ u / z / h / 2) * H


def veil(im, name, i):
    """im: RGB 0..1 as rendered"""
    q = NA.get(name)
    if not q or i not in q["w"]:
        return im
    from film import SUN

    H, W = im.shape[:2]
    y, x = np.mgrid[0:H, 0:W].astype("f4")
    v = 0
    for (A, R), D in ((q["sun"], SUN), (q["mir"], SUN * [1, -1, 1])):
        X, Y = place(name, i, D, W, H)
        v = v + A * np.exp(-np.hypot(x - X, y - Y) / R)
    return (1 - (1 - im) * (1 - np.clip((v * q["w"][i] / 255)[..., None] * COL, 0, 0.95))).astype(
        "f4"
    )
