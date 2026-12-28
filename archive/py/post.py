"""Picture finishing for both cuts. one() returns BGR frame bytes."""

import sys
import shots, kaart, cv2, os, numpy as np
from kaart import lay, CREAM, out as soft
from kleur import grade
from stil import steady
from naglans import veil
import onderlicht

ROOT = kaart.ROOT
FPS = 24
SAY = dict(
    s01=[("t1828", 0.55, 4.35)],
    s15=[("t1830", 3.05, 6.20)],
    v1=[("t1828", 0.0, 1.20)],
    v8=[("t1830", 0.42, 1.70)],
)  # text, from, until (seconds of the shot)


def captions(im, name, i, n):
    H, W = im.shape[:2]
    tall = H > W
    for key, a, b in SAY.get(name, ()):
        u = i / FPS
        al = min(
            soft((u - a) / (0.25 if tall else 0.45)) if a > 0 else 1.0,
            soft((b - u) / 0.30) if b * FPS < n - 1 else 1.0,
        )
        if al <= 0:
            continue
        L = (
            [
                (key + "/0", 0.052 * W, 0.540 * H, 0.039 * H),
                (key + "/1", 0.052 * W, 0.540 * H + 1.06 * 0.039 * H, 0.039 * H),
            ]
            if tall
            else [(key, 0.058 * W, 0.915 * H, 0.050 * H)]
        )  # upright: two short lines beside the heron, clear of what phones put over the lowest fifth
        sh = np.zeros_like(im)
        for q, x, y, px in L:
            lay(sh, q, x, y, px, np.ones(3), 1.0, 0.0)
        s = cv2.GaussianBlur(sh[..., 0], (0, 0), px * 0.30)
        s = np.clip(s * 1.5, 0, 1)[..., None]
        im *= 1 - 0.50 * al * s
        for q, x, y, px in L:
            lay(im, q, x, y, px, CREAM, al, 0.0)
    return im


_g = None


def grain(im, k, seed):
    """fine grain, strongest in the middle tones; also hides the steps of 8 bits"""
    global _g
    H, W = im.shape[:2]
    if _g is None:
        r = np.random.default_rng(7)
        _g = cv2.GaussianBlur(r.normal(size=(H + 256, W + 256)).astype("f4"), (0, 0), 0.62)
        _g /= _g.std()
    r = np.random.default_rng(seed)
    a, b = r.integers(0, 256, 2)
    L = im.mean(2, keepdims=True)
    return im + _g[a : a + H, b : b + W, None] * k / 255 * (0.45 + 2.2 * L * (1 - L))


def source(name, src, draft):
    """per frame of the shot the picture to use, or None for the card and for what is not there"""
    n = shots.SH[name]["n"]
    d = f"{src}/{name}"
    have = (
        sorted(int(x[:4]) for x in os.listdir(d) if x[:4].isdigit() and x.endswith(".png"))
        if os.path.isdir(d)
        else []
    )
    for i in range(n):
        if shots.SH[name].get("card") or not have:
            yield i, None
            continue
        j = min(have, key=lambda q: abs(q - i))
        if j != i and not draft:
            raise SystemExit(f"{name}: frame {i} is missing")
        yield i, f"{d}/{j:04d}.png"


_c = {}


def read(d, j):
    """a frame of the shot; the last ones stay in memory for the time filter"""
    q = f"{d}/{j:04d}.png"
    if q not in _c:
        while len(_c) > 8:
            del _c[next(iter(_c))]
        _c[q] = cv2.imread(q)
    return _c[q]


def one(job):
    """a finished frame as bytes"""
    cv2.setNumThreads(1)
    name, i, p, f, W, H, still = job
    card = shots.SH[name].get("card")
    if card:
        im = kaart.withbird(i, W, H, b0=0 if name[0] == "s" else -40)
    elif p is None:
        im = np.full((H, W, 3), 0.12)
    else:
        a = (
            steady(lambda j: read(os.path.dirname(p), j), i, shots.SH[name]["n"])
            if still
            else cv2.imread(p)
        )
        a = (
            onderlicht.soft(a, lambda j: read(os.path.dirname(p), j), i, shots.SH[name]["n"])
            if still and name in onderlicht.SHOTS
            else a
        )
        a = a if a.shape[:2] == (H, W) else cv2.resize(a, (W, H), interpolation=cv2.INTER_CUBIC)
        im = grade(veil(a[..., ::-1].astype("f4") / 255, name, i), 0.5 if name == "s13" else 1.0)
    im = captions(np.asarray(im, "f8"), name, i, shots.SH[name]["n"])
    im = grain(im, 0.8 if card else 1.15, f)
    return (np.clip(im, 0, 1) * 255 + 0.5).astype("u1")[..., ::-1].tobytes()
