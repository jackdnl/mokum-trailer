"""stil.py: takes the shimmer out of rendered frames. For every frame the neighbours (two before, two after) are moved onto it along the optical
flow; each pixel takes them in only as far as the patch around it agrees. Moving water, spray and fast things do not agree and stay as they are.
Use as a module: steady(load, i, n) -> float BGR 0..255. As a program: stil.py SRC_DIR OUT_DIR [from-to] [k=2] [h=16] [low=7]"""

import sys, os, cv2, numpy as np

cv2.setNumThreads(2)


def grey(a):
    return cv2.GaussianBlur(
        cv2.cvtColor(np.clip(a, 0, 255).astype("u1"), cv2.COLOR_BGR2GRAY), (0, 0), 0.9
    )


_D = None


def flow(a, b, start=None):
    """where every pixel of a lies in b"""
    global _D
    if _D is None:
        _D = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        _D.setFinestScale(1)
        _D.setPatchSize(8)
        _D.setPatchStride(4)
        _D.setGradientDescentIterations(25)
        _D.setVariationalRefinementIterations(5)
        _D.setVariationalRefinementAlpha(28.0)
        _D.setUseSpatialPropagation(True)
    return _D.calc(a, b, None if start is None else start.copy())


_G = {}


def grid(H, W):
    if (H, W) not in _G:
        y, x = np.mgrid[0:H, 0:W].astype("f4")
        _G[H, W] = (x, y)
    return _G[H, W]


def warp(b, f):
    x, y = grid(*b.shape[:2])
    return cv2.remap(
        b, x + f[..., 0], y + f[..., 1], cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE
    )


def rough(f, k=31):
    """how unruly the flow is around a pixel: water 1 and more, leaves in a breeze .2 to .4, walls .1"""
    m = cv2.blur(f, (k, k))
    return np.sqrt(np.maximum(0, cv2.blur(f * f, (k, k)) - m * m).sum(2))


def steady(load, i, n, k=2, h=16.0, low=7.0, show=False):
    """load(j) -> BGR picture (any type) of frame j; frames outside 0..n-1 are not used. h: how large a difference (levels) still counts as noise
    where the flow is calm, low: where it is not"""
    a = load(i).astype("f4")
    ga = grey(a)
    H, W = ga.shape
    x, y = grid(H, W)
    S = a.copy()
    T = np.ones((H, W), "f4")
    last = {}
    for s in (-1, 1):
        f = None
        for m in range(1, k + 1):
            j = i + s * m
            if not 0 <= j < n:
                break
            b = load(j)
            if b is None:
                break
            b = b.astype("f4")
            gb = grey(b)
            f = flow(ga, gb, None if f is None else f * (m / (m - 1)))
            w = warp(b, f)
            d = w - a
            e = cv2.GaussianBlur((d * d).mean(2), (0, 0), 1.6)  # does the patch agree
            c = cv2.GaussianBlur(d, (0, 0), 4.0)
            c = (c * c).mean(2)  # and its mean over a wider spot (light that really changes)
            r = np.clip((rough(f) / m - 0.35) / 0.55, 0, 1)
            r = h + (low - h) * r * r * (3 - 2 * r)
            r = r * r
            q = np.exp(-np.maximum(0, e - 12.0) / r) * np.exp(-c / (r * 0.18))
            u, v = x + f[..., 0], y + f[..., 1]
            q *= (u >= 0) & (v >= 0) & (u <= W - 1) & (v <= H - 1)
            q *= 0.85 ** (m - 1)
            S += w * q[..., None]
            T += q
    r = S / T[..., None]
    return (r, T) if show else r


if __name__ == "__main__":
    src, out = sys.argv[1:3]
    o = dict(x.split("=") for x in sys.argv[3:] if "=" in x)
    R = [x for x in sys.argv[3:] if "=" not in x]
    F = sorted(int(f[:4]) for f in os.listdir(src) if f[:4].isdigit() and f.endswith(".png"))
    n = F[-1] + 1
    lo, hi = (int(x) for x in R[0].split("-")) if R else (0, n)
    os.makedirs(out, exist_ok=True)
    C = {}

    def load(j):
        if j not in C:
            C[j] = cv2.imread(f"{src}/{j:04d}.png")
        for q in [q for q in C if abs(q - j) > 6]:
            del C[q]
        return C[j]

    import time

    for i in range(lo, hi):
        s = time.time()
        r, T = steady(
            load,
            i,
            n,
            int(o.get("k", "2")),
            float(o.get("h", "16")),
            float(o.get("low", "7")),
            True,
        )
        cv2.imwrite(f"{out}/{i:04d}.png", np.clip(r + 0.5, 0, 255).astype("u1"))
        cv2.imwrite(f"{out}/w{i:04d}.jpg", np.clip((T - 1) / 4 * 255, 0, 255).astype("u1"))
        print(
            i,
            "%.1f s, mean share of neighbours %.2f" % (time.time() - s, (1 - 1 / T).mean()),
            flush=True,
        )
