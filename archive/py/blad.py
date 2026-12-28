"""blad.py: three autumn elm leaves drawn from scratch -> cache/blad.png (BGRA, 3 side by side, 512 px each, tip up)"""

from film_paths import ROOT as _root
import numpy as np, cv2, sys
from steen import fbm

S = 1024


def leaf(seed, base, edge, green):
    r = np.random.default_rng(seed)
    v, u = np.meshgrid((np.arange(S) + 0.5) / S, (np.arange(S) + 0.5) / S, indexing="ij")
    y = 1 - v
    x = (u - 0.5) * 2  # y 0 stalk .. 1 tip
    t = np.clip((y - 0.10) / 0.86, 0, 1)
    w = 0.60 * np.sin(np.pi * t**0.80) ** 0.85 * (1 - 0.25 * t) * np.where(x < 0, 1.0, 0.90)
    teeth = 0.030 * np.abs(((t * 17 + 0.15 * np.sin(t * 9)) % 1) - 0.35) + 0.012 * np.abs(
        ((t * 51) % 1) - 0.4
    )
    w = w * (1 - teeth * 2.6 * (t < 0.985))
    mid = 0.035 * np.sin(t * 2.6 + seed)
    a = (np.abs(x - mid) < w) & (t > 0) & (t < 1)
    stalk = (y < 0.13) & (np.abs(x - mid * 0.2) < 0.012)
    X = (x - mid) / np.maximum(w, 1e-3)
    c = np.zeros((S, S, 3))
    n1 = fbm(u * 5 + seed, v * 5, seed, 5)
    n2 = fbm(u * 22, v * 22, seed + 1, 4)
    k = np.clip(0.5 + 0.8 * n1 + 0.35 * n2, 0, 1)[..., None]
    c = np.array(base) * (1 - k * 0.45) + np.array(edge) * k * 0.45
    vein = np.exp(-(((x - mid) / 0.012) ** 2))
    for s in (-1, 1):
        q = t * 12.5 - 0.95 * np.abs(X) ** 1.1 * 1.7 + (0.4 if s > 0 else 0)
        d = np.abs((q + 0.5) % 1 - 0.5)
        vein = np.maximum(vein, np.where((x - mid) * s > 0, np.exp(-((d / 0.055) ** 2)) * 0.75, 0))
    g = np.exp(-(((1 - vein) / 0.35) ** 2))[..., None] * green
    c = c * (1 - g * 0.6) + np.array([0.10, 0.20, 0.02]) * g * 0.6
    c = c * (1 + 0.22 * vein[..., None])
    rim = (
        np.clip((np.abs(X) - 0.80) / 0.2, 0, 1)[..., None]
        * np.clip(0.6 + n1 * 1.6, 0, 1)[..., None]
    )
    c = c * (1 - rim * 0.75) + np.array([0.16, 0.065, 0.02]) * rim * 0.75
    for _ in range(26):
        p = r.random(2) * [0.7, 0.8] + [0.15, 0.1]
        s = r.uniform(0.004, 0.018)
        m = np.exp(-(((u - p[0]) ** 2 + (v - p[1]) ** 2) / s**2))[..., None]
        c = c * (1 - m * 0.8) + np.array([0.07, 0.03, 0.012]) * m * 0.8
    c[stalk & ~a] = [0.22, 0.14, 0.05]
    al = (a | stalk).astype(float)
    im = np.clip(c, 0, 1)
    im = np.where(im <= 0.0031308, im * 12.92, 1.055 * im ** (1 / 2.4) - 0.055)
    o = np.dstack([im[..., ::-1], al])
    return cv2.resize(o, (512, 512), interpolation=cv2.INTER_AREA)


L = [
    leaf(1, (0.72, 0.46, 0.035), (0.62, 0.30, 0.02), 0.5),
    leaf(5, (0.66, 0.34, 0.03), (0.42, 0.16, 0.02), 0.25),
    leaf(9, (0.62, 0.50, 0.06), (0.40, 0.38, 0.05), 0.8),
]
im = np.hstack(L)
bgr = im[..., :3] / np.maximum(im[..., 3:], 0.05)
bgr = np.clip(bgr, 0, 1)
cv2.imwrite(_root + "cache/blad.png", (np.dstack([bgr, im[..., 3]]) * 255).astype("u1"))
cv2.imwrite(
    _root + "views/blad.jpg", ((bgr * im[..., 3:] + 0.25 * (1 - im[..., 3:])) * 255).astype("u1")
)
