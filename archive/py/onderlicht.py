"""onderlicht.py : motion blur for the light under water (s13). The film player takes the light that the waves let through from one moment per frame, so
the shadow of a wave could stand there from one frame to the next. Here the coarse light (everything wider than some 20 pixels, 8 once the car lies still) of two frames before and
after is taken together; it is light in the water, so the difference is added. Edges, bubbles and the car keep their own frame. Used by post.py."""

import cv2, numpy as np

SHOTS = ("s13",)
W = (1, 4, 6, 4, 1)


def coarse(a, s=5.0):
    return cv2.GaussianBlur(
        cv2.resize(a.astype("f4"), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), (0, 0), s
    )


def soft(a, load, i, n):
    """a: BGR 0..255 of frame i; load(j): frame j as rendered"""
    u = min(1.0, max(0.0, (i - 54) / 9.0))
    s = 5.0 - 3.0 * u * u * (3 - 2 * u)  # finer once the car lies still
    B = {j: coarse(load(j), s) for j in range(max(0, i - 2), min(n, i + 3))}
    w = {j: W[j - i + 2] for j in B}
    T = sum(w[j] * B[j] for j in B) / sum(w.values())
    return a + cv2.resize(T - B[i], (a.shape[1], a.shape[0]), interpolation=cv2.INTER_CUBIC)
