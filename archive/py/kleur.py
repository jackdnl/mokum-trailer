"""kleur.py: the grade, on display values (0..1, RGB): a little more contrast, warm light against cool shade, clean blacks. grade(im,k) with k = strength"""

from film_paths import ROOT as _root
import numpy as np

W_ = np.array([0.2126, 0.7152, 0.0722])


def grade(im, k=1.0):
    x = np.clip(im, 0, 1).astype("f4")
    L = (x @ W_.astype("f4"))[..., None]
    c = L + k * (-0.036 * np.sin(2 * np.pi * (L - 0.02)) + 0.012 * L)  # S-curve round the middle
    c = np.clip(c, 0, 1)
    y = x * (c / np.maximum(L, 1e-4))
    over = np.maximum(y.max(-1, keepdims=True) - 1, 0)
    y = y - over * 0.6  # keep hue in the lights
    sh = np.clip(1 - L * 2.6, 0, 1) ** 1.4
    hi = np.clip((L - 0.42) / 0.58, 0, 1) ** 1.2
    y = y + k * (
        sh * L * np.array([-0.06, 0.01, 0.08], "f4") + hi * np.array([0.030, -0.007, -0.050], "f4")
    )
    M = (y @ W_.astype("f4"))[..., None]
    s = 1 + k * 0.10
    y = M + (y - M) * s
    return np.clip(y, 0, 1)


if __name__ == "__main__":
    import sys, cv2

    R = _root + "views/"
    rows = []
    for f, crop in (
        ("o-s10b.jpg", None),
        ("poster4.jpg", (360, 720)),
        ("poster6.jpg", (0, 360)),
        ("o-s13.jpg", (540, 1080)),
        ("o-v5.jpg", None),
    ):
        a = cv2.imread(R + f)
        if crop:
            a = a[crop[0] : crop[1]]
        a = cv2.resize(a, (640, int(a.shape[0] * 640 / a.shape[1])), interpolation=cv2.INTER_AREA)
        x = a[..., ::-1].astype("f4") / 255
        rows.append(
            np.hstack([a] + [(grade(x, k)[..., ::-1] * 255 + 0.5).astype("u1") for k in (1.0, 1.5)])
        )
    cv2.imwrite(R + "kleur.jpg", np.vstack(rows), [1, 92])
