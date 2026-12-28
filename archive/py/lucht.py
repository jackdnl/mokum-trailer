"""lucht.py : evening sky after rain. Poly Haven 'evening_road_01_puresky' (CC0), turned so its bright side meets the real sun of
2 October 18:28, warmed towards the sun, with a soft halo. -> sets/lucht.hdr (engine mapping: u = .5 + atan2(x,z)/tau)"""

from film_paths import ROOT as _root
import sys, cv2, numpy as np

D = _root
H, W = 1536, 3072
AZ, EL = np.radians(252.8), np.radians(6.4)
SUN = np.array([np.sin(AZ) * np.cos(EL), np.sin(EL), -np.cos(AZ) * np.cos(EL)])


def build(
    src="evening_road_01_puresky",
    u0=0.608,
    gain=1.0,
    warm=1.0,
    out="sets/lucht.hdr",
    E=1.05,
    halo=1.0,
):
    h = cv2.imread(D + f"dl/hdri/{src}_4k.hdr", cv2.IMREAD_UNCHANGED)[..., ::-1].astype("f4")
    h = cv2.resize(h, (W, H), interpolation=cv2.INTER_AREA)
    h = h[:, ::-1]
    us = 1 - u0
    target = (0.5 + np.arctan2(SUN[0], SUN[2]) / (2 * np.pi)) % 1
    h = np.roll(h, int(round((target - us) * W)), 1)
    th = (np.arange(H) + 0.5) / H * np.pi
    ph = ((np.arange(W) + 0.5) / W - 0.5) * 2 * np.pi
    y = np.cos(th)[:, None] * np.ones((1, W))
    s = np.sin(th)[:, None]
    d = np.stack([s * np.sin(ph)[None], y, s * np.cos(ph)[None]], -1)
    c = np.clip(d @ SUN, -1, 1)
    a = np.degrees(np.arccos(c))
    el = np.degrees(np.arcsin(np.clip(y, -1, 1)))
    # warm light low down and near the sun, deeper blue away from it
    k = np.exp(-((a / 55) ** 2)) * 0.75 + np.exp(-np.maximum(el, 0) / 9) * 0.55
    k = np.clip(k * warm, 0, 1.15)[..., None]
    L = h.mean(2, keepdims=True)
    h = h * (1 - k) + k * (0.72 * h + 0.28 * L) * np.array([1.42, 1.0, 0.60])
    cool = np.clip((a - 70) / 70, 0, 1)[..., None] * np.clip(el / 30, 0, 1)[..., None]
    h = h * (1 - cool * np.array([0.22, 0.10, -0.06]))
    lo = h[(el > 0) & (a > 60)]
    h = np.where(h > 0, h, 0)
    h += (
        halo
        * (
            np.exp(-a / 1.3)[..., None] * np.array([95.0, 58.0, 26.0]) * 0.55
            + np.exp(-a / 5.0)[..., None] * np.array([13.0, 8.0, 3.8]) * 0.55
            + np.exp(-a / 16.0)[..., None] * np.array([1.5, 0.95, 0.48]) * 0.8
        )
        * np.clip((el + 1.5) / 3, 0, 1)[..., None]
    )
    # below the horizon: a dark warm ground so nothing glows from beneath
    g = np.clip(-el / 2.5, 0, 1)[..., None]
    h = h * (1 - g) + g * np.array([0.10, 0.09, 0.075]) * h[(el > 0)].mean()
    dw = (np.pi / H) * (2 * np.pi / W) * np.sin(th)[:, None]
    Eh = (h * (np.maximum(y, 0) * dw)[..., None]).sum((0, 1))
    f = E / (Eh @ [0.2126, 0.7152, 0.0722])
    h *= f * gain
    print(
        "horizontal irradiance",
        (Eh * f).round(3),
        "peak",
        h.max().round(1),
        "zenith",
        h[:40].mean((0, 1)).round(3),
    )
    cv2.imwrite(D + out, h[..., ::-1].astype("f4"))
    v = h / (h.mean() * 3.2)
    v = (v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14)
    cv2.imwrite(
        D + "views/lucht.jpg",
        cv2.resize((np.clip(v, 0, 1)[..., ::-1] ** (1 / 2.2) * 255).astype("u1"), (1536, 768)),
    )


if __name__ == "__main__":
    build()
