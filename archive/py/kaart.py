"""kaart.py: lettering. Captions and the end card in the title style of the game (its index.html): Georgia bold italic, -.065em, cream on
dark green, the canal emblem from the page, and a heron. kaart(i,W,H) -> frame i of the card (RGB, 0..1 display)."""

from film_paths import ROOT as _root
import sys
import numpy as np, cv2, json, os, functools

ROOT = _root
T_ = ROOT + "titel/"
hexc = lambda h: np.array([int(h[i : i + 2], 16) for i in (1, 3, 5)]) / 255.0
CREAM, RED, G0, G1, SAND = (
    hexc("#f8ecd1"),
    hexc("#ed6846"),
    hexc("#142822"),
    hexc("#111713"),
    hexc("#d2cfb9"),
)
ITEMS = [
    dict(key="naam", text="Mokum", font="Georgia-BoldItalic", size=1200, kern=-0.065),
    dict(
        key="mo",
        text="Mokum",
        font="Georgia-BoldItalic",
        size=1200,
        kern=-0.065,
        **{"from": 0, "to": 2},
    ),
    dict(
        key="kum",
        text="Mokum",
        font="Georgia-BoldItalic",
        size=1200,
        kern=-0.065,
        **{"from": 2, "to": 5},
    ),
    dict(
        key="adres",
        text=os.environ.get("MOKUM_CARD_ADDRESS", "jack.here/mokum"),
        font="Arial-BoldMT",
        size=260,
        kern=0.025,
    ),
    dict(key="t1828", text="Friday, 18:28", font="Georgia-BoldItalic", size=300, kern=-0.025),
    dict(key="t1830", text="Friday, 18:30", font="Georgia-BoldItalic", size=300, kern=-0.025),
]
ITEM = lambda key: next(q for q in ITEMS if q["key"] == key)
BACK = {
    "Georgia-BoldItalic": "LiberationSerif-BoldItalic.ttf",
    "Arial-BoldMT": "LiberationSans-Bold.ttf",
}


@functools.lru_cache(None)
def letters(key):
    """mask (0..1), x of the text origin, y of the baseline, size, offsets of the glyphs"""
    f = T_ + "letters.json"
    if key == "adres" and not ITEM(key)["text"]:
        return np.zeros((1, 1), "f4"), 0, 0, 1, [0]
    if os.path.exists(f) and key in json.load(open(f)):
        q = json.load(open(f))[key]
        return (
            cv2.imread(T_ + key + ".png", cv2.IMREAD_UNCHANGED)[..., 3].astype("f4") / 255,
            q[0],
            q[1],
            q[2],
            q[3:],
        )
    from PIL import Image, ImageDraw, ImageFont
    import subprocess

    it = [x for x in ITEMS if x["key"] == key][0]
    p = subprocess.run(
        [
            "fc-match",
            "-f",
            "%{file}",
            "Liberation Serif:bold:italic" if "Georgia" in it["font"] else "Liberation Sans:bold",
        ],
        capture_output=True,
        text=True,
    ).stdout
    F = ImageFont.truetype(p, it["size"])
    pad = it["size"] * 0.35
    x = pad
    O_ = [0]
    im = Image.new("L", (int(it["size"] * len(it["text"])), int(it["size"] * 1.6)))
    d = ImageDraw.Draw(im)
    b = it["size"] * 1.15
    for j, c in enumerate(it["text"]):
        if it.get("from", 0) <= j < it.get("to", 99):
            d.text((x, b), c, 255, F, anchor="ls")
        x += F.getlength(c) + it["kern"] * it["size"]
        O_.append(x - pad)
    return np.asarray(im)[:, : int(x + pad)].astype("f4") / 255, pad, b, it["size"], O_


def lay(im, key, x, y, px, col, a=1.0, anchor=0.5):
    """set a text with its baseline at y, px high; key/0 and key/1 are the words before and after the space"""
    key, _, word = key.partition("/")
    m, pad, b, S, O_ = letters(key)
    if word:
        j = ITEM(key)["text"].index(" ")
        h = int(pad + (O_[j] + O_[j + 1]) / 2)
        m = m[:, :h] if word == "0" else m[:, h:]
        O_ = O_[: j + 1] if word == "0" else [q - O_[j + 1] for q in O_[j + 1 :]]
        pad = pad if word == "0" else pad + letters(key)[4][j + 1] - h
    k = px / S
    w = O_[-1] * k
    x0 = x - anchor * w
    A = np.array([[k, 0, x0 - pad * k], [0, k, y - b * k]])
    sm = cv2.GaussianBlur(m, (0, 0), max(0.01, 0.42 / k)) if k < 1 else m
    r = cv2.warpAffine(sm, A, (im.shape[1], im.shape[0]), flags=cv2.INTER_LINEAR)
    im += (np.asarray(col) - im) * (r * a)[..., None]
    return x0, w


def strokes(im, P, width, col, a=1.0, o=(0, 0), k=1.0):
    """lines ((x0,y0,x1,y1),..) in emblem units"""
    s = 8
    m = np.zeros((im.shape[0], im.shape[1]), "f4")
    X = []
    B = np.array([[min(p[0], p[2]), min(p[1], p[3]), max(p[0], p[2]), max(p[1], p[3])] for p in P])
    lo = (B[:, :2].min(0) - width) * k + o
    hi = (B[:, 2:].max(0) + width) * k + o
    x0, y0 = np.floor(lo).astype(int)
    x1, y1 = np.ceil(hi).astype(int)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(im.shape[1], x1), min(im.shape[0], y1)
    Y, Xx = np.mgrid[y0:y1, x0:x1]
    q = np.stack([Xx + 0.5, Y + 0.5], -1).astype("f8")
    m = np.zeros(q.shape[:2])
    for p in P:  # butt caps, as in the page
        a_ = np.array(p[:2]) * k + o
        b_ = np.array(p[2:]) * k + o
        d = b_ - a_
        L = np.hypot(*d)
        if L < 1e-6:
            continue
        d /= L
        v = q - a_
        u = v @ d
        w = np.abs(v @ np.array([-d[1], d[0]]))
        m = np.maximum(
            m,
            np.clip(width * k / 2 - w + 0.5, 0, 1)
            * np.clip(u + 0.5, 0, 1)
            * np.clip(L - u + 0.5, 0, 1),
        )
    im[y0:y1, x0:x1] += (np.asarray(col) - im[y0:y1, x0:x1]) * (m * a)[..., None]


X3 = [
    [(66, y, 78, y + 12), (78, y, 66, y + 12)] for y in (3, 21, 39)
]  # M66 3l12 12m0-12L66 15, three times (18 apart)
RIP = [
    (5, 59, 47, 59),
    (89, 59, 135, 59),
    (28, 66, 55, 66),
    (84, 66, 107, 66),
    (47, 73, 59, 73),
    (82, 73, 95, 73),
]
RI2 = [(55, 59, 82, 59), (62, 66, 78, 66), (65, 73, 76, 73)]
_b = []


def heron(up, t):
    if not _b:
        import dier

        _b.append(dier.Beast("dier-reiger"))
    import dier

    b = _b[0]
    p, _ = b.pose(dier.one_leg(t, up))
    return p, b.d["tri"]


def bird(im, x, y, h, up, t, col, a=1.0, face=-1):
    """silhouette standing at x,y; h = pixels per metre"""
    p, tri = heron(up, t)
    S = 4
    w0, h0 = int(1.2 * h), int(1.25 * h)
    m = np.zeros((h0 * S, w0 * S), "u1")
    q = np.stack([(-face * -p[:, 2] * h + w0 / 2) * S, (h0 - 8 - p[:, 1] * h) * S], 1)
    t4 = (q[tri] * 8).round().astype("i4")
    for c in t4:
        cv2.fillConvexPoly(m, c, 255, cv2.LINE_8, 3)
    m = cv2.resize(m, (w0, h0), interpolation=cv2.INTER_AREA).astype("f4") / 255
    X, Y = int(round(x - w0 / 2)), int(round(y - h0 + 8))
    s = im[max(0, Y) : Y + h0, max(0, X) : X + w0]
    m = m[max(0, -Y) :, max(0, -X) :][: s.shape[0], : s.shape[1]]
    s += (np.asarray(col) - s) * (m * a)[..., None]


out = lambda x: 1 - (1 - np.clip(x, 0, 1)) ** 3


def back(W, H):
    y, x = np.mgrid[0:H, 0:W]
    r = np.clip(
        np.hypot((x - W / 2) / (W * 0.72 if W > H else W * 0.95), (y - H * 0.46) / (H * 0.72)), 0, 1
    )[..., None]
    return (G0 * (1 - r) + G1 * r).astype("f8")


def kaart(i, W=1920, H=1080, b0=0, cro=73.5):
    """b0: frame at which the first cross lands; the beat is 10 frames: crosses 0,1,2, ripples 3,4, Mo 5, kum 6, address 7; cro: the heron calls"""
    im = back(W, H)
    up_ = W > H
    u = i - b0
    px = 300 if up_ else 238
    k = 3.15 if up_ else 3.3
    base = H * 0.655 if up_ else H * 0.56
    cx = W / 2
    o = np.array([cx - 72 * k, base - px * (0.80 if up_ else 0.92) - 80 * k])
    for j, P in enumerate(X3):
        a = u - 10 * j
        if a < 0:
            continue
        f = out((a + 1) / 4)
        g = out((a - 1) / 4)
        z = 1 + 0.10 * np.exp(-a / 3.0)
        c = np.array([72, (9, 27, 45)[j]])
        L = [
            tuple(
                np.r_[
                    c + (np.array(P[0][:2]) - c) * z,
                    c
                    + (np.array(P[0][:2]) - c) * z
                    + (np.array(P[0][2:]) - np.array(P[0][:2])) * z * f,
                ]
            )
        ]
        if g > 0:
            L.append(
                tuple(
                    np.r_[
                        c + (np.array(P[1][:2]) - c) * z,
                        c
                        + (np.array(P[1][:2]) - c) * z
                        + (np.array(P[1][2:]) - np.array(P[1][:2])) * z * g,
                    ]
                )
            )
        strokes(im, L, 4.5, RED, 1.0, o, k)  # widths and colours as in the page
    sway = 1.6 * np.sin(max(0, u) / 24 * 2 * np.pi / 3.6)
    for q, (L, wd, col, al) in enumerate(((RIP, 1, CREAM, 0.42), (RI2, 2, RED, 1.0))):
        f = out((u - 26 - 5 * q) / 12)
        if f > 0:
            strokes(
                im,
                [
                    (
                        (x0 + x1) / 2 - (x1 - x0) / 2 * f + sway,
                        y0,
                        (x0 + x1) / 2 + (x1 - x0) / 2 * f + sway,
                        y1,
                    )
                    for x0, y0, x1, y1 in L
                ],
                wd,
                col,
                al,
                o,
                k,
            )
    S_ = cx + px * 0.02
    for a, part in ((u - 50, "mo"), (u - 60, "kum")):
        if a >= 0:
            z = 1 + 0.045 * np.exp(-a / 2.2)
            lay(im, part, S_, base, px * z, CREAM, min(1, 0.55 + a * 0.45))
    a = u - (70 if up_ else 60)  # upright: together with kum, so that there is time to read it
    if a >= 0:
        lay(
            im,
            "adres",
            cx,
            base + px * (0.46 if up_ else 0.50) + 10 * (1 - out(a / 7)),
            62 if up_ else 60,
            RED * 0 + SAND * 0.35 + CREAM * 0.65,
            out((a + 1) / (6 if up_ else 4)),
        )
    return im


def withbird(i, W=1920, H=1080, b0=0, cro=73.5):
    im = kaart(i, W, H, b0, cro)
    u = i - b0 - cro
    up = 0.06 + 0.94 * (out(u / 3.0) - 0.0) if u > 0 else 0.06
    up = up * (1 - 0.55 * out((u - 16) / 12)) if u > 16 else up
    up_ = W > H
    px = 300 if up_ else 238
    base = H * 0.655 if up_ else H * 0.56
    m, pad, b, S, O_ = letters("naam")
    half = O_[-1] * px / S / 2
    bird(
        im,
        *(
            (W / 2 + half + px * 0.42, base + 2, px * 1.02)
            if up_
            else (W / 2 + half - px * 0.36, base - px * 0.462, px * 0.92)
        ),
        up,
        2 + i / 24,
        CREAM,
    )
    return im


if __name__ == "__main__":
    json.dump(ITEMS, open(T_ + "items.json", "w"))
    W, H = (1920, 1080) if len(sys.argv) < 2 or sys.argv[1] != "hoog" else (1080, 1920)
    fr = [4, 14, 24, 40, 54, 64, 74, 78, 96] if W > H else [4, 24, 54, 64, 78, 96]
    ims = [
        cv2.resize(
            (np.clip(withbird(i, W, H), 0, 1)[..., ::-1] * 255 + 0.5).astype("u1"),
            (W // 2, H // 2),
            interpolation=cv2.INTER_AREA,
        )
        for i in fr
    ]
    c = 3
    cv2.imwrite(
        ROOT + "views/kaart.jpg" if W > H else ROOT + "views/kaart-hoog.jpg",
        np.vstack([np.hstack(ims[a : a + c]) for a in range(0, len(ims), c)]),
        [1, 92],
    )
