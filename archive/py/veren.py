"""veren.py: feather tips for the heron: thousands of small cards that lie on the skin, take its colour and move with its bones; and the two long black plumes of the crest"""

import sys
from dier import *
from scipy.spatial import cKDTree


def grow(b, body=6400, neck=3600, seed=4):
    """add the cards to a Beast; surface code 96"""
    g = np.random.default_rng(seed)
    d = b.d
    t = d["tri"]
    p = b.p + [0, 0.95, 0]
    uv = d["uv"]
    U = uv[t].reshape(len(t), -1) * 1024
    on = (
        (U[:, 0::2].max(1) <= 510) & (U[:, 1::2].max(1) <= 709) & (U[:, 1::2].min(1) >= 514)
    )  # the photographed skin
    t = t[on]
    c = p[t].mean(1)
    z = c[:, 2]
    y = c[:, 1]
    leg = (np.abs(c[:, 0]) > 0.012) & (y < 0.36)
    beak = (z < -0.287) & (y > 0.8)
    t = t[~leg & ~beak]
    A = 0.5 * np.linalg.norm(np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]), axis=1)
    isn = p[t].mean(1)[:, 1] > 0.585

    def scatter(k, w):
        j = g.choice(len(t), k, p=w / w.sum())
        r = np.sqrt(g.random(k))
        q = g.random(k)
        return j, np.stack([1 - r, r * (1 - q), r * q], 1)

    sj, sb = scatter(60000, A)
    mixv = lambda V, j, w: np.einsum("nk,nkc->nc", w, V[t[j]])
    SP = mixv(p, sj, sb)
    SN = mixv(b.n, sj, sb)
    SN /= np.linalg.norm(SN, axis=1, keepdims=True)
    tr = cKDTree(SP)
    j1, w1 = scatter(body, A * ~isn)
    j2, w2 = scatter(neck, A * isn)
    j = np.r_[j1, j2]
    w = np.r_[w1, w2]
    nk = np.arange(len(j)) >= body
    P = mixv(p, j, w)
    N_ = mixv(b.n, j, w)
    N_ /= np.linalg.norm(N_, axis=1, keepdims=True)
    uu = np.einsum("nk,nkc->nc", w, uv[t[j]])
    root = t[j][np.arange(len(j)), w.argmax(1)]
    y, z = P[:, 1], P[:, 2]
    f = np.zeros_like(P)
    head = y > 0.80
    ne = nk & ~head
    f[~nk] = [0, -0.30, 1.0]
    f[ne] = [0, -1.0, 0.12]
    f[head] = [0, -0.25, 1.0]
    f += g.normal(0, 0.10, f.shape)
    f -= np.einsum("ij,ij->i", f, N_)[:, None] * N_
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    s = np.cross(N_, f)
    back = np.clip(N_[:, 1], 0, 1)
    L = np.where(nk, np.where(head, 0.010, 0.021), 0.026 + 0.022 * back) * g.uniform(
        0.75, 1.3, len(P)
    )
    W = np.where(nk, np.where(head, 0.0016, 0.0026), 0.0075 + 0.002 * back) * g.uniform(
        0.8, 1.25, len(P)
    )
    lift = np.where(nk, 0.0010, 0.0020) * g.uniform(0.3, 1.9, len(P))
    rows_ = []
    nr = []
    for u in (0.0, 0.5, 0.86, 1.0):
        q = P + f * (L * u)[:, None]
        _, k = tr.query(q, workers=2)
        n_ = SN[k]
        q = q - n_ * np.einsum("ij,ij->i", q - SP[k], n_)[:, None]
        q = q + n_ * (0.0006 + lift * u**1.4)[:, None]
        rows_.append(q)
        nr.append(n_)
    hw = (0.55, 1.0, 0.72, 0.0)
    V = []
    Nn = []
    tone = []
    for r, (q, n_) in enumerate(zip(rows_, nr)):
        for sg in (-1, 1) if hw[r] else (0,):
            V.append(q + s * (sg * hw[r] * W / 2)[:, None] - n_ * (abs(sg) * W * 0.10)[:, None])
            m = n_ + s * (sg * 0.30) + f * 0.10 + g.normal(0, 0.05, n_.shape)
            Nn.append(m / np.linalg.norm(m, axis=1, keepdims=True))
            tone.append(np.full(len(P), (0.74, 0.88, 0.97, 1.0)[r]))
    k = len(P)
    V = np.stack(V, 1).reshape(-1, 3)
    Nn = np.stack(Nn, 1).reshape(-1, 3)
    tone = (np.stack(tone, 1) * g.uniform(0.90, 1.05, (k, 1))).reshape(-1).clip(0, 1)
    T_ = (
        np.array([[0, 1, 3], [0, 3, 2], [2, 3, 5], [2, 5, 4], [4, 5, 6]])[None]
        + 7 * np.arange(k)[:, None, None]
    ).reshape(-1, 3)
    J = np.repeat(b.J[root], 7, 0)
    WW = np.repeat(b.W[root], 7, 0)
    UV = np.repeat(uu, 7, 0)
    # the crest: two thin black plumes, curved, from the back of the head
    CV = []
    CN = []
    CT = []
    o = 0
    x = np.linspace(0, 1, 13)
    for sx, ln, dr in ((-0.004, 0.150, 0.085), (0.005, 0.135, 0.098), (0.0, 0.090, 0.045)):
        cc = np.stack(
            [sx * (1 + 2.2 * x), 0.862 - dr * x**1.7 + 0.010 * np.sin(x * 3.0), -0.222 + ln * x], 1
        )
        wd = 0.0042 * np.sin(np.pi * np.clip(x * 0.86 + 0.10, 0, 1)) ** 0.8 + 0.0004
        for a in (0.0, 1.2):  # two crossed blades, so that it never vanishes edge on
            e = np.array([np.cos(a), np.sin(a), 0])
            CV += [cc - e * wd[:, None] / 2, cc + e * wd[:, None] / 2]
            nn = np.array([-np.sin(a), np.cos(a), 0.2])
            CN += [np.tile(nn / np.linalg.norm(nn), (26, 1))]
            i = np.arange(12)
            CT.append(
                o
                + np.concatenate(
                    [np.stack([i, i + 1, i + 14], 1), np.stack([i, i + 14, i + 13], 1)]
                )
            )
            o += 26
    CV = np.concatenate(CV)
    CN = np.concatenate(CN)
    CT = np.concatenate(CT)
    cj = np.zeros((len(CV), 4), int)
    cj[:, 0] = 18
    cw = np.zeros((len(CV), 4))
    cw[:, 0] = 1.0
    n0 = len(b.p)
    n1 = n0 + len(V)
    b.p = np.concatenate([b.p, V - [0, 0.95, 0], CV - [0, 0.95, 0]])
    b.n = np.concatenate([b.n, Nn, CN])
    b.J = np.concatenate([b.J, J, cj])
    b.W = np.concatenate([b.W, WW, cw])
    ly = d["layer"][0]
    enc_ = lambda x: (
        255 * np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - 0.055)
    ).round()
    ink = np.zeros((len(V) + len(CV), 4))
    ink[: len(V), :3] = enc_(tone)[:, None]
    ink[len(V) :, :3] = enc_(np.array(0.016))
    ink[: len(V), 3] = 96
    ink[len(V) :, 3] = 97
    b.d = {
        **d,
        "p": b.p,
        "uv": np.concatenate([uv, UV, np.zeros((len(CV), 2))]),
        "ink": np.concatenate([d["ink"].astype(float), ink]),
        "layer": np.concatenate([d["layer"], np.full(len(ink), ly)]),
        "tri": np.concatenate([d["tri"], T_ + n0, CT + n1]),
    }
    return b
