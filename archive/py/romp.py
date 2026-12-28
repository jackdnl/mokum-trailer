"""romp.py: closed hull of the car as a signed distance grid for the water solver -> sim/romp.sdf (car space around the centre of gravity)"""

import sys
import numpy as np, volvo, struct, cv2
from scipy import ndimage as nd
from crash import CG, ROOT

H = 0.02
lo = np.array([-1.16, -0.02, -2.62])
hi = np.array([1.16, 1.50, 2.46])
dim = np.ceil((hi - lo) / H).astype(int)
B, W = volvo.parts()
V = np.zeros(dim, bool)
rng = np.random.default_rng(1)


def splat(p, t):
    a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
    A = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    n = np.maximum(1, (A / (H * H) * 6).astype(int))
    k = np.repeat(np.arange(len(t)), n)
    u, v = rng.random(len(k)), rng.random(len(k))
    f = u + v > 1
    u[f], v[f] = 1 - u[f], 1 - v[f]
    q = a[k] + (b - a)[k] * u[:, None] + (c - a)[k] * v[:, None]
    i = np.floor((q - lo) / H).astype(int)
    m = ((i >= 0) & (i < dim)).all(1)
    V[tuple(i[m].T)] = True


for k, f, p, n, t in B:
    if f in ("cloth",) or k in (65, 55, 56, 57, 58):
        continue
    splat(p, t)
for j in W:
    hub = np.array(
        [volvo.TR * (1 if j % 2 == 0 else -1), volvo.RW, volvo.AX * (1 if j < 2 else -1)]
    )
    for f, p, n, t in W[j]:
        splat(p + hub, t)
P = np.pad(V, 12)
D = nd.binary_dilation(P, iterations=2)
cum = lambda A, ax, rev: (
    np.flip(np.maximum.accumulate(np.flip(A, ax), ax), ax) if rev else np.maximum.accumulate(A, ax)
)
sides = cum(D, 0, 0) & cum(D, 0, 1)
top = cum(D, 1, 1)
ends = cum(D, 2, 0) & cum(D, 2, 1)
yy = lo[1] - 12 * H + (np.arange(P.shape[1]) + 0.5) * H
S = sides & top & ends & (yy > 0.235)[None, :, None]
S = nd.binary_erosion(S, iterations=2) | P  # body closed from below by a flat floor
S = nd.binary_closing(S, iterations=3)
S = nd.binary_fill_holes(S)
S = nd.binary_opening(S, iterations=2)
sd = (nd.distance_transform_edt(~S) - nd.distance_transform_edt(S)) * H
sd += np.where(sd > 0, -H / 2, H / 2)
sd = nd.gaussian_filter(sd, 1.0)
o = lo - 12 * H - CG
print("hull volume m3", S.sum() * H**3, "dims", S.shape, "origin", o)
with open(ROOT + "sim/romp.sdf", "wb") as w:
    w.write(struct.pack("<3i4f", *S.shape, H, *o))
    w.write(sd.astype("<f4").transpose(2, 1, 0).tobytes())  # x fastest
m = S.shape
big = lambda A: cv2.resize(A.astype("u1") * 255, None, fx=3, fy=3, interpolation=0)
cv2.imwrite(
    ROOT + "views/romp.png",
    np.vstack(
        [
            big(S[m[0] // 2][::-1]),
            big(S[m[0] // 2 + 37][::-1]),
            big(S[:, m[1] // 2, :]),
            big(np.pad(S[:, ::-1, m[2] * 3 // 4].T, ((0, 0), (0, m[2] - m[0])))),
        ]
    ),
)
