"""verte.py sets/verte.mset : far things: Westertoren with clock hands, Westerkerk, and the canal beyond the city box."""

from film_paths import ROOT as _root
import sys
from kits import *
from crash import *

B = json.load(open(_root + "assets/bakens.json"))


def hands(S, h, m):
    """gold hands on every face of the tower; the scan has faces without hands"""
    gold = S.mat(a=lin([0.83, 0.62, 0.22]), r=0.35, m=1.0)
    for x, y, z, r, yaw in B["baken-westertoren"]["clocks"]:
        c, s = np.cos(yaw), np.sin(yaw)
        R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        for a, l, w in (
            (2 * np.pi * (h % 12 + m / 60) / 12, 0.56 * r, 0.085 * r),
            (2 * np.pi * m / 60, 0.86 * r, 0.055 * r),
        ):
            q = np.array(
                [[-w, -0.18 * l], [w, -0.18 * l], [w * 0.75, l * 0.9], [0, l], [-w * 0.75, l * 0.9]]
            )
            ca, sa = np.cos(a), np.sin(a)
            q = np.stack([q[:, 0] * ca + q[:, 1] * sa, -q[:, 0] * sa + q[:, 1] * ca], 1)
            p = np.concatenate([np.c_[q, np.full(5, 0.30)], np.c_[q, np.full(5, 0.22)]])
            t = (
                [[0, 1, 2], [0, 2, 4], [2, 3, 4]]
                + [[i, (i + 1) % 5 + 5, (i + 1) % 5] for i in range(5)]
                + [[i, i + 5, (i + 1) % 5 + 5] for i in range(5)]
            )
            p = p * [-1, 1, -1]  # seen from outside: local -z is the front
            S.put(S.mesh(p @ R.T + [x, y, z], None, None, np.array(t)), gold)


if __name__ == "__main__":
    S = Set()
    for k in ("baken-westertoren", "baken-westerkerk"):
        x, y, z, yaw = B[k]["at"]
        add(S, k, x, y, z, yaw)
    hands(S, 18, 29)
    S.save(sys.argv[1])
