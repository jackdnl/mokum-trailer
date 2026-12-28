"""neem.py [NAME..]: writes takes/vol/NAME.json again (cameras, light, grade, sets) for clips that are already baked. Same ranges as bak.py."""

import os, sys

os.environ["LO"] = "0"
from clips import *


def step(q):
    return 6 if SH[q].get("water") else 45 if SH[q].get("bake") != "onder" else 15


if __name__ == "__main__":
    for q in sys.argv[1:] or [k for k in ORDER + VERT if not SH[k].get("card")]:
        n = SH[q]["n"]
        R_ = [(a, min(n, a + step(q))) for a in range(0, n, step(q))]
        write(q, "vol/" + q, [(f"vol/{q}-{a:03d}", a, b) for a, b in R_])
        T = json.load(open(f"{ROOT}takes/vol/{q}.json"))
        gone = [x["f"] for x in T["clips"] if not os.path.exists(ROOT + "takes/" + x["f"])]
        lo = [x["f"] for x in T["sets"] if "lo/" in x["f"]]
        print(
            q,
            n,
            "clips",
            len(T["clips"]),
            "bloom",
            T["bloom_r"],
            "| missing",
            [os.path.basename(x) for x in gone] or "none",
            "| low sets",
            lo or "none",
        )
