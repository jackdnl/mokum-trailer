"""getij.py [NAME..]: moving ripples for the shots that keep their finished clips (tide='los' in shots.py) -> clips/vol/golf-NAME-aaa.mset"""

import os, sys
from clips import *

if __name__ == "__main__":
    for q in sys.argv[1:] or [k for k in ORDER + VERT if SH[k].get("tide") == "los"]:
        s = SH[q]
        n = s["n"]
        T_ = [(s["clock"](i, n), s["clock"](i + 0.5, n)) for i in range(n)]
        for a in range(0, n, 45):
            b = min(n, a + 45)
            C = Clip(b - a)
            tt = T_[a:b]
            canal(C, tt, tide(C, tt, 0.011 if s.get("sets") == "kalm" else 0.035))
            f = f"{ROOT}clips/vol/golf-{q}-{a:03d}.mset"
            C.save(f + ".t")
            os.replace(f + ".t", f)
