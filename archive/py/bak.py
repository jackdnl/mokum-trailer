"""bak.py NAME.. [step=N]: the final bakes, in ranges of frames -> clips/vol/NAME-aaa.mset and takes/vol/NAME.json (full-resolution sets). Ranges that exist are kept; new=1 bakes them again."""

import os, sys

os.environ["LO"] = "0"
os.environ.setdefault("RUN", "fijn")
names = [x for x in sys.argv[1:] if "=" not in x]
k = dict(x.split("=") for x in sys.argv[1:] if "=" in x)
tall = names[0][0] == "v"
os.environ.setdefault("LODH", "1920" if tall else "1080")
from clips import *

os.makedirs(ROOT + "takes/vol", exist_ok=True)
for q in names:
    n = SH[q]["n"]
    st = int(
        k.get("step", "6" if SH[q].get("water") else "45" if SH[q].get("bake") != "onder" else "15")
    )
    R_ = [(a, min(n, a + st)) for a in range(0, n, st)]
    write(q, "vol/" + q, [(f"vol/{q}-{a:03d}", a, b) for a, b in R_])
    for a, b in R_:
        f = f"{ROOT}clips/vol/{q}-{a:03d}.mset"
        if os.path.exists(f) and k.get("new") != "1":
            continue
        make(q, piece=(a, b))
        if q in ("s11", "v7"):
            import schuim

            schuim.main([f])  # foam that lies on the canal is flat
        print("BAKED", q, a, b, "%.0f MB" % (os.path.getsize(f) / 1e6), flush=True)
