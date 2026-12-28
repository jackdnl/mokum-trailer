"""lak.py key=value.. FILE..: changes the car paint inside finished clips; the header keeps its length, so nothing else moves. Against the sun a wet red bonnet is a mirror and the car turns white: cc=.. sw=.. work as a polarising filter on the lens."""

import sys, json, struct, os

A = sys.argv[1:]
K = {k: float(v) for k, v in (x.split("=") for x in A if "=" in x)}
for f in [x for x in A if "=" not in x]:
    with open(f, "r+b") as h:
        magic, v, n = struct.unpack("<4sIQ", h.read(16))
        assert magic == b"MSET"
        d = json.loads(h.read(n))
        P = [
            m
            for m in d["mats"]
            if abs(m["a"][0] - 0.21404) < 1e-3
            and abs(m["a"][1] - 0.0035) < 1e-3
            and m.get("cc") is not None
        ]
        [m.update(K) for m in P]
        for m in d["mats"]:
            m["a"] = [round(x, 6) for x in m["a"]]
        c = json.dumps(d, separators=(",", ":")).encode()
        assert len(c) <= n, (f, len(c), n)
        h.seek(16)
        h.write(c + b" " * (n - len(c)))
    print(os.path.basename(f), len(P), "paints", K)
