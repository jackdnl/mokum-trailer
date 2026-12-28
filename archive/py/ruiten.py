"""ruiten.py T FILE..: the car windows inside finished clips let through T of the light per pane (1.0 = clear as baked, about .36 = dark). Nobody sits in the car, and clear glass showed it. The header keeps its length. Not for the shots from behind the wheel (s06, v2)."""

import sys, json, struct, os, math

T = float(sys.argv[1])
K = [round(-math.log(T * q) / 0.004) for q in (1.0, 1.02, 0.99)]
for f in sys.argv[2:]:
    with open(f, "r+b") as h:
        magic, v, n = struct.unpack("<4sIQ", h.read(16))
        assert magic == b"MSET"
        d = json.loads(h.read(n))
        P = [
            m
            for m in d["mats"]
            if m.get("tr") == 1.0 and abs((m.get("thin") or 0) - 0.004) < 1e-6 and m.get("sa")
        ]
        [m.update(sa=K) for m in P]
        for m in d["mats"]:
            m["a"] = [round(x, 6) for x in m["a"]]
        c = json.dumps(d, separators=(",", ":")).encode()
        assert len(c) <= n, (f, len(c), n)
        h.seek(16)
        h.write(c + b" " * (n - len(c)))
    print(os.path.basename(f), len(P), "window materials", K)
