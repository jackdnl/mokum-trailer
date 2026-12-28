"""windgroep.py ROOT : gives the trees that move in some shot group 64 in the finished sets (in place, standard library only), so that a take can
hide them. The list comes from loof.py lijst -> cache/wind.json"""

import sys, json, struct

R = sys.argv[1].rstrip("/") + "/"
L = {}
for f, m in json.load(open(R + "cache/wind.json")):
    L.setdefault(f, set()).add(tuple(round(x, 2) for x in m[9:]))
for f, want in L.items():
    with open(R + "sets/" + f, "r+b") as b:
        q = b.read(16)
        n = struct.unpack("<Q", q[8:16])[0]
        h = json.loads(b.read(n))
        base = (16 + n + 15) // 16 * 16 + h["inst"]["o"]
        b.seek(base)
        d = bytearray(b.read(64 * h["inst"]["n"]))
        c = 0
        hit = set()
        for i in range(h["inst"]["n"]):
            (g,) = struct.unpack_from("<I", d, 64 * i + 56)
            if g not in (2, 64):
                continue
            p = tuple(round(x, 2) for x in struct.unpack_from("<3f", d, 64 * i + 36))
            struct.pack_into("<I", d, 64 * i + 56, 64 if p in want else 2)
            if p in want:
                c += 1
                hit.add(p)
        b.seek(base)
        b.write(d)
        print(f, c, "records of", len(hit), "trees of", len(want))
