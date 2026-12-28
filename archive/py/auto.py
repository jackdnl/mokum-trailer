"""auto.py: the Volvo 740 (dl/glb/2d44c05d, CC-BY bigslavehd) in car space: metres, +z forward, +y up, +x left, ground at y=0, origin between the axles"""

from film_paths import ROOT as _root
import json, struct, sys, numpy as np

SRC = _root + "dl/glb/2d44c05d/a.glb"


def load(src=SRC):
    b = open(src, "rb").read()
    n = struct.unpack("<I", b[12:16])[0]
    g = json.loads(b[20 : 20 + n])
    bin = b[20 + n + 8 :]
    T = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
    C = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}

    def acc(i):
        a = g["accessors"][i]
        v = g["bufferViews"][a["bufferView"]]
        c = C[a["type"]]
        d = np.dtype(T[a["componentType"]])
        st = v.get("byteStride", 0) or d.itemsize * c
        o = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        if st == d.itemsize * c:
            return np.frombuffer(bin, d, a["count"] * c, o).reshape(a["count"], c)
        return np.stack([np.frombuffer(bin, d, c, o + k * st) for k in range(a["count"])])

    out = []

    def mat(q):
        if "matrix" in q:
            return np.array(q["matrix"], float).reshape(4, 4).T
        M = np.eye(4)
        x, y, z, w = q.get("rotation", (0, 0, 0, 1))
        R = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
        M[:3, :3] = R * np.array(q.get("scale", (1, 1, 1)))
        M[:3, 3] = q.get("translation", (0, 0, 0))
        return M

    def walk(i, M, path):
        q = g["nodes"][i]
        M = M @ mat(q)
        if "mesh" in q:
            for k, p in enumerate(g["meshes"][q["mesh"]]["primitives"]):
                P = acc(p["attributes"]["POSITION"]).astype(float)
                N = (
                    acc(p["attributes"]["NORMAL"]).astype(float)
                    if "NORMAL" in p["attributes"]
                    else None
                )
                U = (
                    acc(p["attributes"]["TEXCOORD_0"]).astype(float)
                    if "TEXCOORD_0" in p["attributes"]
                    else None
                )
                I = (
                    acc(p["indices"]).reshape(-1, 3).astype(int)
                    if "indices" in p
                    else np.arange(len(P)).reshape(-1, 3)
                )
                P = P @ M[:3, :3].T + M[:3, 3]
                N = N @ np.linalg.inv(M[:3, :3]) if N is not None else None
                if np.linalg.det(M[:3, :3]) < 0:
                    I = I[:, ::-1]
                out.append(
                    dict(
                        name=q.get("name", "?"),
                        mesh=g["meshes"][q["mesh"]].get("name", "?"),
                        mat=g["materials"][p["material"]]["name"],
                        p=P,
                        n=N,
                        uv=U,
                        tri=I,
                    )
                )
        for c in q.get("children", []):
            walk(c, M, path + [i])

    for r in g["scenes"][g.get("scene", 0)]["nodes"]:
        walk(r, np.eye(4), [])
    return g, out


if __name__ == "__main__":
    g, parts = load()
    A = np.vstack([p["p"] for p in parts])
    lo, hi = A.min(0), A.max(0)
    print("raw", lo.round(3), hi.round(3))
    s = 4.785 / (hi[2] - lo[2])
    print("scale", s)
    for k, p in enumerate(parts):
        q = p["p"] * s
        l, h = q.min(0), q.max(0)
        print(
            k,
            p["name"][:26],
            "|",
            p["mat"][:26],
            "|",
            len(p["tri"]),
            "|",
            l.round(2).tolist(),
            h.round(2).tolist(),
        )
