"""klap.py [key=value ...] : one crash run and a preview sheet. Prints speed, attitude, flight and what broke."""

import sys
from crash import *
import ras, cv2, volvo

P = dict(
    start=33.0,
    side=0.0,
    az=74.0,
    v=23.0,
    tb=1.0,
    steer=-0.25,
    ts=0.70,
    te=1.5,
    grip=0.50,
    brake=0.6,
    hand=0.0,
    dur=4.2,
    wy=0.0,
    name="klap",
    tc=0.0,
    sheet=1,
    gas=0.12,
    hz=240,
    sub=960,
)


def build(P):
    s = Scene(dur=P["dur"], hz=int(P["hz"]), sub=int(P["sub"]), vi=24, pi=6)
    add_ground(s)
    H = np.array([np.sin(np.radians(P["az"])), 0, -np.cos(np.radians(P["az"]))])
    # aim point on the railing if the car kept straight, then back along the heading
    aim = quay(RN, ROAD, P["tc"])
    p = aim - H * (P["start"] + 2.3) + np.cross(H, UP) * P["side"]
    d = (P["start"] - 33.0) / P["v"]
    tb, ts, te = P["tb"] + d, P["ts"] + d, P["te"] + d
    st = P["steer"]
    keys = [
        (0, P["gas"], 0, 0, 0),
        (ts, P["gas"], 0, 0, 0),
        (ts + 0.12, 0, 0, 0, st),
        (tb, 0, 0, 0, st),
        (tb + 0.06, 0, P["brake"], P["hand"], st),
        (te, 0, P["brake"], P["hand"], st * 0.8),
        (9, 0, P["brake"], P["hand"], st * 0.5),
    ]
    add_car(s, p, P["az"], P["v"], keys, grip=P["grip"], wv=(0, P["wy"], 0))
    add_rail(s, -13.5, 17.4, -7.7, 9.7)
    rng = np.random.default_rng(5)
    i = 0
    for t, n, fl in (
        (-5.6, -0.62, 0),
        (-3.9, -0.60, 1),
        (-2.35, -0.66, 0),
        (-0.75, -0.61, 1),
        (0.9, -0.64, 1),
        (2.55, -0.60, 0),
        (4.3, -0.63, 1),
        (6.1, -0.6, 0),
        (-3.1, -1.02, 1),
        (1.75, -1.0, 0),
    ):
        add_bike(s, f"fiets{i}", t + rng.uniform(-0.1, 0.1), n, fl, lean=11 if n > -0.9 else 13)
        i += 1
    return s


def meshes(tr, t, car):
    out = []
    p, q = tr.at(tr.ix["car"], t)
    R = qmat(q)
    for v, tri, c in car:
        out.append(((v - CG) @ R.T + p, tri, c))
    w = tr.wh[min(int(t / tr.dt), tr.nf - 1)]
    for i, b in enumerate(tr.scene["bodies"]):
        if i == 0:
            continue
        p, q = tr.at(i, t)
        R = qmat(q)
        for c in b["c"]:
            o = np.array(c["o"])
            Rc = qmat(np.array(c.get("q", (0, 0, 0, 1.0))))
            if c["k"] == "b":
                h = np.array(c["h"])
            elif c["k"] == "c":
                h = np.array([c["r"], c["hh"], c["r"]])
            else:
                h = np.full(3, c["r"] * 0.8)
            V = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * h
            V = V @ Rc.T + o
            V = V @ R.T + p
            I = np.array(
                [
                    [0, 1, 3],
                    [0, 3, 2],
                    [4, 6, 7],
                    [4, 7, 5],
                    [0, 4, 5],
                    [0, 5, 1],
                    [2, 3, 7],
                    [2, 7, 6],
                    [0, 2, 6],
                    [0, 6, 4],
                    [1, 5, 7],
                    [1, 7, 3],
                ]
            )
            n = tr.names[i]
            out.append((V, I, (0.10, 0.25, 0.12) if n[0] in "pb" else (0.15, 0.35, 0.75)))
    return out


def ground():
    q = lambda a, b, c, d, col: (np.array([a, b, c, d]), np.array([[0, 1, 2], [0, 2, 3]]), col)
    out = []
    for t in np.arange(-24, 26, 2.0):
        for n in np.arange(-40, -KERB, 2.0):
            out.append(
                q(
                    quay(n, ROAD, t),
                    quay(min(n + 2, -KERB), ROAD, t),
                    quay(min(n + 2, -KERB), ROAD, t + 2),
                    quay(n, ROAD, t + 2),
                    (0.42, 0.36, 0.33) if (int(t / 2) + int(n / 2)) % 2 else (0.36, 0.31, 0.29),
                )
            )
        out.append(
            q(
                quay(-KERB, STRIP, t),
                quay(0, STRIP, t),
                quay(0, STRIP, t + 2),
                quay(-KERB, STRIP, t + 2),
                (0.55, 0.53, 0.5),
            )
        )
        out.append(
            q(
                quay(0, STRIP, t),
                quay(0, WATER, t),
                quay(0, WATER, t + 2),
                quay(0, STRIP, t + 2),
                (0.45, 0.25, 0.2),
            )
        )
    out.append(
        q(
            quay(0, WATER, -24),
            quay(26, WATER, -24),
            quay(26, WATER, 26),
            quay(0, WATER, 26),
            (0.10, 0.17, 0.17),
        )
    )
    return out


_car = None


def carmesh():
    global _car
    if _car is None:
        B, W = volvo.parts()
        col = dict(
            paint=(0.65, 0.08, 0.08),
            glass=(0.35, 0.45, 0.5),
            plastic=(0.18, 0.18, 0.18),
            black=(0.08, 0.08, 0.08),
            amber=(1, 0.5, 0),
            red=(0.8, 0, 0),
            white=(1, 1, 1),
            lens=(0.9, 0.95, 1),
            chrome=(0.8, 0.8, 0.8),
        )
        _car = [(p, t, col.get(f, (0.3, 0.3, 0.3))) for _, f, p, n, t in B if f in col]
        for j in W:
            hub = np.array(
                [volvo.TR * (1 if j % 2 == 0 else -1), volvo.RW, volvo.AX * (1 if j < 2 else -1)]
            )
            _car += [
                (p + hub, t, (0.1, 0.1, 0.1) if f == "rubber" else (0.7, 0.7, 0.7))
                for f, p, n, t in W[j]
            ]
    return _car


def report(tr):
    c = tr.ix["car"]
    p, q, v, w = (a[:, c].astype(float) for a in (tr.p, tr.q, tr.v, tr.w))
    n = (p - E0) @ N
    R = qmat(q)
    f = R[:, :, 2]
    lf = R[:, :, 0]
    t = np.arange(tr.nf) * tr.dt
    nose = p + qrot(q, np.array([0, 0, 2.25]))
    nn = (nose - E0) @ N
    k = int(np.argmax(nn > RN - 0.05))
    az = lambda i: np.degrees(np.arctan2(f[i, 0], -f[i, 2])) % 360
    pit = lambda i: np.degrees(np.arcsin(-f[i, 1]))
    rol = lambda i: np.degrees(np.arcsin(np.clip(-lf[i, 1], -1, 1)))
    lo = np.array([[x, y, z] for x in (-0.85, 0.85) for y in (0.25,) for z in (-2.3, 2.28)]) - CG
    low = np.stack([(p + qrot(q, a))[:, 1] for a in lo], 1).min(1)
    e = int(np.argmax((low < WATER) & (n > -1)))
    h = int(np.argmax(n > 0))
    print(
        "hit  t=%.2f speed %.1f heading %.0f course %.0f at T=%.2f"
        % (
            t[k],
            np.linalg.norm(v[k]),
            az(k),
            np.degrees(np.arctan2(v[k, 0], -v[k, 2])),
            (nose[k] - E0) @ T,
        )
    )
    print(
        "edge t=%.2f speed %.1f vy %.2f heading %.0f pitch %.0f roll %.0f"
        % (t[h], np.linalg.norm(v[h]), v[h, 1], az(h), pit(h), rol(h))
    )
    print(
        "water t=%.2f n=%.1f T=%.1f speed %.1f vy %.1f heading %.0f pitch %.0f(nose down +) roll %.0f(right side down +) spin %s"
        % (
            t[e],
            n[e],
            (p[e] - E0) @ T,
            np.linalg.norm(v[e]),
            v[e, 1],
            az(e),
            pit(e),
            rol(e),
            w[e].round(2),
        )
    )
    print(
        "broke",
        len(tr.brk),
        "joints",
        np.bincount(((tr.brk[:, 0] - t[k]) / 0.1).clip(0, 20).astype(int)).tolist()
        if len(tr.brk)
        else "",
    )
    return dict(hit=t[k], edge=t[h], water=t[e], crash=nose[k], entry=p[e])


def sheet(tr, R, out, times=None):
    car = carmesh()
    g = ground()
    ims = []
    times = times or [
        R["hit"] - 0.7,
        R["hit"] - 0.25,
        R["hit"],
        R["hit"] + 0.06,
        R["hit"] + 0.14,
        R["hit"] + 0.24,
        R["hit"] + 0.40,
        R["hit"] + 0.56,
        R["water"],
    ]
    C = R["crash"]
    for t in times:
        m = g + meshes(tr, t, car)
        cp = tr.at(0, t)[0]
        a = ras.draw(m, C + N * 7 - T * 7 + UP * (1.2), C + UP * 0.2 - N * 0.5, 52, 560, 315)
        b = ras.draw(m, cp + UP * 22 + np.array([0.01, 0, 0.02]), cp, 26, 315, 315)
        cv2.putText(a, "t=%.2f" % t, (6, 18), 0, 0.5, (255, 255, 255), 1)
        ims.append(np.hstack([a, b]))
    while len(ims) % 3:
        ims.append(np.zeros_like(ims[0]))
    cv2.imwrite(out, np.vstack([np.hstack(ims[i : i + 3]) for i in range(0, len(ims), 3)]), [1, 88])


if __name__ == "__main__":
    for a in sys.argv[1:]:
        k, v = a.split("=")
        P[k] = type(P[k])(v) if not isinstance(P[k], str) else v
    s = build(P)
    tr = s.run(P["name"])
    R = report(tr)
    if P["sheet"]:
        sheet(tr, R, f"{ROOT}out/{P['name']}.jpg")
