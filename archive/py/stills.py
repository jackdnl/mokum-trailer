"""Three still cameras for the trailer at 3840x2160."""

import os, sys

k = dict(x.split("=") for x in sys.argv[1:] if "=" in x)
TEST = "spp" in k
os.environ["LO"] = "1" if TEST else "0"
os.environ.setdefault("RUN", "fijn")
os.environ.setdefault("LODH", "720" if TEST else "2160")
from clips import *


def still(name, t0, g, rate=0.004, **q):
    SH[name] = {
        **dict(
            name=name,
            n=1,
            cam=lambda i, n, t: g(t0),
            clock=lambda i, n: t0 + rate * i * 2,
            heron=None,
        ),
        **q,
    }


def roof(dist, left, h, mid, up, fov):
    e = ROOF * [1, 0, 1] + UP * (WATER + h) - dirn(left, 0) * dist
    return cam(e, e + dirn(mid, up) * 20, fov, ex=2.9)


look = lambda l, n: lambda t: (dier.one_leg(2.3, 1.0), l, n)
still(
    "foto1",
    2.45,
    lambda t: cam(
        HER + D * 4.1 - LEFT * 0.10 + UP * 0.085,
        HER - D * 6.0 + UP * 1.05 - LEFT * 1.64,
        27,
        lens=0.006,
        focus=4.2,
        ex=2.55,
    ),
    heron=look(1.15, 0.18),
    fill=1.1,
    take=dict(bloom=0.014),
)  # neither gives way
still(
    "foto2",
    3.862,
    lambda t: cam(w(9.8, -1.62, 17.6), w(6.45, -0.45, 3.5), 41, ex=2.7),
    sets="kalm",
    glas=1,
    dust=0.45,
    fill=1.3,
    fillpos=(20, 3, 24),
    fillto=(5, 0.3, 4),
    fillsize=6.0,
)  # the postcard


def zes(i, up, fov, side=0.0, back=0.0):
    c = SH["s15"]["cam"](i, 150, 200 + i / FPS)
    a = c["a"] - c["e"]
    a /= np.linalg.norm(a)
    h = np.cross(a, UP)
    h /= np.linalg.norm(h)
    d = a + UP * np.tan(np.radians(up)) + h * np.tan(np.radians(side))
    return cam(c["e"] - a * [1, 0, 1] * back, c["e"] + d * 20, fov, ex=2.9)


still(
    "foto3", 200 + 90 / FPS, lambda t: zes(90, 2.6, 40.5), bake="dak", sets="s15"
)  # half past six
F3 = ("foto1", "foto2", "foto3")
if __name__=='__main__':
    import meet
    for q in [x for x in sys.argv[1:] if '=' not in x] or F3:
        t,c=state(q,0);b=meet.box(c,C0,t if t<50 else 3.);print(q,'sun %.2f %.2f'%meet.sun(c),'car x %.2f..%.2f y %.2f..%.2f'%b[:4],'heron',['%.2f'%x for u in(0,.95) for x in meet.pr(c,(HER if t<50 else ROOF)+UP*u)[:2]],'tower %.2f %.2f'%meet.pr(c,TOP)[:2],flush=True)
        if TEST:
            import ontruis
            make(q,None);render(q,[0],k.get('size','768x432'),int(k['spp']),passes=1,bounces=5,jobs=1,tl=900);cv2.imwrite(f'{ROOT}views/{q}.jpg',ontruis.clean(cv2.imread(f'{ROOT}out/take/{q}/0000.png')),[1,93])
        else: write(q,'vol/'+q,[(f'vol/{q}-000',0,1)]);make(q,piece=(0,1))
