"""film.py: takes. A take = cameras, light, sets and clips for one shot."""

import sys
from clip import *

SUN_AZ, SUN_EL = np.radians(252.8), np.radians(6.4)
SUN = np.array(
    [np.sin(SUN_AZ) * np.cos(SUN_EL), np.sin(SUN_EL), -np.cos(SUN_AZ) * np.cos(SUN_EL)]
)  # Friday 2 October 2026 18:28 is 255.4, 6.45: turned 2.6 degrees so that it stands at the end of the street


def w(n, y, t):
    return W0 + n * N + t * T + y * UP


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def times(n, f, shutter=0.5):
    """f(frame as float) -> sim time; shutter as a part of the frame"""
    return [(f(i), f(i + shutter)) for i in range(n)]


SETS = ["held.mset", "lo/stad.mset", "lo/spul.mset", "water.mset"]


def take(name, n, cam, clips=(), sets=SETS, shutter=0.5, shut=1.0, **k):
    """cam(frame float) -> dict(e,a,fov,focus,lens,roll,ex)"""
    C_ = []
    for i in range(n):
        for u in (0, shutter * shut):  # shut: a shorter shutter than the clips were baked with
            c = dict(focus=None, lens=0.0, roll=0.0, ex=2.4)
            c.update(cam(i + u))
            e, a = np.asarray(c["e"], float), np.asarray(c["a"], float)
            fo = np.linalg.norm(a - e) if c["focus"] is None else c["focus"]
            C_ += [*e, *a, c["fov"], fo, c["lens"], c["roll"], c["ex"], 0, 0, 0]
    d = dict(
        n=n,
        sets=[
            dict(f=f"../sets/{q}") if isinstance(q, str) else dict(f=f"../sets/{q[0]}", mask=q[1])
            for q in sets
        ],
        clips=[
            dict(f=f"../clips/{c[0]}.mset", a=c[1], b=c[2])
            if not isinstance(c, str)
            else dict(f=f"../clips/{c}.mset", a=0, b=n)
            for c in clips
        ],
        **{**dict(dome="../sets/lucht.hdr", sun_to=F(SUN), sun=[7.0, 4.35, 2.2]), **k},
        cam=[round(float(x), 5) for x in C_],
    )
    if shut != 1.0:
        for c in d["clips"]:
            c["shut"] = shut
    os.makedirs(ROOT + "takes", exist_ok=True)
    json.dump(d, open(f"{ROOT}takes/{name}.json", "w"))
    return d


def render(name,frames,size='768x432',spp=12,passes=2,bounces=4,out=None,jobs=2,tl=100,first=None,cols=3,**k):
    import cv2,tempfile,shutil,subprocess,shlex
    d=f'{ROOT}out/take/{name}';os.makedirs(d,exist_ok=True);fr=list(frames);P=[]
    for j in range(jobs):
        q=fr[j::jobs]
        if not q: continue
        t=tempfile.mkdtemp(dir=d,prefix='.t');a=' '.join(f'--set {x}={y}' for x,y in dict(take=f'../takes/{name}.json',spp=spp,passes=passes,bounces=bounces,first=min(q),until=max(q)+1,**k).items())
        cmd=[ROOT+'bloodshot/target/mokum_film','--stills',t,'--at',','.join(f'f{x}' for x in q),'--size',size,'--scale','1','--json',*shlex.split(a)]
        with open(t+'/log','w') as log:
            P.append((q,t,subprocess.Popen(['timeout',str(tl),*cmd],cwd=ROOT+'bloodshot',env=dict(os.environ,BLOODSHOT_TRACE='cpu'),stdout=log,stderr=subprocess.STDOUT)))
    ims=[]
    for q,t,p in P:
        p.wait();import re;g=sorted((x for x in os.listdir(t) if x.endswith('.png')),key=lambda x:[int(y) for y in re.findall(r'\d+',x)])
        if len(g)<len(q): print('take',name,'made',len(g),'of',len(q),'|',' '.join(l for l in open(t+'/log').read().splitlines() if 'swscaler' not in l)[-400:])
        for x in g: n=int(''.join(c for c in x.split('_')[-1] if c.isdigit()) or 0) if False else None
        for x,y in zip(q,g): os.replace(f'{t}/{y}',f'{d}/{x:04d}.png');ims.append(x)
        shutil.rmtree(t)
    ims=sorted(ims);v=[cv2.putText(cv2.imread(f'{d}/{x:04d}.png'),str(x),(6,18),0,.5,(255,255,255),1) for x in ims]
    if v:
        while len(v)%cols: v.append(np.zeros_like(v[0]))
        cv2.imwrite(out or f'{ROOT}out/{name}.jpg',np.vstack([np.hstack(v[i:i+cols]) for i in range(0,len(v),cols)]),[1,90])
    return ims
