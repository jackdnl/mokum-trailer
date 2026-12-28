"""geluid.py [out.wav]: the whole sound track. Recordings (CC0, CC BY; see geluid/BRONNEN.txt), the waltz of muziek.py, and the car placed by the real camera and car positions of every shot."""
import sys
from klank import *
import shots, mix_camera
from shots import SH,ORDER,VERT,FPS,UP
JS=json.load(open(ROOT+'assets/pakken/geluid/klanken.json'))['sounds'];BT=10/24.
ST={};_o=0
for k_ in ORDER: ST[k_]=_o/FPS;_o+=SH[k_]['n']
SNIT=os.environ.get('SNIT','') # 'hoog': the vertical cut
if SNIT: # pieces: film seconds a..b, new place, shot
    SEG=[];_o=0
    for v in VERT: s_=SH[v];a_=ST[s_['of']]+s_['first']/FPS;SEG.append((a_,a_+s_['n']/FPS,_o/FPS,s_['of']));_o+=s_['n']
else: SEG=[(0.,_o/FPS,0.,None)]
DUR=_o/FPS;N_=int(DUR*SR)+SR
def nw(t):
    """film seconds -> seconds in this version, or None"""
    for a,b,z,_ in SEG:
        if a-.03<=t<b-.004: return z+t-a
def shot_at(t): return [k for k in ORDER if ST[k]<=t+.03][-1] if t>-.03 else ORDER[0]
USED=set()
def ld(k): USED.add(str(k));return load(k).astype('f8')
def cut(k,i): L=[c[1] for c in JS[k]['cuts']];a=sum(L[:i]);return seg(k,a,a+L[i])
def seg(k,a=0,b=None,fi=.004,fo=.02):
    x=ld(k);x=x[int(a*SR):None if b is None else int(b*SR)].copy();return fade(x,fi,fo)
def fade(x,i=.01,o=.05):
    n,m=max(1,int(i*SR)),max(1,int(o*SR));x=x.copy();n,m=min(n,len(x)),min(m,len(x));x[:n]*=(.5-.5*np.cos(np.pi*np.arange(n)/n))[:,None];x[-m:]*=(.5+.5*np.cos(np.pi*np.arange(m)/m))[:,None];return x
def speed(x,r):
    """varispeed; r a number or a curve r(seconds of output)"""
    if callable(r): t=np.arange(int(len(x)*4))/SR;p=np.cumsum(r(t));p=p[p<len(x)-2]
    else: p=np.arange(int((len(x)-2)/r))*r
    if np.isscalar(r) and r>1.05: x=bp(x,hi=min(20000,.46*SR/r))
    i=p.astype(int);f=(p-i)[:,None];return x[i]*(1-f)+x[i+1]*f
def norm(x): w=int(.06*SR);m=(x**2).mean(1);q=np.convolve(m,np.ones(w)/w,'same');return x*(db(-20)/np.sqrt(q.max()+1e-12))
def loop(k,sec,r=1.,off=0.):
    """a steady sound of any length"""
    x=ld(k);f=int(.25*SR);x=x[:len(x)];w=np.sqrt(np.linspace(0,1,f))[:,None];body=x[:-f].copy();body[:f]=body[:f]*w+x[-f:]*w[::-1];n=int(sec*SR*(r if np.isscalar(r) else 2.2))+f+8;y=np.concatenate([body]*(n//len(body)+2))[int(off*SR):];return speed(y[:n],r)[:int(sec*SR)]
def curve(*P):
    t,v=zip(*P);return lambda x: np.interp(x,t,v)
class Mix:
    def __init__(s): s.b={}
    def add(s,bus,t,x,g=0.,pan=0.,raw=False,lo=None,hi=None,env=None,wide=1.):
        x=x if raw else norm(x)
        if lo or hi: x=bp(x,lo,hi)
        if wide!=1.: m=x.mean(1,keepdims=True);x=m+(x-m)*wide
        if env: x=x*env(np.arange(len(x))/SR)[:,None]
        if not SNIT: return s.put(bus,t,x,g,pan)
        for a,b,z,k in SEG: # a shorter version: what starts in a piece rings on, what was already sounding comes in at the cut
            if bus=='stad':
                if t<b and t+len(x)/SR>a: q=x[int(max(0,a-t)*SR):int((b-t)*SR)];s.put(bus,z+max(0,t-a),fade(q,.03,.05),g,pan)
            elif a-.03<=t<b-.004: s.put(bus,z+t-a,x,g,pan)
            elif t<a and t+len(x)/SR>a+.06 and shot_at(t)==k: s.put(bus,z,fade(x[int((a-t)*SR):],.012,.02),g,pan)
    def put(s,bus,t,x,g,pan):
        b=s.b.setdefault(bus,np.zeros((N_,2)));i=int(round(t*SR));a=max(0,-i);n=min(len(x)-a,N_-i-a)
        if n>0: th=(np.clip(pan,-1,1)+1)*np.pi/4;b[i+a:i+a+n]+=x[a:a+n]*db(g)*np.array([np.cos(th),np.sin(th)])*1.414
def tink(f0,tau=.28,seed=0,sec=1.6):
    """two beer bottles touch: ring modes of a glass cylinder (3 mm wall, 61 mm wide: 2.2 kHz and 2.83, 5.42, 8.77 times that), each a slightly split pair"""
    g=np.random.default_rng(seed);t=np.arange(int(sec*SR))/SR;x=np.zeros((len(t),2))
    for r,a,d in((1,1.,1.),(1.007,.45,.9),(2.83,.5,.5),(2.853,.28,.45),(5.42,.26,.26),(8.77,.10,.14)):
        if f0*r<19000: x+=(a*np.sin(2*np.pi*f0*r*t+g.random()*6.28)*np.exp(-t/(tau*d)))[:,None]*np.array([g.uniform(.7,1.),g.uniform(.7,1.)])
    k=int(.003*SR);x[:k]+=g.normal(size=(k,2))*.5*np.linspace(1,0,k)[:,None];x[:24]*=np.linspace(0,1,24)[:,None];return x
M=Mix();rng=np.random.default_rng(44)
def ir(k): return ld(k)[:int(2.2*SR)]
def rev(x,k,mix): h=ir(k);h=h/np.sqrt((h**2).sum(0).max());return x+db(mix)*np.stack([fftconvolve(x[:,c],h[:,c]) for c in(0,1)],1)[:len(x)]
# ---- the car along its own clock --------------------------------------------------------------------------------------------------
C0_,C1_=-6.,3.42;T_=np.arange(int((C1_-C0_)*SR))/SR+C0_
def car_source():
    n=C1_-C0_;rr=curve((0,1.50),(6,1.62),(7.7,1.80),(8.05,1.84),(8.25,1.45),(9.2,.95),(9.42,.85))
    e=loop('motor.auto.85',n,rr);e2=loop('motor.auto.67',n,lambda t:rr(t)*1.27,off=1.1);g=curve((-6,0),(1.9,0),(2.05,-1),(2.25,-9),(3.4,-13));eng=norm(e)*1.0+norm(e2)*.7;eng=np.tanh(eng*7)/7*1.25;eng*=db(g(T_))[:len(eng),None]
    ty=norm(loop('auto.klinker.50',n,1.28))*.9+norm(loop('auto.nat',n,1.15))*.8;ty*=db(curve((-6,0),(2.1,0),(2.4,-3),(3.4,-6))(T_))[:,None]
    ra=norm(loop('auto.binnen.rammel',n,1.1))*.30
    sk=np.zeros((len(T_),2))
    def put(k,a,b,t,g,r=1.):
        x=norm(speed(seg(k,a,b,.05,.10),r))*db(g);i=int((t-C0_)*SR);m=min(len(x),len(sk)-i);sk[i:i+m]+=x[:m]
    put(76804,7.46,9.3,2.16,2.,1.04);put(425861,6.02,7.9,2.30,-1.,.97);put(76806,7.18,8.8,2.62,-2.,1.0);sk[:]=bp(sk,260)
    return dict(motor=eng,band=ty+ra,slip=sk)
SRC=car_source()
def follow(shot,bus='auto',g=0.,gm=0.,gb=0.,gs=0.,c0=None,ref=3.2,pw=1.,air=22.):
    """what the camera of a shot hears of the car: distance, side, delay (so Doppler), air"""
    s=SH[shot];n=s['n'];t=np.arange(int(n/FPS*SR))/SR;k=np.linspace(0,n,n*2+1);c=np.array([s['clock'](q,n) for q in k]);E=[];A=[];P=[]
    listener = mix_camera.s06 if shot == 's06' else s['cam']
    for q,ck in zip(k,c): cc=listener(q,n,ck);E.append(np.asarray(cc['e'],float));A.append(np.asarray(cc['a'],float));P.append(shots.C0.carpose(ck)[1]+UP*.5)
    E,A,P=map(np.array,(E,A,P));d=P-E;r=np.linalg.norm(d,axis=1);f=A-E;f/=np.linalg.norm(f,axis=1,keepdims=True);rt=np.cross(f,UP);rt/=np.linalg.norm(rt,axis=1,keepdims=True);pan=(d*rt).sum(1)/np.maximum(r,1e-6);tk=k/FPS;R=np.interp(t,tk,r);C_=np.interp(t,tk,c)-R/343.;pn=np.interp(t,tk,pan)*.75
    gain=(ref/np.maximum(R,1.6))**pw;out=np.zeros((len(t),2))
    for q,(key,x) in enumerate(SRC.items()):
        p=(C_-C0_)*SR;i=np.clip(p.astype(int),0,len(x)-2);u=(p-i)[:,None];y=(x[i]*(1-u)+x[i+1]*u).mean(1);y=y*db((gm,gb,gs)[q]);out+=y[:,None]*np.stack([np.cos((pn+1)*np.pi/4),np.sin((pn+1)*np.pi/4)],1)*1.414
    out*=gain[:,None];far=np.clip((np.median(R)-6)/60,0,1);out=bp(out,hi=float(16500*(1-far)**2+1500*far+300)) if far>0 else out
    M.add(bus,ST[shot],fade(out,.004,.006),g,raw=True);return r
if True:
    # ---- s01 a canal at half past six -------------------------------------------------------------------------------------------------
    amb=loop('bed.gracht.dag',10);M.add('stad',0,amb,-9,env=curve((0,0),(.35,1),(5,1),(8.4,.8),(8.75,.0)));M.add('stad',0,loop('water.kade',5.2),-9,lo=250,env=curve((0,0),(.3,1),(4.4,.5),(5.1,0)));M.add('stad',0,loop('bed.iepen',9,off=4),-19,lo=900,env=curve((0,0),(1,1),(8,1),(8.75,0)))
    M.add('ver',.62,cut('vogel.meeuw',1),-21,-.55,hi=5200);M.add('ver',2.55,cut('fiets.bel',0),-19,.62,lo=600,hi=7000);M.add('ver',2.4,loop('fiets.rammel',1.6),-26,.6,lo=400);M.add('ver',3.55,cut('vogel.koet',2),-20,.35);M.add('ver',3.9,cut('vogel.koet',4),-23,.4)
    M.add('klein',1.25,cut('water.drup',3),-20,.1,hi=6000);M.add('klein',1.27,cut('water.plonsje',2),-27,.1)
    # ---- s02 the heron; something comes ---------------------------------------------------------------------------------------------------
    M.add('stad',5.0,loop('wind.oor',3.9),-24,hi=900,env=curve((0,0),(1,1),(3.6,1),(3.75,0)));M.add('klein',5.9,cut('water.drup',6),-20,-.2);M.add('ver',6.55,cut('vogel.kauw',3),-24,-.6)
    follow('s02',g=17.,gm=2,gb=0,pw=1.05)
    # ---- the hunt ----------------------------------------------------------------------------------------------------------------------
    follow('s03',g=2.5,gm=1.5,gb=1.);M.add('auto',ST['s03'],loop('water.fontein',1.667),-5,lo=1500,env=curve((0,.7),(1.6,1)));M.add('auto',ST['s03'],norm(np.repeat(rng.normal(size=(int(1.667*SR),1)),2,1)),0,hi=75)
    follow('s04',g=14.,gm=1,gb=1,pw=.9);M.add('auto',ST['s04'],loop('water.golfjes',1.667),-14)
    follow('s05',g=14.,gm=2,gb=0,pw=1.0,gs=-3);M.add('klein',ST['s05']+.42,cut('mens.kleren',2),-22,.1,lo=1200)
    x=loop('motor.binnen.85',1.25,1.72);M.add('auto',ST['s06'],x,-1);M.add('auto',ST['s06'],loop('auto.binnen.klinker',1.25,1.35),-1);M.add('auto',ST['s06'],loop('auto.binnen.rammel',1.25,1.1),-5);follow('s06',g=-16,gs=12)
    M.add('auto',ST['s06']+(1.93-1.44)/.96,speed(cut('auto.toeter',1),.985),2.,hi=5200)
    follow('s07',g=5.5,gm=1.,gb=1.,gs=2.);p7=ST['s07']+(2.66-2.2);M.add('auto',p7,seg(98335,2.75,5.2),2,-.2,lo=300);M.add('auto',p7-.02,cut('water.plons',3),0,.2,lo=500)
    follow('s08',g=15.,gs=5.,gb=-1);M.add('auto',ST['s08'],loop('auto.klinker.50',.8333,1.3),-9,env=curve((0,.2),(.83,1)))
    # ---- s09 iron, glass, stone ---------------------------------------------------------------------------------------------------------
    H=ST['s09'];K=lambda c:H+(c-3.27)/.14*.8333 if c<3.41 else ST['s09b']+(c-3.37)/.16*.8333 # car clock -> film
    M.add('klap',H-.004,seg(346300,3.62,6.4,.002,.8),7,lo=45);M.add('klap',H,cut('ding.botsing.zwaar',0),4);M.add('klap',H,speed(seg(118515,0,.9),.72),3);M.add('klap',H+.01,speed(seg(534161),.8),1,-.25);M.add('klap',H,seg(270297,12.35,15.2,.003,.9),0,wide=1.4)
    for c,g,p,r in((3.296,3,-.3,1.),(3.305,0,.1,.84),(3.318,1,.35,.71),(3.36,2,.2,.6)): M.add('klap',K(c),speed(seg(396688,*{0:(27.05,29.4),1:(28.75,31.2),2:(30.25,32.6)}[int(c*1000)%3],.001,.5),r),g-1,p)
    M.add('klap',K(3.30),seg(570008,0,5,.001,2.),3);M.add('klap',K(3.302),cut('ding.ruit',0),1,-.35);M.add('klap',K(3.31),speed(seg(320127,14.0,16.6,.002,.6),.62),0,-.2,lo=500);M.add('klap',K(3.345),speed(seg(341070,.28,2.4,.002,.6),.55),0,.4)
    M.add('klap',K(3.36),speed(seg(121659,.55,2.2),.62),4,.15);M.add('klap',K(3.33),speed(seg(329503,75.4,78.4,.01,.6),.6),-1,-.1);M.add('klap',K(3.40),speed(cut('fiets.val',0),.6),-2,.3);M.add('klap',K(3.44),speed(seg(567251,0,2.6),.6),-3,-.2);M.add('klap',K(3.48),speed(seg(508273,7.4,9.4),.45),1,0)
    # the crate of empties: nine break in the crate, the rest knock together
    M.add('klap',K(3.293),speed(cut('ding.ruit',1),1.35),0,-.45,lo=900);M.add('klap',K(3.304),speed(seg(320127,14.0,16.6,.002,.6),1.15),-1,-.35,lo=1200)
    for j,(c,f,g) in enumerate(((3.291,2210,1),(3.297,2480,-1),(3.303,2050,0),(3.312,2650,-3),(3.334,2300,-5),(3.352,2760,-7))): M.add('klap',K(c),tink(f,.16,j,.8),g-3,-.5+.12*j)
    M.add('klap',H+.12,norm(np.repeat(rng.normal(size=(int(1.7*SR),1)),2,1)),-6,hi=60,env=curve((0,0),(.05,1),(1.5,.5),(1.7,0)))
    # ---- s10 in the air: next to nothing ---------------------------------------------------------------------------------------------------
    A=ST['s10'];P_=ST['s10b'];L=(SH['s10']['n']+SH['s10b']['n'])/FPS
    M.add('lucht',A,loop('wind.oor',L+.42),-15,hi=520,env=curve((0,0),(.25,.5),(1.5,.9),(2.62,1.5),(2.73,.40),(4.17,.55),(4.5,0)))
    M.add('lucht',A+.07,speed(seg(346300,3.62,5.2,.002,.5),.34),-5,hi=210);M.add('lucht',A+.22,speed(seg(396688,27.05,29.4,.001,.6),.36),-17,.2,hi=1500);M.add('lucht',A+.33,speed(seg(341070,.28,2.4,.01,.8),.33),-22,-.3,hi=6000)
    w_=seg(157728,5.4,10.0,.3,.6);M.add('lucht',A+.58,bp(w_,2200),-13,-.35,env=curve((0,0),(.5,1),(1.90,1),(1.98,.55),(3.1,.55),(3.4,0)));M.add('lucht',P_+.60,speed(cut('fiets.bel',3),.92),-15,-.25,lo=900)
    M.add('lucht',P_-1.20,norm(np.repeat(rng.normal(size=(int(1.75*SR),1)),2,1)),5,lo=80,hi=800,env=curve((0,0),(.55,.16),(.85,.45),(1.08,1),(1.20,.8),(1.27,.09),(1.75,0)));M.add('lucht',P_-1.20,loop('motor.auto.67',1.75,curve((0,.80),(.95,.76),(1.2,.60),(1.75,.55))),-3,hi=900,env=curve((0,0),(.55,.18),(.85,.5),(1.08,1),(1.20,.7),(1.27,.07),(1.75,0)))
    # bottles touch in the air, slowed down with the picture: notes of the waltz (F), between the bells
    for j,(b,m,g,p) in enumerate(((44.5,84,-10,-.30),(45.0,89,-12.5,-.18),(48.5,93,-11.5,-.40),(48.75,88,-14.5,-.30),(50.9,89,-13,-.15),(51.6,84,-16,.05))): M.add('lucht',b*BT,rev(tink(440*2**((m-69)/12),.42,20+j,2.2),'ruimte.gracht',-8),g,p)
    # ---- s11 a tonne and a half of car -----------------------------------------------------------------------------------------------------
    S=ST['s11']+10/24
    M.add('water',S-.003,speed(seg(273834,.155,3.4,.002,1.),.58),7);M.add('water',S,speed(seg(482952,.10,3.6,.002,1.),.55),4,-.25);M.add('water',S+.01,speed(seg(536740,.09,2.9,.002,.7),.62),5,.25);M.add('water',S,speed(seg(121659,.55,1.5,.002,.3),.42),3,hi=900);M.add('water',S+.02,speed(cut('water.plons',0),.6),2);M.add('water',S+.09,speed(cut('water.plons',6),.72),1,.4)
    M.add('water',S+.004,seg(273834,.155,3.4,.001,.8),6,-.1,lo=220,wide=1.3);M.add('water',S+.03,seg(536740,.09,2.9,.001,.7),5,.3,lo=250);M.add('water',S+.07,seg(482952,.10,3.6,.002,1.),4,-.35,lo=250);M.add('water',S+.36,speed(seg(273834,.155,3.4,.002,.8),.86),1,.25,lo=300);M.add('water',S+.62,seg(482952,.10,3.6,.002,1.),-2,.1,lo=350)
    M.add('water',S-.02,seg(196676,.55,6.2,.02,2.5),3,lo=350,env=curve((0,0),(.10,1.),(.9,.8),(2.6,.35),(5.2,0)),wide=1.4);M.add('water',S+.15,seg(583301,8,14,.5,2.5),0,lo=500,env=curve((0,0),(.7,.7),(1.7,1),(2.55,.8),(3.2,.35),(5.5,0)),wide=1.5)
    for j in range(46): t=S+.9+2.6*rng.beta(1.3,2.0);M.add('water',t,speed(cut('water.plonsje',int(rng.integers(1,7))),rng.uniform(.6,1.25)),rng.uniform(-19,-8),rng.uniform(-.9,.9))
    # ---- s12 the heron, and what comes down -------------------------------------------------------------------------------------------------
    Q=ST['s12'];M.add('klein',Q,loop('water.deining',2.6),-7,hi=2600,env=curve((0,0),(.05,1),(2.45,1),(2.55,0)));M.add('klein',Q+.1,loop('bed.regen.straat',2.5),-13,lo=700,env=curve((0,0),(.5,.5),(1.2,1),(2.3,.8),(2.4,0)))
    for j,b in enumerate((0,.5,1,2,2.5,3,4,5)): t=Q+b*BT;M.add('klein',t,speed(cut('water.plonsje',1+j%6),(1.25,.9,1.1,.8,1.0,.7,.85,.62)[j]),-6,(.25,-.35,.5,-.1,-.5,.2,-.3,.1)[j]);M.add('klein',t,cut('water.drup',j%12),-9,(.25,-.35,.5,-.1,-.5,.2,-.3,.1)[j])
    for j in range(26): M.add('klein',Q+2.4*rng.beta(1.6,1.5),cut('water.drup',int(rng.integers(0,12))),rng.uniform(-23,-13),rng.uniform(-.8,.8))
    def slap(f,g,r,pan,j): # a wet fish on wet stone: flank, weight, water; the peak on the frame
        t=Q+f/FPS;M.add('klein',t-.016/r,speed(cut('mens.klap',j),r),g,pan);M.add('klein',t-.022/r,speed(cut('mens.val',2),r),g-6,pan,hi=900);M.add('klein',t-.017,cut('stap.rubber.nat',1),g-5,pan);M.add('klein',t+.004,speed(cut('water.plonsje',6),r*.9),g-4,pan)
    slap(20,7.,.80,.30,2);slap(30,4.,.95,.32,5);slap(37,-2.,1.15,.33,4)
    M.add('klein',Q+35.2/FPS,speed(cut('mens.kleren',5),1.9),-12,.18,lo=900);M.add('klein',Q+40/FPS-.006,speed(cut('ding.plank',2),1.75),3.,.32);M.add('klein',Q+40/FPS-.003,speed(cut('ding.plank',3),2.3),-5,.32);M.add('klein',Q+40/FPS,speed(cut('water.plonsje',1),1.1),-5,.32) # the bill
    for f,g in((44,-9),(48.3,-10),(52.6,-12),(57,-13)): M.add('klein',Q+f/FPS-.012,speed(cut('stap.rubber.nat',(3,5,4,3)[int(f)%4]),1.35),g,.30);M.add('klein',Q+(f+1.5)/FPS,cut('water.drup',int(f)%12),g-6,.30) # its tail
    # ---- s13 under water --------------------------------------------------------------------------------------------------------------------
    U=ST['s13'];M.add('onder',U-.02,loop('water.onder',3.8,off=2),-2,env=curve((0,0),(.03,1),(3.7,1),(3.77,0)));M.add('onder',U,seg(67882,.02,6.,.002,2.),1,env=curve((0,1),(1.6,.5),(3.7,.12)))
    M.add('onder',U+.05,seg(68312,1.5,5.2,.05,.4),-5,.1);M.add('onder',U+.35,speed(seg(585259,60,66),.7),-6,-.2);M.add('onder',U+1.2,speed(seg(113700,40,46),.55),-10,.35);M.add('onder',U+2.45,speed(seg(585259,100,103),.5),-5,.1)
    M.add('onder',U+.25,speed(cut('motor.uit',0),.62),0,hi=420);M.add('onder',U+1.0,speed(seg(380005,3.0,7.4,.3,.6),.52),-6,.1,hi=900)
    G=U+2.35;M.add('onder',G,speed(seg(121659,.55,2.2),.40),4,hi=420);M.add('onder',G+.02,speed(seg(534161),.5),-1,hi=1500);M.add('onder',G+.05,speed(seg(270297,12.35,14.6,.003,.6),.35),-1,hi=260);M.add('bel',G+.17,speed(cut('fiets.bel',5),.72),-5,.18,hi=4200);M.add('bel',G+.42,speed(cut('fiets.bel',6),.66),-13,.3,hi=3500)
    def tik(bus,t,g,**k): M.add(bus,t,seg(94999,4.235,4.36,.001,.03),g,**k)
    for b,g in((72,0),(73,-3),(74,0)): tik('onder',b*BT,-5+g)
    # ---- s14 nothing the matter ---------------------------------------------------------------------------------------------------------------
    V=ST['s14'];e=V+shots.WIELT;M.add('stad',V,loop('bed.gracht.dag',3.8,off=20),-9,env=curve((0,0),(.12,1),(3.7,1),(3.76,.7)));M.add('stad',V,loop('water.deining',3.8,off=5),-14,.1,env=curve((0,0),(.1,1),(1.5,.6),(3.75,.4)))
    M.add('klein',V,loop('fiets.band.klinker.9',shots.WIELT+.05),-7,-.05,env=curve((0,.7),(1.55,1),(1.76,.9),(1.79,0)));M.add('klein',V+.02,bp(seg(157728,6.0,8.0,.05,.03),2000)[:int((shots.WIELT+.02)*SR)],-13,-.05);M.add('klein',e-.02,cut('ding.paal',0),-16,-.05);M.add('klein',V+2.5,cut('water.plons',5),-1,-.05);M.add('klein',V+2.5,speed(cut('water.plonsje',0),.62),2,-.05)
    M.add('ver',V+3.12,cut('fiets.bel',7),-14,.55,lo=600,hi=6500);M.add('ver',V+3.35,cut('fiets.bel',7),-16,.6,lo=600,hi=6500)
    # ---- s15 half past six --------------------------------------------------------------------------------------------------------------------
    Z=ST['s15'];M.add('stad',Z,loop('bed.gracht.nacht',11.3,off=8),-9,env=curve((0,.5),(1,1),(6,1),(8.3,.35),(9.6,.5),(10.6,.45),(11.2,0)));M.add('klein',Z,loop('water.romp',6.3),-9,env=curve((0,0),(.3,1),(5.9,1),(6.25,0)))
    for j,(t,g) in enumerate(((1.15,-13),(1.55,-10),(1.93,-8),(2.24,-8))): M.add('klein',Z+t,seg(596541,.12+.745*j,.12+.745*j+.6,.05,.15),g,.25-.1*j,lo=90)
    for t,g in((2.37,-13),(2.50,-11),(2.92,-16)): M.add('klein',Z+t,cut('ding.paal',1),g-4,.05,lo=700,hi=5200);M.add('klein',Z+t,cut('water.drup',2),g,.05)
    for b in range(84,99,2): tik('klein',b*BT,-27,hi=900);tik('klein',(b+1)*BT,-29,hi=800)
    M.add('ver',Z+4.55,cut('vogel.koet',6),-24,-.5)
    for b,g in((93,-5),(96,-5)): M.add('klok',b*BT,speed(ld('klok.wester.uur'),1.0205),g,-.12,lo=90)
    # ---- s16 ----------------------------------------------------------------------------------------------------------------------------------
    M.add('klok',99*BT,speed(ld('klok.wester.uur'),1.0205),-9,-.12,lo=90,env=curve((0,1),(1.5,.6),(3,0)))
    X=106.35*BT;M.add('klein',X,speed(cut('vogel.reiger',0),.86),-6,.05);M.add('klein',X+.33,speed(seg(585259,2.0,2.6,.01,.1),.8),-12,-.1)
def master(M,music=True,t0=0.,t1=DUR):
    n=N_;sd=ROOT+'geluid/stem'+('-'+SNIT if SNIT else '');S={k:decode(f'{sd}/{k}.wav').astype('f8') if os.path.exists(f'{sd}/{k}.wav') else np.zeros((1,2)) for k in ('ver','nader','bel','str','sl','orgel','kop','sub','val','lucht','orgel2','onder','diep','ver2','str2','bel2','sl2','slot','kop2')};S={k:np.concatenate([v,np.zeros((max(0,n-len(v)),2))])[:n] for k,v in S.items()};t=np.arange(n)/SR
    def au(*P): return db(np.interp(t,*zip(*P)))[:,None]
    st=lambda s: nw(ST[s]) if nw(ST[s]) is not None else [z for a,b,z,k in SEG if k==s][0]
    S0=min([z for _,_,z,k in SEG if k=='s09'] or [st('s09')]) if SNIT else ST['s09']
    S['ver']=rev(bp(bp(S['ver'],170),None,2700),'ruimte.gracht',-4)*db(-7);S['nader']=rev(bp(S['nader'],110,5200),'ruimte.straat',-7)*(db(1.5) if SNIT else au((5,-7),(8.6,-2)));S['ver2']=rev(bp(S['ver2'],150,3600),'ruimte.gracht',-6)*db(-8.5)
    S['onder']=bp(bp(S['onder'],None,760,4),60)*db(1.);S['diep']*=db(3);S['val']*=db(-4);S['orgel2']*=db(-3.5);S['slot']*=db(-.5);S['kop2']*=db(-1.5);S['sl2']*=db(-2);S['str2']*=db(-1);S['orgel']*=db(-4.5);S['kop']*=db(-3.);S['str']*=db(-3);S['bel']*=db(1.);S['lucht']*=db(4);S['sub']*=db(1)
    mus=sum(S.values()) if music else 0*S['ver']
    # the hunt seen from inside: the waltz comes out of the car radio
    a,b=int(st('s06')*SR),int(st('s07')*SR);r=mus[a:b].mean(1,keepdims=True);q=bp(np.tanh(r*5)/5,420,3400,3);mus[a:b]=fade(np.repeat(q*db(1.5),2,1)+bp(mus[a:b],None,150)*db(-6),.008,.008)
    B=M.b;fx=dict(stad=0,ver=0,klein=0,auto=0,klap=0,water=0,lucht=0,onder=0,bel=0,klok=0);G=dict(stad=-2,ver=-1,klein=0,auto=-3.5,klap=.5 if SNIT else 2.2,water=.8 if SNIT else 2.8,lucht=0,onder=2,bel=0,klok=0);R_=dict(ver=('ruimte.gracht',-3),auto=('ruimte.straat',-13),klap=('ruimte.gracht',-9),water=('ruimte.gracht',-11),klein=('ruimte.straat',-15),lucht=('ruimte.gracht',-8),klok=('ruimte.gracht',-4),bel=('ruimte.brug',-6))
    out=np.zeros((n,2))
    for k in fx:
        if k not in B: continue
        x=B[k]
        if k=='onder': x=bp(x,None,1500,2)
        if k in R_: x=rev(x,*R_[k])
        if SNIT and k=='water': z8=st('s15');x=x*db(np.interp(t,[0,z8-.02,z8+.22,z8+1.2],[0,0,-15,-26]))[:,None] # the cut to the calm canal
        fx[k]=x*db(G[k]);out+=fx[k]
    # the picture cuts to silence and back; tails of the crash may not run into the air, nor the air into the water
    def gate(x,a,b,keep=.0,f=.012): i,j,m=int(a*SR),int(b*SR),int(f*SR);e=np.ones(n);e[i:j]=keep;e=np.convolve(e,np.ones(m)/m,'same');return x*e[:,None]
    A,Sx=st('s10'),st('s11')+10/24
    loud=out-fx['lucht'];loud=gate(loud,A,Sx-.004,.0);mus_=mus-S['bel']-S['lucht'];mus_=gate(mus_,A+.05,Sx-.004,.0) # what sounds in the air: bells, high strings, wind
    w_=loud-fx['onder']-fx['bel'];mx=mus_
    if not SNIT: U,V=st('s13'),st('s14');i,j=int(U*SR),int(V*SR);w_[i:j]=bp(w_[i:j],None,420,2)*db(-6);w_=gate(w_,V-.004,V+.004);mx=gate(mus_,V-.02,st('s15')-.01,.0,.02)
    duck=np.interp(t,[0,S0-.05,S0,S0+.95,S0+1.65,Sx-.01,Sx,Sx+.5,Sx+1.3,60],[0,0,-6,-4,-2,0,-7,-4,-1.5,0])
    tot=w_+fx['onder']+fx['bel']+fx['lucht']+(mx+S['bel']+S['lucht'])*db(-2.5)*db(duck)[:,None]
    tot=bp(tot,26);return tot,fx,mus
def loudness(x):
    import re;p=ROOT+'geluid/_lu.wav';wav(p,x);o=subprocess.run(['ffmpeg','-hide_banner','-nostats','-i',p,'-af','ebur128=peak=true','-f','null','-'],capture_output=True,text=True).stderr;s=o[o.rindex('Summary'):];return float(re.search(r'I:\s+(-?[\d.]+)',s).group(1)),float(re.search(r'LRA:\s+([\d.]+)',s).group(1)),float(re.search(r'Peak:\s+(-?[\d.]+)',s).group(1))
def wav(p,x):
    from scipy.io import wavfile;wavfile.write(p,SR,np.asarray(x,'f4'))
def limit(x,ceil=-1.3,look=.004,rel=.09):
    """gain is pulled down before a peak arrives and let go slowly"""
    from scipy.ndimage import minimum_filter1d
    up=resample_poly(x,4,1,axis=0);pk=np.abs(up).max(1).reshape(-1,4).max(1)[:len(x)];g=np.minimum(1,db(ceil)/np.maximum(pk,1e-9));w=int(look*SR);g=minimum_filter1d(g,2*w+1);a=np.exp(-1/(rel*SR));o=np.empty_like(g);v=1.
    for i,q in enumerate(g): v=q if q<v else a*v+(1-a)*q;o[i]=v
    k=np.hanning(w+2)[1:-1];o=np.convolve(o,k/k.sum(),'same');return x*np.minimum(o,g*1.02)[:,None]
def finish(tot,target=-14.5,sec=DUR):
    x=tot[:int(sec*SR)].copy();x=fade(x,.002,.12);g=0
    for _ in range(4):
        y=limit(np.tanh(x*db(g)*.9)/.9);I_,L,P=loudness(y);g+=target-I_
        if abs(target-I_)<.15: break
    print('loudness %.1f LUFS, range %.1f LU, peak %.1f dBTP, gain %.1f dB'%(I_,L,P,g));return y
if __name__=='__main__':
    E_='-'+SNIT if SNIT else '';out=sys.argv[1] if len(sys.argv)>1 else ROOT+f'geluid/mokum{E_}.wav';tot,fx,mus=master(M);y=finish(tot);wav(out,y);wav(ROOT+f'geluid/alleen-geluid{E_}.wav',sum(fx.values())[:len(y)]);wav(ROOT+f'geluid/alleen-muziek{E_}.wav',mus[:len(y)]);None if SNIT else json.dump(sorted(USED),open(ROOT+'geluid/gebruikt.json','w'))
    for k,A_,B_ in ([(k,ST[k],ST[k]+SH[k]['n']/FPS) for k in ORDER] if not SNIT else [(k,z,z+b-a) for a,b,z,k in SEG]): a,b=int(A_*SR),int(B_*SR);z=y[a:b];print(k,'%5.2f  rms %6.1f  peak %5.1f | fx %6.1f  music %6.1f'%(A_,20*np.log10(rms(z)),20*np.log10(np.abs(z).max()+1e-9),20*np.log10(rms(sum(fx.values())[a:b])),20*np.log10(rms(mus[a:b]))))
