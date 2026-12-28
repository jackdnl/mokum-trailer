"""band.py: plays notes of the sampled orchestra (VSCO 2 CE, CC0) into named stems. Times in beats; a beat is 10 frames of 1/24 s."""
import sys
import re,json,functools
from scipy.ndimage import map_coordinates
from klank import *
I=ROOT+'geluid/instr/';BEAT=10/24.;TOON=json.load(open(I+'toon.json'))
def _fix(k,L):
    """the organ stops sound in octaves: take the key from the file name, the fine tuning from the measurement"""
    o=[]
    for p,m in L:
        b=os.path.basename(p)
        if 'Man3Open' in b: n=35+int(b.split('_')[-1][:-4])
        elif 'Man3Quiet' in b: n=int(b.split('_')[2])-86
        elif 'Pedal_' in b: continue
        elif 'PedalQuiet' in b: continue
        else: o.append((p,m));continue
        d=m-n;d-=12*np.round(d/12);o.append((p,n+(d if abs(d)<.4 else 0)))
    return o
TOON={k:_fix(k,v) for k,v in TOON.items()}
@functools.lru_cache(4000)
def smp(p):
    """sample, onset (s), level: rms of its loudest 60 ms"""
    x=decode(I+p).astype('f4');e=np.abs(x).max(1);pk=e[:int(.8*SR)].max() if len(e)>SR else e.max();on=int(np.argmax(e>pk*.22));w=int(.06*SR);q=np.convolve((x**2).mean(1),np.ones(w)/w,'same');return x,on,float(np.sqrt(q.max())+1e-9)
def layer(p): m=re.search(r'_v(\d)',p);return int(m.group(1)) if m else 1
class Band:
    def __init__(s,beats,seed=1,cut=None): s.n=int(beats*BEAT*SR)+6*SR;s.bus={};s.g=np.random.default_rng(seed);s.cut=cut
    def at(s,beat,dur=None):
        """cut = [(from beat, to beat, new place)]: where a note goes in a shorter version, or None"""
        if s.cut is None: return beat,dur
        for a,b,z in s.cut:
            if a-1e-6<=beat<b-1e-6: return z+beat-a,dur
        for a,b,z in s.cut:
            if dur is not None and beat<a and beat+dur>a+.4: return z,beat+dur-a # it was already sounding
    def add(s,bus,t,x,gain=1.,pan=0.,on=0):
        """x starts so that its sample `on` falls on second t"""
        b=s.bus.setdefault(bus,np.zeros((s.n,2),'f4'));i=int(round(t*SR))-on;a=max(0,-i);n=min(len(x)-a,s.n-i-a)
        if n>0: th=(pan+1)*np.pi/4;b[i+a:i+a+n]+=x[a:a+n]*(gain*np.array([np.cos(th),np.sin(th)])*1.414).astype('f4')
    def note(s,bus,kit,beat,dur,midi,db_=0.,pan=0.,vel=.7,rel=.07,cents=0.,vib=0.,trem=0.,bend=None,hum=.004,att=0.,tone=None):
        """dur in beats; None = let it ring. bend(t seconds)->semitones"""
        q=s.at(beat,dur)
        if q is None: return
        beat,dur=q
        L=TOON[kit];d=np.array([abs(m-midi) for _,m in L]);near=[L[i] for i in np.flatnonzero(d<=d.min()+.6)];lay=sorted({layer(p) for p,_ in near});l=lay[min(len(lay)-1,int(vel*len(lay)))];near=[q for q in near if layer(q[0])==l];p,m=near[int(s.g.integers(len(near)))]
        x,on,lv=smp(p);r=2**((midi+cents/100-m)/12);t=beat*BEAT+s.g.normal(0,hum);sec=None if dur is None else dur*BEAT;N=int(min(len(x)/r,(sec+rel+on/SR/r)*SR if sec is not None else 1e12));k=np.arange(N)
        if vib or bend is not None: u=(k/SR-on/SR/r).clip(0);c=(vib/100*np.sin(2*np.pi*5.7*u+s.g.random()*6) if vib else 0)+(bend(u) if bend is not None else 0);pos=np.cumsum(r*2**(c/12))-r
        else: pos=k*r
        y=np.stack([map_coordinates(x[:,c],[pos],order=1 if r<1.02 and not vib else 3,mode='constant') for c in (0,1)],1);e=np.ones(N)
        if sec is not None: q=(k/SR-on/SR/r-sec)/rel;e*=np.where(q>0,.5+.5*np.cos(np.pi*q.clip(0,1)),1.)
        if att: e*=np.clip(k/SR/att,0,1)**1.5
        if trem: e*=1+trem*np.sin(2*np.pi*5.7*k/SR+1.)
        if tone: y=bp(y,hi=tone)
        s.add(bus,t,y*e[:,None].astype('f4'),db(db_-20)/lv,pan,int(on/r))
    def hit(s,bus,path,beat,db_=0.,pan=0.,rate=1.,rev=False,cut=None,sec=None):
        """an unpitched sample; db relative to full scale -20; rev: played backwards, ending on the beat"""
        q=s.at(beat-(1e-3 if rev else 0))
        if q is None: return
        beat=q[0];x,on,lv=smp(path)
        if rate!=1: k=np.arange(int(len(x)/rate))*rate;x=np.stack([np.interp(k,np.arange(len(x)),x[:,c]) for c in(0,1)],1).astype('f4');on=int(on/rate)
        if sec: n=int(sec*SR)+on;x=x[:n]*np.clip((n-np.arange(min(n,len(x))))/(.25*sec*SR),0,1)[:,None].astype('f4')
        if cut: x=bp(x,**cut).astype('f4')
        if rev: x=x[on:][::-1];on=len(x)
        s.add(bus,beat*BEAT,x,db(db_-20)/lv,pan,on)
    def chord(s,bus,kit,beat,dur,notes,db_=0.,spread=.5,**k):
        for i,m in enumerate(notes): s.note(bus,kit,beat,dur,m,db_,pan=(spread*(2*i/(len(notes)-1)-1) if len(notes)>1 else 0),**k)
def room(sec=1.9,pre=.018,bright=5200,seed=3,dens=1.):
    """a hall: noise that loses its highs first"""
    g=np.random.default_rng(seed);n=int(sec*1.6*SR);t=np.arange(n)/SR;o=np.zeros((n,2))
    for lo,hi,k in((None,220,.9),(220,900,1.),(900,3000,.82),(3000,bright,.5),(bright,None,.26)): z=g.normal(size=(n,2));z=bp(z,lo,hi if hi else None) if lo and hi else bp(z,lo,hi);o+=z*np.exp(-6.9*t/(sec*k))[:,None]
    a=np.clip(t/.03,.25,1);o*=a[:,None];o=np.concatenate([np.zeros((int(pre*SR),2)),o]);return (o/np.sqrt((o**2).sum(0))).astype('f4')
def wet(x,ir,mix): y=np.stack([fftconvolve(x[:,c],ir[:,c]) for c in(0,1)],1)[:len(x)];return x+mix*y
