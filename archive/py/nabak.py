"""nabak.py [NAME..]: bakes every final clip again next to the old one, compares the two, and replaces the old one only when something differs"""
import os,sys,time;os.environ['LO']='0';os.environ.setdefault('RUN','fijn');os.environ['VOL']='nieuw'
import struct
from clips import *
from neem import step
import stills
def parse(f): h=open(f,'rb');m,v,n=struct.unpack('<4sIQ',h.read(16));H=json.loads(h.read(n));return H,16+n+(-(16+n)%16),h
def near(a,b):
    if isinstance(a,dict): return isinstance(b,dict) and a.keys()==b.keys() and all(near(a[k],b[k]) for k in a)
    if isinstance(a,list): return isinstance(b,list) and len(a)==len(b) and all(near(x,y) for x,y in zip(a,b))
    if isinstance(a,float) or isinstance(b,float): return abs(a-b)<=.012*max(abs(a),abs(b),1e-3)
    return a==b
def same(f,g):
    A,a,p=parse(f);B,b,q=parse(g)
    if not near(A,B): return 'header '+' '.join(k for k in A if not near(A[k],B.get(k)))
    p.seek(a);q.seek(b);o=0
    while True:
        x,y=p.read(1<<24),q.read(1<<24)
        if x!=y: i=next((j for j in range(0,min(len(x),len(y)),4) if x[j:j+4]!=y[j:j+4]),-1);return f'data at {o+i}'
        if not x: return ''
        o+=len(x)
for q_ in sys.argv[1:] or [k for k in ORDER+VERT if not SH[k].get('card')]+list(stills.F3):
    q,_,frm=q_.partition(':');n=SH[q]['n'];os.environ['LODH']='1920' if q[0]=='v' else '2160' if q[0]=='f' else '1080'
    for a in range(int(frm or 0),n,step(q)):
        s=time.time();f=f'{ROOT}clips/vol/{q}-{a:03d}.mset';g=f'{ROOT}clips/nieuw/{q}-{a:03d}.mset';make(q,piece=(a,min(n,a+step(q))));d=same(f,g) if os.path.exists(f) else 'was not there'
        if d: os.replace(g,f)
        else: os.remove(g)
        print('CHECK',time.strftime('%H:%M:%S'),q,a,'same' if not d else 'REPLACED: '+d,'%.0f s'%(time.time()-s),flush=True)
