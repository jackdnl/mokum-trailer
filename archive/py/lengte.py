"""lengte.py : has every clip as many frames as the take asks for (the player draws nothing past the end, without a word), does every frame of a take have the clips it had at its neighbours, and how many records per frame"""
from film_paths import ROOT
import struct,json,os,numpy as np,sys
R=ROOT;B=R+'engine/';C={}
def tab(f):
    if f not in C:
        with open(f,'rb') as h:
            n=struct.unpack('<4sIQ',h.read(16))[2];d=json.loads(h.read(n));F=d.get('frames') or {'n':0};b=16+n;b+=-b%16
            if not F['n']: C[f]=None
            else: h.seek(b+F['o']);C[f]=np.frombuffer(h.read(8*F['n']),'<u4').reshape(-1,2)
    return C[f]
import collections
for kind in('vol','klad','foto'):
    for t in sorted(os.listdir(R+'takes/'+kind)):
        name=t[:-5];want='s01 s02 s03 s04 s05 s06 s07 s08 s09 s09b s10 s10b s11 s12 s13 s14 s15 v1 v2 v3 v4 v5 v5b v6 v6b v7 v8 foto1 foto2 foto3'.split()
        if name not in want or (kind=='foto' and name not in('foto1','foto2','foto3','v8','s09b','s11','s10')): continue
        T=json.load(open(f'{R}takes/{kind}/{t}'));cov=collections.defaultdict(lambda:np.zeros(T['n'],int))
        for c in T['clips']:
            f=os.path.normpath(B+c['f'])
            if not os.path.exists(f): print(kind,name,'MISSING FILE',c['f']);continue
            q=tab(f);k=c['b']-c['a'];base=os.path.basename(f);stem=base[:-5].rsplit('-',1)[0] if base[:-5].rsplit('-',1)[-1].isdigit() and len(base[:-5].rsplit('-',1)[-1])==3 else base[:-5]
            if q is None: print(kind,name,base,'no frame table');continue
            if len(q)<k: print(kind,name,base,'has',len(q),'frames, asked',k)
            cov[stem][c['a']:c['b']]+=1
            z=[c['a']+i for i in range(k) if i<len(q) and q[i,1]==0]
            if z: print(kind,name,base,'empty frames',z[:3],'..',z[-1],len(z))
        for s,v in cov.items():
            if (v!=1).any(): print(kind,name,s,'covers frames',np.flatnonzero(v).min(),'to',np.flatnonzero(v).max(),'of',T['n'],'double' if (v>1).any() else '')
print('looked at',len(C),'clips')
