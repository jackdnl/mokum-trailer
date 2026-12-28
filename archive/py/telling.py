"""telling.py : do the record tables of all finished clips add up? first of a frame must be the sum of the counts before it, or the loader reads too few records. This check leaves all files untouched."""
from film_paths import ROOT
import struct,json,os,sys,numpy as np
D=ROOT+'clips/vol/';bad=[]
for f in sorted(os.listdir(D)):
    if not f.endswith('.mset') or f[0]=='.': continue
    with open(D+f,'rb') as h:
        magic,v,n=struct.unpack('<4sIQ',h.read(16));d=json.loads(h.read(n));F=d.get('frames') or {};k=F.get('n',0)
        if not k: continue
        base=16+n;base+=-base%16;h.seek(base+F['o'])
        t=np.frombuffer(h.read(8*k),'<u4').reshape(-1,2).copy();first,cnt=t[:,0].astype('i8'),t[:,1].astype('i8');tot=int(cnt.sum());need=int((first+cnt).max());cum=np.r_[0,np.cumsum(cnt)[:-1]]
        if need<=tot and (cnt[first!=cum]==0).all(): continue
        fail=[i for i in range(k) if first[i]+cnt[i]>tot];bad.append(f);print(f,'frames',k,'records',tot,'needed',need,'frames that fail',fail,flush=True)
print(len(bad),'clips with gaps')
