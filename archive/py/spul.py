"""spul.py out.mset x0 z0 x1 z1 cx cz : street furniture, trees, parked cars, boats of an area; detail by distance to (cx,cz)"""
import sys
from kits import *
out=sys.argv[1];x0,z0,x1,z1,cx,cz=map(float,sys.argv[2:8]);S=Set();n=0
G={'iep':2,'linde':2,'plataan':2,'kastanje':2,'jong':2,'wagen':4,'stal':8,'fiets':8}
for k,x,y,z,yaw,size,c,seed in inboedel(x0,z0,x1,z1):
    if size<.05: continue
    d=math.hypot(x-cx,z-cz);h=kit_(k)[1];L=len(h['lods']);big=h['box'][4]
    lod=0 if d<18+big*3 else 1 if d<60+big*4 else 2
    if d>140 and big<3: continue
    try: add(S,k,x,y,z,yaw,size,int(c),min(lod,L-1),G.get(k.split('-')[0],1));n+=1
    except Exception as e: print('!',k,e)
print(n,'objects');S.save(out)
