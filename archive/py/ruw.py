"""ruw.py out.mset x0 z0 x1 z1 : raw export of the game's own geometry of an area (baseline look)"""
import sys
from stad import *
from mset import *
import mapbox_earcut as ear
out=sys.argv[1];x0,z0,x1,z1=map(float,sys.argv[2:6]);S=Set()
def pore(q):
    return q[...,2],q[...,3]/127.5-1,q[...,1]/127.5-1,q[...,0]
for f,pk in (('grond','grond-prints'),('kades','kades-prints'),('daken','daken-prints'),('stoepen','grond-prints')):
    P=prints(pk);G={}
    for i,j,t in tiles(f,x0,z0,x1,z1):
        lay=t['layer'][t['tri'][:,0]]
        for l in np.unique(lay): G.setdefault(int(l),[]).append((t,t['tri'][lay==l]))
    for l,L in G.items():
        p,n,u,c,T,o=[],[],[],[],[],0
        for t,tr in L:
            k,inv=np.unique(tr,return_inverse=True);p.append(t['p'][k]);n.append(t['n'][k]);u.append(t['uv'][k]);c.append(t['rgb'][k]);T.append(inv.reshape(-1,3)+o);o+=len(k)
        p,n,u,c,T=map(np.concatenate,(p,n,u,c,T));u=np.stack([u[:,0],1-u[:,1]],1);skin,po,_=P[l];ro,nx,ny,me=pore(po)
        m=S.mat(a=[1,1,1],r=1.0,ta=S.image(skin,key=(pk,l,'a')),tn=S.normal(nx,ny,key=(pk,l,'n')),tr1=S.image(ro,key=(pk,l,'r')))
        S.put(S.mesh(p,n,u,T,paint=lin(c)),m)
for i in range(math.floor(x0/96),math.floor(x1/96)+1):
    for j in range(math.floor(z0/96),math.floor(z1/96)+1):
        for s,l in gevels(i,j):
            im=l(3)
            if im is None: im=l(2)
            if im is None: continue
            ax,az,bx,bz=[v*.01 for v in s['p']];w=math.hypot(bx-ax,bz-az);o=np.array(s['o'],float).reshape(-1,2)*.01;W=s['w']*.01
            top,bot=s['top']*.01,s['bot']*.01;poly=np.vstack([[[0,bot]],[[W,bot]],o[::-1]]);poly[:,0]=np.clip(poly[:,0],0,W)
            tri=ear.triangulate_float64(poly,np.array([len(poly)])).reshape(-1,3)
            if not len(tri): continue
            dx,dz=(bx-ax)/w,(bz-az)/w;p=np.stack([ax+poly[:,0]*dx*w/W,poly[:,1],az+poly[:,0]*dz*w/W],1);nr=np.array([-dz,0,dx]);p+=nr*.03
            f=np.cross(p[tri[0][1]]-p[tri[0][0]],p[tri[0][2]]-p[tri[0][0]])
            if f@nr<0: tri=tri[:,::-1]
            a=im[...,3:]/255. if im.shape[2]==4 else 1.;c=(im[...,:3]*a+np.array([40,36,34])*(1-a)).astype('u1')
            S.put(S.mesh(p,np.tile(nr,(len(p),1)),np.stack([poly[:,0]/W,(poly[:,1]-bot)/(top-bot)],1),tri),S.mat(a=[1,1,1],r=.8,ta=S.image(c,90),clamp=True))
# still water, a plain dark mirror
y=-1.27;q=np.array([[x0-200,y,z0-200],[x1+200,y,z0-200],[x1+200,y,z1+200],[x0-200,y,z1+200]]);S.put(S.mesh(q,np.tile([0,1,0],(4,1)),None,[[0,2,1],[0,3,2]]),S.mat(a=[.012,.014,.009],r=.06,bior=1.33))
S.save(out)
