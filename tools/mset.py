"""mset.py: write scene sets for the Bloodshot loader (src/geometry/io/mset3d.blood). Y up, metres, UV origin bottom left."""
import json,struct,io,os,itertools,numpy as np
DISK=os.path.join(os.environ.get('MOKUM_ROOT','.'),'cache','img','')
MAX=int(os.environ.get('MSET_MAX','0')) # scouting: shrink every picture to this many pixels
class Set:
    _n=itertools.count(1)
    def __init__(s): s.uid=next(Set._n);s.blob=[];s.at=0;s.images=[];s.meshes=[];s.mats=[];s.inst=[];s._img={}
    def _put(s,b):
        pad=-s.at&15
        if pad: s.blob.append(b'\0'*pad);s.at+=pad
        o=s.at;s.blob.append(b);s.at+=len(b);return o
    def image(s,a,q=93,png=False,key=None,lo=None):
        """BGR(A)/grey array or encoded bytes -> 1-based map id"""
        if key is not None and key in s._img: return s._img[key]
        fn=None
        if callable(a): # lazy picture: keep the encoded file on disk
            os.makedirs(DISK,exist_ok=True)
            import hashlib
            fn=DISK+hashlib.sha1(repr((key,q,png,lo or 0,MAX)).encode()).hexdigest()
            a=open(fn,'rb').read() if os.path.exists(fn) else a()
            if isinstance(a,bytes): fn=None
        if isinstance(a,(bytes,bytearray)): b=bytes(a)
        else:
            import cv2
            a=np.ascontiguousarray(a)
            if MAX and max(a.shape[:2])>(lo or MAX):
                f=(lo or MAX)/max(a.shape[:2]);a=cv2.resize(a,(max(1,round(a.shape[1]*f)),max(1,round(a.shape[0]*f))),interpolation=cv2.INTER_AREA)
            if a.ndim==3 and a.shape[2]==4 and not png: a=a[...,:3]
            ok,e=cv2.imencode('.png' if png else '.jpg',a,[cv2.IMWRITE_PNG_COMPRESSION,3] if png else [cv2.IMWRITE_JPEG_QUALITY,q,cv2.IMWRITE_JPEG_SAMPLING_FACTOR,cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]);b=e.tobytes()
        if fn: open(fn+'.t%d'%os.getpid(),'wb').write(b);os.replace(fn+'.t%d'%os.getpid(),fn)
        s.images.append(dict(o=s._put(b),n=len(b)));k=len(s.images)
        if key is not None: s._img[key]=k
        return k
    def normal(s,nx,ny,q=95,key=None):
        """tangent normal from x,y in -1..1 (y up)"""
        nz=np.sqrt(np.clip(1-nx*nx-ny*ny,0,1));return s.image(np.dstack([nz,ny,nx])*127.5+127.5,q,key=key) if False else s.image(np.clip(np.round(np.dstack([nz,ny,nx])*127.5+127.5),0,255).astype(np.uint8),q,key=key)
    def nmap(s,pore,key):
        """game pore print (B metal, G ny, R rough, A nx) -> tangent normal map"""
        if key in s._img: return s._img[key]
        def f():
            q=pore() if callable(pore) else pore;x=q[...,3].astype('f4')/127.5-1;y=q[...,1].astype('f4')/127.5-1;z=np.sqrt(np.clip(1-x*x-y*y,0,1));return np.dstack([(z*127.5+127.5).astype('u1'),q[...,1],q[...,3]])
        return s.image(f,95,key=key)
    def mesh(s,p,n,uv,tri,paint=None,p2=None,n2=None):
        p=np.asarray(p,'f4');v=len(p);uv=np.zeros((v,2),'f4') if uv is None else np.asarray(uv,'f4')
        n=normals(p,np.asarray(tri)) if n is None else np.asarray(n,'f4');n=n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-9)
        bad=~np.isfinite(n).all(1)|(np.abs(n).sum(1)<1e-6);n[bad]=(0,1,0)
        A=np.concatenate([p,n,uv],1).astype('<f4');parts=[A]
        if p2 is not None:
            n2=n if n2 is None else n2;parts.append(np.concatenate([np.asarray(p2,'f4'),n2,uv],1).astype('<f4'))
        m=dict(vo=s._put(b''.join(x.tobytes() for x in parts)),vc=v,poses=len(parts))
        t=np.asarray(tri).reshape(-1).astype('<u4');assert t.size%3==0 and t.size and t.max()<v,(t.size,v);m.update(io=s._put(t.tobytes()),ic=int(t.size))
        if paint is not None:
            q=np.zeros((v,8),'<f4');paint=np.asarray(paint,'f4');q[:,:3]=np.clip(paint[:,:3],0,1);q[:,3:6]=p
            if paint.shape[1]>3: q[:,6:3+paint.shape[1]]=np.clip(paint[:,3:5],-1,1)
            m.update(po=s._put(q.tobytes()),pn=v)
        s.meshes.append(m);return len(s.meshes)-1
    def mat(s,**k):
        k={a:([float(x) for x in b] if isinstance(b,(list,tuple,np.ndarray)) else b) for a,b in k.items()};s.mats.append(k);return len(s.mats)-1
    def put(s,mesh,mat,m=None,group=1):
        """m: 12 numbers (x axis, y axis, z axis, origin) or None"""
        s.inst.append((np.array([1,0,0,0,1,0,0,0,1,0,0,0],'f4') if m is None else np.asarray(m,'f4'),mesh,mat,group))
    def save(s,path):
        r=np.zeros((len(s.inst),16),'<u4');f=r.view('<f4')
        for i,(m,a,b,g) in enumerate(s.inst): f[i,:12]=m;r[i,12:15]=(a,b,g)
        o=s._put(r.tobytes());h=json.dumps(dict(images=s.images,meshes=s.meshes,mats=s.mats,inst=dict(o=o,n=len(s.inst)),**getattr(s,'head_extra',{})),separators=(',',':')).encode()
        with open(path,'wb') as w:
            w.write(b'MSET'+struct.pack('<IQ',1,len(h))+h);w.write(b'\0'*(-(16+len(h))%16))
            for b in s.blob: w.write(b)
        print(path,'%.1f MB'%((16+len(h)+s.at)/1e6),'meshes',len(s.meshes),'tris',sum(m['ic'] for m in s.meshes)//3,'mats',len(s.mats),'images',len(s.images),'inst',len(s.inst))
def normals(p,tri):
    n=np.zeros((len(p),3));t=np.asarray(tri).reshape(-1,3);f=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]])
    for k in range(3): np.add.at(n,t[:,k],f)
    return n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-12)
def place(x,y,z,yaw=0,size=1,lean=(0,0)):
    """game convention: local -z is the front, yaw turns about +y"""
    c,q=np.cos(yaw),np.sin(yaw);return [c*size,0,-q*size,0,size,0,q*size,0,c*size,x,y,z]
def lin(c): c=np.asarray(c,float);return np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4)
