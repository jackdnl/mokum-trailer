"""ontruis.py: Open Image Denoise 2.5.1 on the processor (never the graphics card), for test frames. clean(bgr8) -> bgr8"""
import os;os.environ['CUDA_VISIBLE_DEVICES']=''
import ctypes as c,glob,numpy as np
_l=None
def lib():
    global _l
    if _l is None:
        L=c.CDLL(os.environ.get('BLOODSHOT_OIDN_LIB','libOpenImageDenoise.so.2'));P=c.c_void_p
        for f,r,a in (('oidnNewDevice',P,[c.c_int]),('oidnSetDeviceInt',None,[P,c.c_char_p,c.c_int]),('oidnCommitDevice',None,[P]),('oidnNewFilter',P,[P,c.c_char_p]),('oidnSetSharedFilterImage',None,[P,c.c_char_p,P,c.c_int,c.c_size_t,c.c_size_t,c.c_size_t,c.c_size_t,c.c_size_t]),('oidnSetFilterBool',None,[P,c.c_char_p,c.c_bool]),('oidnCommitFilter',None,[P]),('oidnExecuteFilter',None,[P]),('oidnReleaseFilter',None,[P]),('oidnGetDeviceError',c.c_int,[P,c.POINTER(c.c_char_p)])): q=getattr(L,f);q.restype=r;q.argtypes=a
        d=L.oidnNewDevice(1);assert d;L.oidnSetDeviceInt(d,b'numThreads',4);L.oidnSetDeviceInt(d,b'setAffinity',0);L.oidnCommitDevice(d);_l=(L,d)
    return _l
def clean(im,hdr=False):
    L,d=lib();x=np.ascontiguousarray(im[...,::-1],dtype='f4')/(1 if hdr else 255.);o=np.empty_like(x);h,w=x.shape[:2];f=L.oidnNewFilter(d,b'RT')
    for n,a in((b'color',x),(b'output',o)): L.oidnSetSharedFilterImage(f,n,a.ctypes.data,3,w,h,0,0,0)
    L.oidnSetFilterBool(f,b'hdr' if hdr else b'srgb',True);L.oidnCommitFilter(f);L.oidnExecuteFilter(f);e=c.c_char_p();k=L.oidnGetDeviceError(d,c.byref(e));L.oidnReleaseFilter(f);assert k==0,e.value;o=o[...,::-1];return o if hdr else (np.clip(o,0,1)*255+.5).astype('u1')
if __name__=='__main__':
    import sys,cv2;a=cv2.imread(sys.argv[1]);b=clean(a);cv2.imwrite(sys.argv[2],b,[1,93])
