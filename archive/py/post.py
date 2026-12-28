"""post.py film|hoog [src=out/final] [out=file.mp4] [draft=1] [from=s03 to=s08]: frames -> captions, end card, a trace of grain -> H.264 with the sound.
Requires all the original rendered frames, plus the finished mix for this cut."""
import sys
import shots,kaart,subprocess,cv2,os,numpy as np
from kaart import lay,CREAM,out as soft
from kleur import grade
from stil import steady
from naglans import veil
import onderlicht
from multiprocessing import Pool
ROOT=kaart.ROOT;FPS=24
SAY=dict(s01=[('t1828',.55,4.35)],s15=[('t1830',3.05,6.20)],v1=[('t1828',.0,1.20)],v8=[('t1830',.42,1.70)]) # text, from, until (seconds of the shot)
def captions(im,name,i,n):
    H,W=im.shape[:2];tall=H>W
    for key,a,b in SAY.get(name,()):
        u=i/FPS;al=min(soft((u-a)/(.25 if tall else .45)) if a>0 else 1.,soft((b-u)/.30) if b*FPS<n-1 else 1.)
        if al<=0: continue
        L=[(key+'/0',.052*W,.540*H,.039*H),(key+'/1',.052*W,.540*H+1.06*.039*H,.039*H)] if tall else [(key,.058*W,.915*H,.050*H)] # upright: two short lines beside the heron, clear of what phones put over the lowest fifth
        sh=np.zeros_like(im)
        for q,x,y,px in L: lay(sh,q,x,y,px,np.ones(3),1.,0.)
        s=cv2.GaussianBlur(sh[...,0],(0,0),px*.30);s=np.clip(s*1.5,0,1)[...,None];im*=1-.50*al*s
        for q,x,y,px in L: lay(im,q,x,y,px,CREAM,al,0.)
    return im
_g=None
def grain(im,k,seed):
    """fine grain, strongest in the middle tones; also hides the steps of 8 bits"""
    global _g
    H,W=im.shape[:2]
    if _g is None: r=np.random.default_rng(7);_g=cv2.GaussianBlur(r.normal(size=(H+256,W+256)).astype('f4'),(0,0),.62);_g/=_g.std()
    r=np.random.default_rng(seed);a,b=r.integers(0,256,2);L=im.mean(2,keepdims=True);return im+_g[a:a+H,b:b+W,None]*k/255*(.45+2.2*L*(1-L))
def source(name,src,draft):
    """per frame of the shot the picture to use, or None for the card and for what is not there"""
    n=shots.SH[name]['n'];d=f'{src}/{name}';have=sorted(int(x[:4]) for x in os.listdir(d) if x[:4].isdigit() and x.endswith('.png')) if os.path.isdir(d) else []
    for i in range(n):
        if shots.SH[name].get('card'): yield i,None;continue
        if not have: raise SystemExit(f'{name}: no frames found in {d}')
        j=min(have,key=lambda q:abs(q-i))
        if j!=i and not draft: raise SystemExit(f'{name}: frame {i} is missing')
        yield i,f'{d}/{j:04d}.png'
_c={}
def read(d,j):
    """a frame of the shot; the last ones stay in memory for the time filter"""
    q=f'{d}/{j:04d}.png'
    if q not in _c:
        while len(_c)>8: del _c[next(iter(_c))]
        _c[q]=cv2.imread(q)
    return _c[q]
def one(job):
    """a finished frame as bytes"""
    cv2.setNumThreads(1);name,i,p,f,W,H,still=job;card=shots.SH[name].get('card')
    if card: im=kaart.withbird(i,W,H,b0=0 if name[0]=='s' else -40)
    elif p is None: im=np.full((H,W,3),.12)
    else:
        a=steady(lambda j:read(os.path.dirname(p),j),i,shots.SH[name]['n']) if still else cv2.imread(p);a=onderlicht.soft(a,lambda j:read(os.path.dirname(p),j),i,shots.SH[name]['n']) if still and name in onderlicht.SHOTS else a;a=a if a.shape[:2]==(H,W) else cv2.resize(a,(W,H),interpolation=cv2.INTER_CUBIC);im=grade(veil(a[...,::-1].astype('f4')/255,name,i),.5 if name=='s13' else 1.)
    im=captions(np.asarray(im,'f8'),name,i,shots.SH[name]['n']);im=grain(im,.8 if card else 1.15,f);return (np.clip(im,0,1)*255+.5).astype('u1')[...,::-1].tobytes()
def made(job):
    """a frame that afwerk.py finished before"""
    return cv2.imread(f'{ROOT}out/af/{job[0]}/{job[1]:04d}.png').tobytes()
def main(kind,src='out/final',out=None,draft=0,frm=None,to=None,crf=None,jobs=3,stil=1,af=0):
    tall=kind=='hoog';W,H=(1080,1920) if tall else (1920,1080);L=list(shots.VERT if tall else shots.ORDER);t0=0
    if crf is None: crf=16 if tall else 15
    if frm: k=L.index(frm);t0=sum(shots.SH[q]['n'] for q in L[:k])/FPS;L=L[k:]
    if to: L=L[:L.index(to)+1]
    src=src if src[0]=='/' else ROOT+src;out=out or ROOT+('mokum-vertical-1080x1920.mp4' if tall else 'mokum-trailer-1920x1080.mp4');N=sum(shots.SH[q]['n'] for q in L);wav=ROOT+'geluid/mokum'+('-hoog' if tall else '')+'.wav'
    if not os.path.isfile(wav): raise SystemExit('Missing mix. Run python3 tools/fetch.py mix')
    cmd=['ffmpeg','-n','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-ss',f'{t0:.5f}','-t',f'{N/FPS:.5f}','-i',wav,'-vf','scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p,setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709','-c:v','libx264','-preset','slow' if not draft else 'veryfast','-crf',str(crf),'-maxrate','40M','-bufsize','60M','-profile:v','high','-level','4.2','-g','48','-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709','-color_range','tv','-c:a','aac','-b:a','320k','-ar','48000','-movflags','+faststart','-shortest',out]
    J=[];f=0
    for name in L:
        for i,q in source(name,src,draft): J.append((name,i,q,f,W,H,stil and not draft));f+=1
    if af:
        import afwerk;old=[q for q in L if not afwerk.fresh(q)]
        if old: raise SystemExit('not finished yet: '+' '.join(old))
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    with Pool(jobs) as pool:
        for o in range(0,len(J),36): # in blocks, so that no more than 36 pictures wait in memory
            for j,b in zip(J[o:o+36],pool.map(made if af else one,J[o:o+36],chunksize=2 if draft or af else 6)):
                p.stdin.write(b)
                if j[1]==shots.SH[j[0]]['n']-1: print(j[0],j[3]+1,flush=True)
    p.stdin.close()
    if p.wait(): raise SystemExit('FFmpeg failed')
    print(out,f,'frames','%.2f s'%(f/FPS))
if __name__=='__main__':
    k=dict(x.split('=') for x in sys.argv[2:]);main(sys.argv[1],k.get('src','out/final'),k.get('out'),int(k.get('draft','0')),k.get('from'),k.get('to'),int(k['crf']) if 'crf' in k else None,int(k.get('jobs','3')),int(k.get('stil','1')),int(k.get('af','0')))
