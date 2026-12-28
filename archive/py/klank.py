"""klank.py: sound tools. load(id or bank name) -> float32 (n,2) at 48 kHz; sheet() draws spectrograms; env/bin/python py/klank.py id ..."""
import sys
import os,json,subprocess,numpy as np
from scipy.signal import butter,sosfilt,sosfiltfilt,fftconvolve,resample_poly,stft
from film_paths import ROOT;SR=48000;GAME=ROOT+'assets/geluid/'
def decode(path,ch=2):
    b=subprocess.run(['ffmpeg','-v','error','-i',path,'-f','f32le','-ac',str(ch),'-ar',str(SR),'-'],capture_output=True,check=True).stdout;return np.frombuffer(b,'<f4').reshape(-1,ch).copy()
def load(k,ch=2):
    """freesound id, or the name of a sound of the game (master, before cutting)"""
    k=str(k)
    if k.isdigit():
        for d in (f'{ROOT}geluid/bron/{k}',f'{GAME}dl/fs/{k}'):
            if os.path.isdir(d): return decode(f"{d}/{[x for x in os.listdir(d) if x.startswith('audio')][0]}",ch)
        raise FileNotFoundError(k)
    return decode(f'{GAME}werk/{k}.flac',ch)
def bp(x,lo=None,hi=None,o=2):
    x=np.asarray(x,'f8')
    if lo and hi: s=butter(o,[lo,hi],fs=SR,btype='bandpass',output='sos')
    elif lo: s=butter(o,lo,fs=SR,btype='highpass',output='sos')
    else: s=butter(o,hi,fs=SR,btype='lowpass',output='sos')
    return sosfilt(s,x,axis=0)
def rms(x): return float(np.sqrt(np.mean(np.square(x))+1e-12))
def db(x): return 10**(x/20)
def spec_img(x,w=620,h=150,fmax=20000,label=''):
    import cv2
    m=x.mean(1) if x.ndim>1 else x;n=2048;f,t,Z=stft(m,SR,nperseg=n,noverlap=n-max(64,len(m)//w if len(m)//w<n else n));A=20*np.log10(np.abs(Z)+1e-7);fi=np.geomspace(40,fmax,h);ix=np.searchsorted(f,fi).clip(0,len(f)-1);A=A[ix][::-1];A=np.clip((A+100)/85,0,1);im=cv2.resize((A*255).astype('u1'),(w,h),interpolation=cv2.INTER_AREA);im=cv2.applyColorMap(im,cv2.COLORMAP_INFERNO)
    e=np.array([np.abs(q).max() if len(q) else 0 for q in np.array_split(m,w)]);wv=np.zeros((36,w,3),'u1')
    for i,v in enumerate(e): k=int(17*min(1,v));wv[18-k:18+k+1,i]=(200,220,160)
    s=len(m)/SR
    for q in np.arange(0,s,1 if s<25 else 5): im[-6:,int(q/s*w)]=(255,255,255)
    im=np.vstack([im,wv]);cv2.putText(im,f'{label} {s:.1f}s pk {np.abs(m).max():.2f}',(4,12),0,.42,(255,255,255),1);return im
def title(k):
    p=f'{ROOT}geluid/bron/{k}/meta.json';p=p if os.path.exists(p) else f'{GAME}dl/fs/{k}/meta.json'
    return str(k)
def sheet(names,out,cols=3,lim=None):
    import cv2
    v=[]
    for k in names:
        x=load(k) if not isinstance(k,tuple) else k[1];k=k if not isinstance(k,tuple) else k[0]
        if lim: x=x[:int(lim*SR)]
        v.append(spec_img(x,label=f'{k} {title(k)}'))
    while len(v)%cols: v.append(np.zeros_like(v[0]))
    cv2.imwrite(out,np.vstack([np.hstack(v[i:i+cols]) for i in range(0,len(v),cols)]),[1,88])
if __name__=='__main__': sheet(sys.argv[2:],sys.argv[1])
