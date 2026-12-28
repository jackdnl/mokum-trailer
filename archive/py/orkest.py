"""orkest.py: a small sampler over VS Chamber Orchestra CE (CC0). Pitch of every sample is measured once -> geluid/instr/toon.json"""
import sys
import re,json,glob
from klank import *
I=ROOT+'geluid/instr/';NOTE={'C':0,'D':2,'E':4,'F':5,'G':7,'A':9,'B':11}
KIT=dict(orgel='Keys/Organ/Loud',orgelz='Keys/Organ/Quiet',vlsp='Strings/Violin Section/Spic',vltr='Strings/Violin Section/Trem',vlpi='Strings/Violin Section/Pizz',vlsu='Strings/Violin Section/susVib',vasp='Strings/Viola Section/spic',vasu='Strings/Viola Section/susvib',vcsp='Strings/Cello Section/spic',vcsu='Strings/Cello Section/susvib',vcpi='Strings/Cello Section/pizzT',cbpi='Strings/Solo Contrabass/Pizz',cbsp='Strings/Solo Contrabass/Spic',cbsu='Strings/Solo Contrabass/SusVib',hnst='Brass/F Horn/stac',hnsu='Brass/F Horn/sus',tbsu='Brass/Tenor Trombone/sus',tbst='Brass/Tenor Trombone/stac',tust='Brass/Tuba/stac',tusu='Brass/Tuba/sus',pist='Woodwinds/Piccolo/Stac',pisu='Woodwinds/Piccolo/Sus',flst='Woodwinds/Flute/stac',clst='Woodwinds/Clarinet/stac',bnst='Woodwinds/Bassoon/stac',obst='Woodwinds/Oboe/Stacc',glock='Percussion/Glock',harp='Strings/Harp')
def f0(x,lo=30,hi=4500):
    """pitch by the harmonic sum of a long window after the attack"""
    m=x.mean(1);e=np.convolve(np.abs(m),np.ones(480)/480,'same');a=int(np.argmax(e));s=m[a+960:a+960+32768]
    if len(s)<6000: s=m[a:a+32768]
    n=1<<17;F=np.abs(np.fft.rfft(s*np.hanning(len(s)),n));fr=np.arange(len(F))*SR/n;F=F/F.max();c=np.geomspace(lo,hi,int(1200*np.log2(hi/lo)/4));S=np.zeros(len(c))
    for h in range(1,9): S+=np.interp(c*h,fr,F)**.6*(.86**(h-1))
    return c,S
def nominal(p):
    q=re.findall(r'[_ -]([A-G])(#|b)?(-?\d)(?=[_. ]|v|$)',os.path.basename(p)[:-4]+'_')
    if not q: return None
    n,a,o=q[-1] if len(q)==1 else q[0];return NOTE[n]+(1 if a=='#' else -1 if a=='b' else 0)+12*(int(o)+1)
if __name__=='__main__':
    T={}
    for k,d in KIT.items():
        P=sorted(glob.glob(I+d+'/*.wav'));M=[]
        for p in P: x=decode(p);c,S=f0(x);M.append((p,nominal(p),c,S))
        # one octave offset for the whole folder: the one that fits the measured pitches best
        best=None
        for o in (0,12,24,-12):
            s=0
            for p,n,c,S in M:
                if n is None: continue
                g=440*2**((n+o-69)/12);w=np.abs(12*np.log2(c/g))<.6;s+=S[w].max() if w.any() else 0
            if best is None or s>best[0]: best=(s,o)
        o=best[1];out=[]
        for p,n,c,S in M:
            if n is None: j=int(np.argmax(S));out.append((os.path.relpath(p,I),round(69+12*np.log2(c[j]/440),2)));continue
            g=440*2**((n+o-69)/12);w=np.flatnonzero(np.abs(12*np.log2(c/g))<.7);j=w[np.argmax(S[w])];out.append((os.path.relpath(p,I),round(69+12*np.log2(c[j]/440),2)))
        T[k]=out;v=[m for _,m in out];print(k,len(out),'offset',o,'range %.1f..%.1f'%(min(v),max(v)),'named' if M[0][1] is not None else 'measured',flush=True)
    json.dump(T,open(I+'toon.json','w'),indent=0)
