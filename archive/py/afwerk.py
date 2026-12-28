"""afwerk.py [NAME..] [jobs=3] : finished frames (time filter, grade, caption, grain) of every complete shot -> out/af/NAME/0000.png, so that a cut is only an encode away.
A shot is made again when its frames or the code of the finish changed. post.py af=1 uses them; the picture is the same to the last bit."""
import sys,os,json,time
import shots,post,naglans,cv2,numpy as np
from multiprocessing import Pool
ROOT=post.ROOT;AF=ROOT+'out/af/'
def sources(name,src='out/final'):
    n=shots.SH[name]['n']
    if shots.SH[name].get('card'): return [None]*n
    L=[f'{ROOT}{src}/{name}/{i:04d}.png' for i in range(n)];return L if all(os.path.exists(p) for p in L) else None
def sig(name,L):
    code=[ROOT+'archive/py/'+q+'.py' for q in('post','kleur','stil','kaart')+(('naglans',) if name in naglans.NA else ())+(('onderlicht',) if name in post.onderlicht.SHOTS else ())];return [round(os.path.getmtime(p),1) for p in code]+[[round(os.path.getmtime(p),1),os.path.getsize(p)] for p in L if p]
def fresh(name):
    L=sources(name);f=f'{AF}{name}/klaar.json';return L is not None and os.path.exists(f) and json.load(open(f))==sig(name,L)
def start(name): L=shots.VERT if name[0]=='v' else shots.ORDER;return sum(shots.SH[q]['n'] for q in L[:list(L).index(name)])
def do(job):
    d,i,rest=job;b=post.one(rest);W,H=rest[4:6];cv2.imwrite(f'{d}/{i:04d}.png',np.frombuffer(b,'u1').reshape(H,W,3),[cv2.IMWRITE_PNG_COMPRESSION,1])
def main(names,jobs=3):
    import fcntl;os.makedirs(ROOT+'log',exist_ok=True);lk=open(ROOT+'log/afwerk.lock','w');fcntl.flock(lk,fcntl.LOCK_EX) # one at a time
    todo=[q for q in names or list(shots.ORDER)+list(shots.VERT) if sources(q) is not None and not fresh(q)]
    if not todo: return []
    with Pool(jobs) as pool:
        for q in todo:
            a=time.time();L=sources(q);s=sig(q,L);d=AF+q;os.makedirs(d,exist_ok=True)
            if os.path.exists(d+'/klaar.json'): os.remove(d+'/klaar.json')
            W,H=(1080,1920) if q[0]=='v' else (1920,1080);o=start(q);pool.map(do,[(d,i,(q,i,p,o+i,W,H,1)) for i,p in enumerate(L)],chunksize=6)
            if sources(q) is not None and sig(q,sources(q))==s: json.dump(s,open(d+'/klaar.json','w'))
            print(time.strftime('%H:%M:%S'),q,len(L),'frames %.0f s'%(time.time()-a),flush=True)
    return todo
if __name__=='__main__': k=dict(x.split('=') for x in sys.argv[1:] if '=' in x);main([x for x in sys.argv[1:] if '=' not in x],int(k.get('jobs','3')))
