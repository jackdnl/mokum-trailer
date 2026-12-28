"""muziek.py: "Half zeven", an original waltz for street organ and orchestra, 36 bars of 3/4 at 144; every cut of the film falls on a beat.
Theme (8 bars, F): c. b c | a' - g | f. e f | d | bes. a bes | g' - f | e. f e | f.  Stems -> geluid/stem/*.wav"""
import sys
from band import *
SNIT=os.environ.get('SNIT','');CUTS={'hoog':[(18,21,0),(32,43,3),(47,60,14),(99,108,27)]};B=Band(36 if SNIT else 111,cut=CUTS.get(SNIT));BD='VSCO 1 Percussion/drums/bass/';SN='VSCO 1 Percussion/drums/snare/drum1/';CL='VSCO 1 Percussion/varMetal/Cymbals/clash/';SU='VSCO 1 Percussion/varMetal/Cymbals/susp/';GI='VSCO 1 Percussion/drums/other/ethnic/giant/mallet/EthnicLargeMallet_hit_';PC='Percussion/';TI='Percussion/Timpani/Timpani'
C4,D4,E4,F4,G4,A4,BB4,B4=60,62,64,65,67,69,70,71;C5,D5,E5,F5,G5,A5,BB5=72,74,76,77,79,81,82
THEME=[(0,1.5,C5),(1.5,.5,B4),(2,1,C5),(3,2,A5),(5,1,G5),(6,1.5,F5),(7.5,.5,E5),(8,1,F5),(9,3,D5),(12,1.5,BB4),(13.5,.5,A4),(14,1,BB4),(15,2,G5),(17,1,F5),(18,1.5,E5),(19.5,.5,F5),(20,1,E5),(21,3,F5)]
CH=[(41,(57,60,65)),(41,(57,60,65)),(38,(57,62,65)),(43,(58,62,67)),(36,(58,60,64)),(36,(58,64,67)),(36,(58,60,64)),(41,(57,60,65))] # bass and chord of each bar
def sub(beat,f0=62,f1=31,sec=1.6,db_=0.,bus='sub'):
    q=B.at(beat)
    if q is None: return
    beat=q[0];t=np.arange(int(sec*SR))/SR;f=f1+(f0-f1)*np.exp(-t*9);x=np.sin(2*np.pi*np.cumsum(f)/SR)*np.exp(-t*3.6/sec)*np.clip(t/.004,0,1);B.add(bus,beat*BEAT,np.stack([x,x],1).astype('f4'),db(db_-12))
def pipe(bus,beat,dur,m,g=0.,oct=True,chiff=-9,bend=None):
    """the melody voice of a street organ: two ranks that beat, an octave rank, the breath of the attack"""
    for c,p in((-6,-.45),(6,.45)): B.note(bus,'orgel',beat,dur*.93,m,g-3,pan=p,cents=c,vib=5,trem=.07,rel=.05,bend=bend,hum=.002)
    if oct:
        for c,p in((5,-.3),(-5,.3)): B.note(bus,'orgelz',beat,dur*.93,m+12,g-7,pan=p,cents=c,vib=5,trem=.09,rel=.05,bend=bend,hum=.002)
    if chiff is not None: B.note(bus,'pist' if m+12>79 else 'flst',beat,min(dur,.5),m+12,g+chiff,vel=.5,rel=.05,hum=.002)
def oom(bus,beat,n,bass,ch,g=0.,tuba=False,pah='orgelz'):
    """oom-pah(-pah) over n beats"""
    B.note(bus,'orgelz',beat,.62,bass+12,g-2,rel=.06);B.note(bus,'orgel',beat,.62,bass,g-5,rel=.06)
    if tuba: B.note('kop','tust',beat,.7,bass,g-1+tuba,vel=.7,rel=.08)
    for j in range(1,n):
        for i,m in enumerate(ch): B.note(bus,pah,beat+j,.34,m,g-9,pan=.35*(i-1),rel=.05)
# ---- bars 1-7: a street organ round the corner, the strings come under it ----------------------------------------------------------
for b,d,m in THEME:
    if b<21: pipe('ver' if b<12 else 'nader',b,d,m,-2. if b<12 else -1.)
for i in range(7): oom('ver' if i<4 else 'nader',3*i,3,*CH[i],g=-4.)
B.note('bel','harp',3,None,84,-13,pan=.25);B.note('bel','glock',3,None,96,-19,pan=.3);B.note('bel','harp',3.5,None,88,-18,pan=.4);B.note('bel','harp',4,None,93,-20,pan=.5) # the leaf
for j,(m,p) in enumerate(((36,0),(48,-.2),(55,.2))): B.note('str','vcsu' if m>36 else 'cbsu',12,9.0,m,-13,pan=p,att=1.6,rel=.2)
for m,p in((70,-.5),(76,-.2),(79,.2)): B.note('str','vltr',15,6.,m,-19,pan=p,att=1.4,rel=.1)
for m,p in((73,-.4),(82,.3)): B.note('str','vltr',18,3.,m,-15,pan=p,att=.9,rel=.05)
B.hit('sl',SU+'susp_hit_softmall_roll2_cresc.wav',18.2,-14);B.hit('sl',PC+'gongHit_fff.wav',21,-13,rev=True,sec=2.2)
# ---- bars 8-13: the hunt. Four, four, three, three, two, two: a semitone up at every cut, the cell of the theme squeezed shorter ----------
CUT=[(21,4,0),(25,4,1),(29,3,2),(32,3,3),(35,2,4),(37,2,5)]
for q,(b,n,k) in enumerate(CUT):
    up=q*1.1;r=41+k;tri=(r+12,r+15,r+19)
    cell={4:[(0,1.5,C5),(1.5,.5,B4),(2,1,C5),(3,1,80)],3:[(0,1.,C5),(1,.5,B4),(1.5,.5,C5),(2,1,80)],2:[(0,.5,C5),(.5,.5,B4),(1,1,80)]}[n]
    for x,d,m in cell:
        pipe('orgel',b+x,d,m+k,1.+up*.5,chiff=-6);B.note('kop','hnst' if d<1.5 else 'hnsu',b+x,d*.9,m+k-12,-7+up,pan=-.35,vel=.8,rel=.1)
        if q>1: B.note('kop','tbst',b+x,d*.9,m+k-24,-8+up,pan=.35,vel=.8,rel=.1)
    for j in range(n):
        lo=r if j%2==0 else r-5
        B.note('orgel','orgel',b+j,.55,lo,-5+up,rel=.05);B.note('kop','tust',b+j,.6,lo if lo>33 else lo+12,-6+up,vel=.75,rel=.08);B.note('str','cbsp',b+j,None,lo,-5+up,vel=.9);B.note('str','cbsp',b+j+.5,None,lo+12,-10+up,vel=.6)
        if j: B.chord('orgel','orgelz',b+j,.30,[m+12 for m in tri],-10+up,rel=.04)
    for e in range(2*n): # spiccato eighths
        a=(0,3,7,3,12,7,3,7)[e%8];acc=2. if e%2==0 else 0.
        B.note('str','vcsp',b+e/2,None,r+a,-7+up+acc,pan=.3,vel=.8);B.note('str','vasp',b+e/2,None,r+12+a,-9+up+acc,pan=.1,vel=.8);B.note('str','vlsp',b+e/2,None,r+24+a,-10+up+acc,pan=-.35,vel=.8)
    if q>1:
        for e in range(2*n): B.note('str','vlsp',b+e/2+.25,None,r+24+(0,3,7,3,12,7,3,7)[e%8],-14+up,pan=-.4,vel=.6)
    B.chord('kop','tbsu',b,n*.9,[r,r+7],-10+up,vel=.8,rel=.15);B.note('kop','tusu',b,n*.9,r-12 if r-12>=29 else r,-10+up,rel=.15)
    B.hit('sl',GI+'ff_1.wav' if q%2==0 else GI+'ff_2.wav',b,-3+up*.6);B.hit('sl',BD+'bdrum_ff_1.wav',b,-4+up*.6,sec=2.);B.hit('sl',TI+('2_Hit_v4_rr1_Sum.wav' if q%2 else '2_Hit_v4_rr2_Sum.wav'),b,-7+up,rate=2**(k/12.),sec=1.6);sub(b,58,33+k,.9,-9+up)
    if q in(0,2,4): B.hit('sl',CL+('crash_hit_ff_loose.wav' if q==0 else 'crash_hit_ff_tight.wav'),b,-11+up,pan=.2)
    for j in range(1,n): B.hit('sl',SN+f'snare1_f_{1+j%3}.wav',b+j,-12+up,pan=-.1);B.hit('sl',GI+'f_1.wav',b+j,-13+up,pan=.1)
    for e in range(4*n):
        if e%4: B.hit('sl',SN+('snare1_p_1.wav' if e%2 else 'snare1_mp_2.wav'),b+e/4,-22+up*1.6,pan=-.1)
B.hit('sl',BD+'bdrum_roll_short_2.wav',39-1.057/BEAT,-13,sec=2.2);B.hit('sl',SU+'susp_hit_softmall_roll3_ff.wav',39-2.35/BEAT,-15,sec=2.5)
# ---- bar 14: iron. The organ runs out of wind ---------------------------------------------------------------------------------------
fall=lambda u:-(u/1.55)**1.7*13
for m,g in((41,0),(53,-2),(65,-2),(68,-3),(72,-3),(73,-6),(80,-4),(84,-5)): B.note('val','orgel',39,4.2,m,g-2,pan=(m%5-2)*.2,bend=fall,rel=.12,vib=4)
for m,g in((29,0),(41,0),(48,-2),(53,-3),(56,-4),(61,-5)): B.note('kop','tbsu' if m>33 else 'tusu',39,3.4,m,g-3,vel=.95,rel=.5,pan=(m%7-3)*.12)
for m in(53,65,68,73,77): B.note('str','vltr' if m>60 else 'vcsu',39,3.6,m,-9,rel=.3,pan=(m%7-3)*.15)
B.hit('sl',GI+'ff_2.wav',39,3);B.hit('sl',BD+'bdrum_fff_2.wav',39,2,sec=2.4);B.hit('sl',CL+'crash_hit_fff_loose.wav',39,-3);B.hit('sl',TI+'2_Hit_v4_rr2_Sum.wav',39,0);B.hit('sl',PC+'gongHit_fff.wav',39,-7,sec=3.5);sub(39,70,30,2.0,0)
# ---- bars 15-18: in the air. The theme at half speed; the sixth goes up and its sigh is held back ------------------------------------------
for b,d,m in((43.5,3,C5),(46.5,1,B4),(47.5,2,C5),(49.5,4,A5)):
    B.note('bel','glock',b,None,m+12,-6,pan=.12);B.note('bel','harp',b,None,m+12,-11,pan=-.12);B.note('bel','harp',b,None,m,-13,pan=-.2)
for m,p in((65,-.4),(72,-.1),(79,.2),(84,.5)): B.note('lucht','vlsu',43.4,9.2,m,-19,pan=p,att=1.2,rel=.5)
B.note('bel','harp',43.5,None,41,-13);B.note('bel','harp',47.5,None,46,-14);B.note('bel','harp',49.5,None,53,-13)
slide=lambda u:-(np.clip(u-1.05,0,9)/.66)**1.5*9
for m,p in((81,-.3),(81.1,.3),(69,0)): B.note('lucht','vltr',49.5,4.4,m,-19,pan=p,att=.8,rel=.03,bend=slide) # it falls
# ---- bars 19-20: the water answers: the sigh, with everything -----------------------------------------------------------------------------
SP=54
for b,d,m in((0,2,A5),(2,1,G5),(3,1.5,F5),(4.5,.5,E5),(5,1,F5)):
    pipe('orgel2',SP+b,d,m,0,chiff=-8);B.note('kop','hnsu',SP+b,d*.97,m-12,0,pan=-.3,vel=.95,rel=.15);B.note('kop','hnsu',SP+b,d*.97,m-24,-3,pan=-.2,vel=.9,rel=.15);B.note('str','vlsu',SP+b,d*.97,m,-2,pan=-.4,rel=.15);B.note('str','vlsu',SP+b,d*.97,m+12,-6,pan=-.2,rel=.15);B.note('str','vasu',SP+b,d*.97,m-12,-5,pan=.2,rel=.15)
for b,d,r,ch in((0,3,41,(53,57,60,65)),(3,3,38,(50,57,62,65))):
    B.note('kop','tusu',SP+b,d,r-12 if r-12>28 else r,-2,vel=.9,rel=.2);B.note('str','cbsu',SP+b,d,r-12 if r>39 else r,-2,rel=.2);B.note('str','vcsu',SP+b,d,r+12,-4,pan=.3,rel=.2);B.note('orgel2','orgel',SP+b,d*.95,r,-1,rel=.1)
    for i,m in enumerate(ch): B.note('kop','tbsu' if m<=65 else 'hnsu',SP+b,d*.95,m,-6,pan=.3-.15*i,vel=.85,rel=.2);B.note('orgel2','orgel',SP+b,d*.95,m+12,-8,pan=.3*(i-1.5),rel=.08)
    for e in range(12): B.note('bel','harp',SP+b+e/4,None,(r+24,r+31,r+36,r+40 if r==41 else r+39)[e%4]+12*(e//4%2),-13,pan=.4*np.sin(e))
    B.hit('sl',GI+'ff_1.wav',SP+b,1 if b==0 else -4);B.hit('sl',TI+('2_Hit_v4_rr2_Sum.wav' if b==0 else '1_Hit_v3_rr2_Sum.wav'),SP+b,-1)
B.hit('sl',BD+'bdrum_fff_1.wav',SP,3);B.hit('sl',CL+'crash_hit_fff_loose_2.wav',SP,-3);B.hit('sl',PC+'gongHit_fff.wav',SP,-6);sub(SP,75,29,2.6,2)
# ---- bars 21-22: the heron, and what comes down ---------------------------------------------------------------------------------------
for b,m in((60,86),(60.5,82),(61,79),(62,74),(62.5,70),(63,67),(64,62),(65,55)): B.note('bel','vlpi' if m>58 else 'vcpi',b,None,m,-8,pan=.3*np.sin(m),vel=.7);B.note('bel','glock',b,None,m+(12 if m<84 else 0),-17,pan=.4*np.cos(m))
B.note('bel','cbpi',60,None,43,-5);B.note('bel','cbpi',63,None,38,-7);B.note('bel','bnst',65.5,.4,43,-9,vel=.5)
# ---- bars 23-25: the organ under water ------------------------------------------------------------------------------------------------
slow=lambda b0:(lambda u:np.interp(b0+u/BEAT,(66,72.4,75),(0,-.15,-7.)))
for b,d,m in THEME:
    if 12<=b<21: pipe('onder',b+54,d,m,0,chiff=None,bend=slow(b+54))
for i in(4,5,6):
    b=66+3*(i-4);ba,ch=CH[i];B.note('onder','orgel',b,.7,ba,-2,bend=slow(b));B.note('onder','orgelz',b,.7,ba+12,-1,bend=slow(b))
    for j in(1,2):
        for m in ch: B.note('onder','orgelz',b+j,.4,m,-8,bend=slow(b+j))
for m,p in((36,0),(43,.2)): B.note('diep','cbsu' if m<40 else 'vcsu',66,8.4,m,-10,att=.8,rel=.6,pan=p,bend=lambda u:-.6*np.clip(u-2.6,0,9))
# ---- bars 29-36: half past six. The whole theme, and this time it comes home -----------------------------------------------------------------
Z=84
for b,d,m in THEME:
    if b<15: pipe('ver2',Z+b,d,m,-3.,chiff=-12);B.note('str2','vlsu',Z+b,d*.98,m,-12,pan=-.3,att=.12,rel=.25);B.note('str2','vasu',Z+b,d*.98,m-12,-14,pan=.2,att=.12,rel=.25)
for i in range(5):
    ba,ch=CH[i];b=Z+3*i;B.note('bel2','harp',b,None,ba,-8);B.note('str2','cbpi',b,None,ba if ba>35 else ba+12,-10);B.note('str2','vcsu',b,2.95,ba+12,-15,pan=.3,att=.15,rel=.3)
    for j,m in enumerate((*ch,*[c+12 for c in ch[1:]])): B.note('bel2','harp',b+.5+j*.5,None,m+(0 if j<3 else 0),-13-(j%2),pan=.5*np.sin(j+i))
for i,m in((4,86),(4.5,89)): B.note('bel2','glock',Z+3*i,None,m,-18)
B.hit('sl2',SU+'susp_hit_softmall_roll2_cresc.wav',99-1.413/BEAT,-15,sec=2.4);B.hit('sl2',SN+'snare1_p_1.wav',98,-14);[B.hit('sl2',SN+'snare1_mp_1.wav',98+e/4,-17+e) for e in(1,2,3)]
for b,d,m in THEME:
    if b>=15:
        if b<20:
            g=1.
            pipe('slot',Z+b,d,m,g,chiff=-6);pipe('slot',Z+b,d,m-4 if m not in(76,77) else m-(4 if m==76 else 5),g-6,oct=False,chiff=None);B.note('kop2','hnst' if d<1 else 'hnsu',Z+b,d*.95,m-12,-5,pan=-.3,vel=.7,rel=.12);B.note('str2','vlsu',Z+b,d*.98,m+12,-9,pan=-.4,rel=.15);B.note('str2','vlsu',Z+b,d*.98,m,-8,pan=-.2,rel=.15);B.note('bel2','glock',Z+b,None,m+12,-12,pan=.3)
for i in(5,6):
    ba,ch=CH[i];b=Z+3*i;oom('slot',b,3 if i==5 else 2,ba,ch,0.);B.note('kop2','tust',b,.8,ba,-3,vel=.7);B.note('str2','cbsp',b,None,ba,-4,vel=.8);B.hit('sl2',BD+'bdrum_f_1.wav',b,-6,sec=1.4);B.hit('sl2',TI+'2_Hit_v3_rr1_Sum.wav',b,-10)
    for j in(1,2) if i==5 else (1,): B.hit('sl2',SN+f'snare1_mp_{j}.wav',b+j,-13);B.hit('sl2','VSCO 1 Percussion/varMetal/triangle/1/'+sorted(os.listdir(I+'VSCO 1 Percussion/varMetal/triangle/1'))[0],b+j,-24,pan=.4);B.chord('str2','vasp',b+j,None,[c for c in ch],-13)
B.hit('sl2',CL+'crash_hit_ff_loose.wav',99,-9,pan=.15);B.hit('sl2',BD+'bdrum_ff_1.wav',99,-3,sec=2.);sub(99,60,34,1.2,-8,'sub')
# Mo-kum: the dominant on the last beat of bar 35, home on bar 36
for b,d,g,no,top,low in((104,.62,0.,((36,0),(48,-1),(58,-5),(60,-4),(64,-4),(67,-4),(70,-5)),E5,36),(105,2.0,1.5,((41,0),(53,-2),(57,-5),(60,-5),(65,-3),(69,-4),(72,-4)),F5,41)):
    for m,x in no: B.note('slot','orgel',b,d,m,x-1+g,pan=.3*np.sin(m),rel=.09,cents=(-4 if m%2 else 4))
    pipe('slot',b,d,top,g);pipe('slot',b,d,top-(4 if top==E5 else 5),g-6,oct=False,chiff=None);[B.note('kop2','tbst' if b==104 else 'tbsu',b,d,m,-6+g,vel=.85,rel=.12,pan=.2) for m,_ in no[2:5]];B.note('kop2','tust',b,d,low,-1+g,vel=.85);B.note('str2','cbsp',b,None,low if b==104 else 29,-1+g,vel=.9);B.chord('str2','vlsp',b,None,[top,top+4 if b==105 else top+3,top+12],-5+g);B.chord('str2','vcsp',b,None,[m for m,_ in no[1:3]],-5+g)
    B.hit('sl2',BD+('bdrum_muted_ff_1.wav' if b==104 else 'bdrum_ff_1.wav'),b,-3+g,sec=1.6);B.hit('sl2',CL+('crash_hit_ff_verytight.wav' if b==104 else 'crash_hit_ff_loose.wav'),b,-10+g,sec=2.2);B.hit('sl2',TI+'2_Hit_v4_rr1_Sum.wav',b,-5+g);B.note('bel2','glock',b,None,top+12,-13)
if __name__=='__main__':
    from scipy.io import wavfile
    ST_='geluid/stem'+('-'+SNIT if SNIT else '');os.makedirs(ROOT+ST_,exist_ok=True);hall=room();street=room(1.1,.006,3800,5)
    W=dict(ver=(street,.55),nader=(street,.35),orgel=(hall,.16),val=(hall,.3),orgel2=(hall,.3),onder=(hall,.25),ver2=(street,.5),slot=(hall,.22),str=(hall,.38),str2=(hall,.42),kop=(hall,.34),kop2=(hall,.3),lucht=(hall,.8),bel=(hall,.5),bel2=(hall,.5),sl=(hall,.22),sl2=(hall,.22),diep=(hall,.4),sub=(hall,0.))
    for k,x in B.bus.items():
        ir,m=W[k];y=wet(x.astype('f8'),ir,m) if m else x;wavfile.write(f'{ROOT}{ST_}/{k}.wav',SR,y.astype('f4'));a=np.abs(y).max();print('%-7s peak %6.1f dB  rms %6.1f dB'%(k,20*np.log10(a+1e-9),20*np.log10(rms(y[np.abs(y).max(1)>a*.01])+1e-9)))
