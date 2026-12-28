"""Original s06 listener at mix time, before the picture moved to the bonnet."""
from shots import C0, HER, UP, cam, ease, mix, np, sm


def s06(i,n,t):
    R,p=C0.carpose(t);j=.004*np.array([np.sin(t*61),np.sin(t*83+1),0]);h=HER+UP*.40;e=R@(np.array([0.,1.17,.46])+j)+p;a=mix(R@np.array([0.,.60,14.])+p,h,1-.50*sm(t,2.10,2.5));return cam(e,a-UP*.040*np.linalg.norm(a-e),19+2.5*ease(i/n),ex=3.0)
