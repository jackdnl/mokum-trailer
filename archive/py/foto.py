"""foto.py : takes for 4K stills of any finished shot -> takes/foto/NAME.json (the same take; the glow scales with the picture)"""
import json,sys
from shots import *
import os
R=ROOT+'takes/';os.makedirs(R+'foto',exist_ok=True)
for q in sys.argv[1:] or [k for k in ORDER+VERT if not SH[k].get('card')]+['foto1','foto2','foto3']:
    T=json.load(open(f'{R}vol/{q}.json'));json.dump(T,open(f'{R}foto/{q}.json','w'))
print(len(os.listdir(R+'foto')),'takes')
