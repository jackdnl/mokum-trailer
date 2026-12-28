"""Mokum take selection shared by the downloader and renderer."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAKES = {p.stem: p for p in (ROOT / 'takes/vol').glob('*.json')}
TAKES['auto'] = ROOT / 'takes/auto.json'
# The final job lists overrode the usual take directory for these shots.
for path in (ROOT / 'takes/klad').glob('*.json'):
    TAKES[path.stem] = path
for name in ('foto1', 'foto2', 'foto3'):
    TAKES[name] = ROOT / 'takes/foto' / (name + '.json')

CUTS = {name: sorted(k for k in TAKES if k.startswith(prefix))
        for name, prefix in [('film', 's'), ('vertical', 'v'), ('stills', 'foto')]}
HIGH = 's08 s09 s09b s10 s10b s11 s12 s14 v6 v6b v7'.split()


def settings(name):
    if name.startswith('foto'):
        return '3840x2160', 128
    return ('1080x1920' if name.startswith('v') else '1920x1080',
            64 if name in HIGH else 32)


def read(name, frame=None):
    take = json.loads(TAKES[name].read_bytes())
    if frame is not None and not 0 <= frame < take['n']:
        raise SystemExit(f"{name} has frames 0 through {take['n'] - 1}")
    return take


def files(take, frame=None):
    refs = [take['dome']] + [s['f'] for s in take['sets']]
    refs += [c['f'] for c in take['clips'] if frame is None or c['a'] <= frame < c['b']]
    return {ref.removeprefix('../') for ref in refs}
