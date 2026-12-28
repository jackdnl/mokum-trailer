"""Fetch original production data. Existing files must match the published hashes."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

from production import ROOT, TAKES, CUTS, files, read

URL = 'https://github.com/jackdnl/mokum-trailer/releases/download/'
SOUND = ('score', 'mix', 'stems', 'samples', 'masters')
CACHE = ROOT / 'inputs-cache'


def matches(path, size, digest):
    if not path.exists():
        return False
    if path.stat().st_size == size:
        with path.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() == digest:
                return True
    raise SystemExit(f'Checksum mismatch. Move aside before retrying: {path}')


def install(archive, todo):
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        def save(key, stream):
            target = ROOT / key
            if not target.resolve().is_relative_to(ROOT):
                raise SystemExit(f'Unsafe output path {key}')
            target.parent.mkdir(parents=True, exist_ok=True)
            out = Path(tmp) / 'data'
            with out.open('wb') as dest:
                shutil.copyfileobj(stream, dest, 1024 * 1024)
            matches(out, *todo[key])
            os.link(out, target)
            out.unlink()
            del todo[key]

        if archive.suffix in ('.wav', '.mp4'):
            with archive.open('rb') as stream:
                save(next(iter(todo)), stream)
        elif archive.suffix == '.zst':
            with subprocess.Popen(['zstd', '-qdc', archive], stdout=subprocess.PIPE) as dec:
                save(next(iter(todo)), dec.stdout)
                if dec.wait():
                    raise SystemExit(f'Decompression failed for {archive}')
        else:
            with tarfile.open(archive, 'r:') as tar:
                for member in tar:
                    if member.isfile() and member.name in todo:
                        with tar.extractfile(member) as stream:
                            save(member.name, stream)
        if todo:
            raise SystemExit(f'Missing entries in {archive}: {list(todo)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('selection', choices=sorted([*TAKES, *CUTS, *SOUND, 'audio', 'all', 'sources',
                                                    'city', 'water', 'foley', 'bake']))
    parser.add_argument('--frame', type=int)
    parser.add_argument('--check', action='store_true', help='verify local files offline')
    parser.add_argument('--list', action='store_true', help='show required files and sizes')
    parser.add_argument('--keep', action='store_true', help='retain verified downloads')
    args = parser.parse_args()
    key = args.selection
    if args.frame is not None and key not in TAKES:
        parser.error('--frame requires one shot')
    wanted = set()
    for shot in CUTS.get(key, [key] if key in TAKES else []):
        wanted.update(files(read(shot, args.frame), args.frame))
    if key in ('film', 'vertical'):
        wanted.add('geluid/mokum.wav' if key == 'film' else 'geluid/mokum-hoog.wav')
        wanted.add('assets/pakken/scans/dier-reiger.sk')  # end card
        wanted.update(('assets/dieren/beweging.json', 'assets/dieren/beweging.bin'))
    items = json.loads((ROOT / 'assets.json').read_bytes())
    requests = []
    for item in items:
        name = item['asset']
        if (key == 'all' or key == 'sources' and name.startswith('inputs-')
                or key == 'audio' and name == 'inputs-foley.tar'
                or name.startswith(f'inputs-{key}') or any(f[0] in wanted for f in item['files'])):
            requests.append(item)
    for item in json.loads((ROOT / 'soundtrack.json').read_bytes()):
        group = item['group']
        if (key in ('all', group) or key == 'audio' and group != 'masters'
                or key == 'sources' and group in ('samples', 'stems')
                or any(f[0] in wanted for f in item['files'])):
            requests.append(item)
    provided = {p for item in requests for p, _, _ in item['files']}
    tracked = {s[66:]: s[:64] for s in (ROOT / 'SHA256SUMS').read_text().splitlines()}
    missing = wanted - provided - tracked.keys()
    if missing:
        raise SystemExit(f'Unindexed files: {sorted(missing)}')
    print(f"{len(requests)} packages, {sum(x['size'] for x in requests)/1e9:.3f} GB before local checks")
    if args.list:
        for x in requests:
            print(x['asset'], x['size'])
        return
    for p in (tracked.keys() if key == 'all' else wanted & tracked.keys()):
        path = ROOT / p
        if not path.is_file():
            raise SystemExit(f'Missing Git file {p}')
        matches(path, path.stat().st_size, tracked[p])
    for item in requests:
        todo = {p: (n, h) for p, n, h in item['files'] if not matches(ROOT / p, n, h)}
        if not todo:
            continue
        if args.check:
            raise SystemExit('Missing ' + next(iter(todo)))
        CACHE.mkdir(exist_ok=True)
        name = item['asset']
        archive = CACHE / name
        if not matches(archive, item['size'], item['digest']):
            part = CACHE / (name + '.part')
            if not part.exists() or part.stat().st_size != item['size']:
                print(f'Fetching {name}', flush=True)
                tag = 'soundtrack-v1' if 'group' in item else 'assets-v1'
                subprocess.run(['curl', '-q', '--fail', '--location', '--retry', '3',
                                '--continue-at', '-', '--output', part, URL + tag + '/' + name], check=True)
            matches(part, item['size'], item['digest'])
            part.replace(archive)
        install(archive, todo)
        if not args.keep:
            archive.unlink()
    print(f'{key} verified')


if __name__ == '__main__':
    main()
