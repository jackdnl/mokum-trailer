"""Run the original score and mix in a fresh directory, leaving the references alone."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from production import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cut', choices=['film', 'vertical'])
    parser.add_argument('--from-stems', action='store_true', help='use the recorded stems')
    parser.add_argument('--output', type=Path, help='new work directory')
    parser.add_argument('--check', action='store_true', help='only verify inputs')
    args = parser.parse_args()
    vertical = args.cut == 'vertical'
    stem = 'geluid/stem-hoog' if vertical else 'geluid/stem'
    scripts = ROOT / 'archive/py'
    env = dict(os.environ, SNIT='hoog' if vertical else '', PYTHONPATH=str(ROOT / 'tools'))
    for group in ('foley', 'stems' if args.from_stems else 'samples'):
        subprocess.run([sys.executable, ROOT / 'tools/fetch.py', group, '--check'], check=True)
    if args.check:
        return

    work = (args.output or ROOT / 'out' / ('audio-' + args.cut)).resolve()
    work.mkdir(parents=True, exist_ok=False)
    (work / 'geluid').mkdir()
    env['MOKUM_ROOT'] = str(work)
    for path in ('sim', 'assets', 'geluid/bron', stem if args.from_stems else 'geluid/instr'):
        (work / path).symlink_to(ROOT / path, target_is_directory=True)
    if not args.from_stems:
        subprocess.run([sys.executable, scripts / 'muziek.py'], env=env, cwd=work, check=True)
    for item in json.loads((ROOT / 'soundtrack.json').read_bytes()):
        for path, _, _ in item['files']:
            if path.startswith(stem + '/') and not (work / path).is_file():
                raise SystemExit(f'Missing stem {path}')
    subprocess.run([sys.executable, scripts / 'geluid.py'], env=env, cwd=work, check=True)
    (work / 'geluid/_lu.wav').unlink(missing_ok=True)
    print(work / 'geluid')


if __name__ == '__main__':
    main()
