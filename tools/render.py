"""Render original takes with every referenced layer. No scene rewriting."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

from production import ROOT, TAKES, CUTS, files, read, settings


def ranges(take, frame):
    if frame is not None:
        yield [frame]
        return
    edges = sorted({0, take['n']} | {c[k] for c in take['clips'] for k in ('a', 'b')})
    for a, b in zip(edges, edges[1:]):
        for i in range(a, b, 30):
            yield list(range(i, min(i + 30, b)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shot', choices=sorted([*TAKES, *CUTS]))
    parser.add_argument('output', type=Path)
    parser.add_argument('--player', type=Path, default=ROOT/'bloodshot/target/mokum_film')
    parser.add_argument('--frame', type=int)
    parser.add_argument('--size', help='preview dimensions, e.g. 640x360')
    parser.add_argument('--spp', type=int, help='preview samples per pixel (default 8)')
    parser.add_argument('--complete', action='store_true', help='already the default')
    parser.add_argument('--production', action='store_true',
                        help='original resolution, sample counts, OIDN and numbered post inputs')
    args = parser.parse_args()
    if args.shot in CUTS and not args.production:
        parser.error('render one shot for a preview or use --production for a cut')
    if args.frame is not None and args.shot in CUTS:
        parser.error('--frame requires one shot')
    if args.production and (args.size or args.spp or args.shot == 'auto'):
        parser.error('production uses the final shots and their original settings')
    if args.spp is not None and args.spp < 1:
        parser.error('samples must be positive')
    player = args.player.resolve(strict=True)
    out = args.output.resolve()
    names = CUTS.get(args.shot, [args.shot])
    for name in names:
        take = read(name, args.frame)
        for path in sorted(files(take, args.frame)):
            if not (ROOT/path).is_file():
                raise SystemExit(f'Missing {path}. Run python3 tools/fetch.py {args.shot}'
                                 + (f' --frame {args.frame}' if args.frame is not None else ''))
    out.mkdir(parents=True, exist_ok=args.production)
    for name in names:
        take = read(name, args.frame)
        size, spp = settings(name)
        env = dict(os.environ, BLOODSHOT_TRACE='cpu')
        if args.production:
            env['BLOODSHOT_DENOISE'] = 'oidn'
        else:
            size = args.size or ('180x320' if name.startswith('v') else '320x180')
            spp = args.spp or 8
        env['BLOODSHOT_SPP'] = str(spp)
        target = out/(name if args.production else 'frames')
        target.mkdir(exist_ok=True)
        for section in ranges(take, args.frame):
            frames = [i for i in section if not (target/f'{i:04d}.png').exists()]
            if not frames:
                continue
            with tempfile.TemporaryDirectory(dir=target) as temp:
                subprocess.run([player, '--stills', temp, '--at', ','.join(f'f{i}' for i in frames),
                                '--size', size, '--scale', '1', '--set', f'take={TAKES[name]}',
                                '--set', f'first={frames[0]}', '--set', f'until={frames[-1]+1}',
                                '--set', f'spp={spp}'], cwd=ROOT/'engine', env=env, check=True)
                for i in frames:
                    dest = f'{i:04d}.png' if args.production else f'f{i}.png'
                    (Path(temp)/f'f{i}.png').rename(target/dest)
        if not args.production and args.frame is None and name != 'auto' and take['n'] > 1:
            subprocess.run(['ffmpeg', '-v', 'error', '-framerate', '24', '-i', 'frames/f%d.png',
                            '-an', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '16',
                            '-movflags', '+faststart', name+'.mp4'], cwd=out, check=True)


if __name__ == '__main__':
    main()
