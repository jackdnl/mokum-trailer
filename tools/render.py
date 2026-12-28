"""Play original layers without editing any take or substituting missing assets."""
import argparse
import json
from pathlib import Path
import os
import subprocess

ROOT = Path(__file__).resolve().parents[1]
LAYERS = {
    'auto': {'../clips/auto.mset', '../sets/water.mset'},
    's09': {'../clips/vol/glas-s09.mset', '../clips/vol/golf-s09-000.mset'},
    's09b': {'../clips/vol/glas-s09b.mset', '../sets/water.mset'},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shot', choices=LAYERS)
    parser.add_argument('output', type=Path, help='new directory')
    parser.add_argument('--player', type=Path, default=ROOT/'bloodshot/target/mokum_film')
    parser.add_argument('--frame', type=int, help='single zero-based frame')
    parser.add_argument('--size', default='320x180')
    parser.add_argument('--spp', type=int, default=8)
    parser.add_argument('--complete', action='store_true', help='require all original files')
    args = parser.parse_args()
    player = args.player.resolve(strict=True)
    name = args.shot
    src = ROOT/'takes'/('' if name == 'auto' else 'vol')/(name+'.json')
    take = json.loads(src.read_text())
    frames = range(take['n'])
    if args.frame is not None:
        if args.frame not in frames:
            parser.error('frame outside take')
        frames = [args.frame]

    # The original player resolves ../sets and ../clips against the process cwd.
    # Preserve those paths, camera, shutter and lighting. Limit membership only.
    for key in ('sets', 'clips'):
        if not args.complete:
            for entry in take[key]:
                if entry['f'] not in LAYERS[name]:
                    print('Omitting', entry['f'])
            take[key] = [e for e in take[key] if e['f'] in LAYERS[name]]
    cwd = ROOT/'engine'
    for ref in [take['dome']] + [e['f'] for e in take['sets'] + take['clips']]:
        if not (cwd/ref).is_file():
            raise SystemExit(f'Missing original dependency: {ref}')
    out = args.output.resolve()
    out.mkdir(parents=True)
    if not args.complete:
        src = out/'layers.json'
        src.write_text(json.dumps(take, indent=2))
    env = dict(os.environ, BLOODSHOT_TRACE='cpu', BLOODSHOT_SPP=str(args.spp))
    subprocess.run([player, '--stills', out/'frames', '--at', ','.join(f'f{i}' for i in frames),
                    '--size', args.size, '--scale', '1', '--set', f'take={src}',
                    '--set', f'spp={args.spp}'], cwd=cwd, env=env, check=True)
    if args.frame is None and name != 'auto':
        subprocess.run(['ffmpeg', '-v', 'error', '-framerate', '24', '-i', 'frames/f%d.png',
                        '-an', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '16',
                        '-movflags', '+faststart', name+'.mp4'], cwd=out, check=True)


if __name__ == '__main__':
    main()
