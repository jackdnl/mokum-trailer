# Making the Mokum trailer

Start with [shots.py](py/shots.py). Every `@shot` sets the length in beats and a clock that maps screen frames to simulation time. The function below it puts the camera in the scene. The full cut runs for 1,110 frames at 24 fps. The 360-frame vertical cut uses `@tall` to take intervals from those same clocks and place new cameras.

For the splash, follow `s11`. The first ten frames advance the car clock from 3.78 to 4.10 seconds. At water contact the rate changes. In `s12`, [vis.py](py/vis.py) places the fish's landing at frame 20 and the heron's grab at frame 40.

## From the street to the finished frame

| Stage | Source |
| --- | --- |
| Build the corner | [stadset.py](py/stadset.py) assembles the street. [gevel.py](py/gevel.py) adds façades, [steen.py](py/steen.py) shapes individual bricks and [held.py](py/held.py) builds the impact area. |
| Break the railing | [crash.py](py/crash.py) sets up rigid bodies and reads the resulting track. [deuk.py](py/deuk.py) drives the denting pass. [stuk.py](py/stuk.py), [fles.py](py/fles.py) and [glas.py](py/glas.py) handle fragments, bottles and lamps. |
| Enter the canal | [romp.py](py/romp.py) builds a signed distance field of the car. [plons.py](py/plons.py) transforms the crash state into solver coordinates and reads the output. [plens.py](py/plens.py) turns it into water, foam and spray. |
| Animate the shot | [clips.py](py/clips.py) combines moving geometry and lights. [reiger.py](py/reiger.py) adds close-up feathers. [film.py](py/film.py) writes cameras and scene references into a take. |
| Finish the picture | [post.py](py/post.py) combines temporal filtering, glow, underwater blur, grading, captions and grain. [kaart.py](py/kaart.py) draws the end card. |

## Water solver

[plons.cpp](sim/plons.cpp) and [plons_step.h](sim/plons_step.h) solve the car's motion together with the liquid pressure on a staggered grid. In metres, positive X points out from the quay, Y up and Z south along the wall. The production run `fijn` used 3.5 cm cells and started at 3.80 seconds on the car clock. The defaults in the source differ.

Check the solver from this directory with a C++17 compiler and OpenMP. This only checks syntax.

```sh
g++ -std=c++17 -fopenmp -fsyntax-only sim/plons.cpp
```

The solver writes one `wNNNN.bin` per sample. Compare `output` in the header with `Water` in [plons.py](py/plons.py) for the binary layout. The first six integers identify the format and record counts. Fourteen doubles hold the clock and car state, followed by surface vertices, triangles, spray and bubbles.

## Run the edit

The player only needs the baked layers. The archive scripts use Python 3.12.11 and the [production package versions](../requirements.txt). From the repository root, prepare an environment and inspect both cuts.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export MOKUM_ROOT="$PWD" PYTHONPATH="$PWD/tools"
python archive/py/shots.py
```

The shot list reads the original `sim/lang` track. One beat is ten frames. The main shot list contains 990 rendered frames followed by a 120-frame title. The vertical edit has 310 rendered frames and a 50-frame title. The bird silhouette on the card uses the same rig and movement data as the bird in the street.

## Render and finish a cut

Build the player as in the [quickstart](../README.md). For production settings install [Open Image Denoise 2.5.1](https://github.com/RenderKit/oidn/releases/tag/v2.5.1). On Linux put its libraries on the loader path or set `BLOODSHOT_OIDN_LIB` to the absolute path of `libOpenImageDenoise.so.2` with its dependencies available.

The following commands are full renders. Budget for hours of work, substantial RAM for the city and spray, and additional disk space for PNGs. The player runs one group of frames at a time. It resumes by skipping numbered frames already in the output directory. Use a new directory when changing the scene or build.

```sh
python tools/fetch.py film
python tools/render.py film out/final --production
python archive/py/post.py film jobs=1 crf=15
```

For the vertical cut use the same environment and output tree. The vertical names begin with `v`, so they coexist with the wide shots.

```sh
python tools/fetch.py vertical
python tools/render.py vertical out/final --production
python archive/py/post.py hoog jobs=1 crf=16
```

The encoder writes `mokum-trailer-1920x1080.mp4` or `mokum-vertical-1080x1920.mp4` at 24 fps with the corresponding final mix encoded as stereo AAC at 320 kb/s. The original H.264 settings use CRF 15 for wide and CRF 16 for vertical. The public post script stops if required frames are missing. It leaves existing movies alone. Use `python tools/fetch.py masters` for the original scored movies in `masters/`.

[production.py](../tools/production.py) selects the take and samples per pixel from the final render lists. Shots s08, s09, s09b, s10, s10b, s11, s12, s14, v6, v6b and v7 used 64 samples on Metal. The remaining motion shots used 32 on CPU. Three shots used the `klad` takes. For s05 the feather detail was expensive enough to require the smaller city layers. The closing shot s15 was rendered again after a bottle covered the heron's head in the reflection. The release includes the final clip. The public runner uses the CPU tracer for both groups and passes the original shutter, camera and layer references to the player. [render.py](../tools/render.py) divides work at clip boundaries and sets `first` and `until` so the player only loads relevant animation ranges.

For an individual production frame, use `python tools/render.py s13 out/final --frame 48 --production` after fetching that frame. It writes `out/final/s13/0048.png`. Preview settings write to a separate directory and skip the finishing passes.

## Inspect the original bakes

After `python tools/fetch.py all`, run the two read-only production checks.

```sh
python archive/py/lengte.py
python archive/py/telling.py
```

The length check reports empty leading records for the skid marks on s07, s08, v3 and v4. The tyres have yet to lay those marks. The second check looks for gaps in the per-frame record offsets.

To study the generation steps, use a disposable copy. The original bake scripts write files in place. Some run on import. The cached skid data is a Python pickle, so use only a verified copy. The committed takes and released MSET files are the playback reference. Re-running individual scripts can overwrite hand-tuned layers.

* [bak.py](py/bak.py) divides the motion into ranges. [neem.py](py/neem.py) writes camera and layer instructions. [nabak.py](py/nabak.py) rebuilds changed ranges.
* [crash.py](py/crash.py) and [deuk.py](py/deuk.py) call the two Bloodshot studies. Build them in the patched checkout with `./scripts/bloodshot build mokum_crash` and `./scripts/bloodshot build mokum_deuk`.
* The water solver executable belongs at `sim/plons` relative to the repository root. Build it there with `g++ -O3 -march=native -ffast-math -fopenmp -std=c++17 archive/sim/plons.cpp -o sim/plons`. The supplied `sim/fijn/` snapshots contain the actual 3.5 cm run, which used a 514 × 286 × 629 grid. No solver run is needed to play the shots.
* [stills.py](py/stills.py) defines three dedicated cameras. The seven delivered pictures also include v8 frame 30, s09b frame 10, s11 frame 28 and s10 frame 40. [foto.py](py/foto.py) exports the take files.
* [geluid.py](py/geluid.py) places sound effects against the shot and car clocks. [klank.py](py/klank.py) reads the original recordings. See [Half zeven](../SOUND.md) for the composition, stems, listener position at mix time and both final mixes.

The Python sources have portable paths and some formatting changes. The local queue, machine locks, remote transfers and private production notes are omitted. The public build, download and render commands replace those launch steps.
