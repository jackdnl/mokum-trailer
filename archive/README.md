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

## Scope and dependencies

These are selected production sources from the trailer's Python and simulation directories. They have been formatted for reading. This edition replaces machine paths, corrects the duration comment in `shots.py`, and omits the local preview launcher, render queues, final encoding and audio. Set `MOKUM_CARD_ADDRESS` for the optional text below the title.

The scripts depend on NumPy, SciPy, OpenCV, Numba, Shapely, mapbox-earcut and Pillow. The font fallback calls Fontconfig and the raster preview writer calls FFmpeg. Use this directory as the working directory, put `py` and `../tools` on the Python module search path, and set `MOKUM_ROOT` to the working data directory. The shared scene writer is [mset.py](../tools/mset.py).

The shot list runs from the repository root with the command in the [quickstart](../README.md). The crash track and Volvo GLB are included. A full rebake also reads the [missing production inputs](../ASSETS.md) and generated caches, plus the crash and deformation executables in `bloodshot/target/`. Several scripts run on import or patch existing clips in place. Use a disposable working copy for experiments. The playback commands never run the bake scripts.
