# Original files and credits

[manifest.csv](manifest.csv) lists every scene reference in every published take. Paths are relative to the repository root. The player runs one directory lower, so `../sets/held.mset` in a take refers to `sets/held.mset` here. [SHA256SUMS](SHA256SUMS) covers all included scene data, takes and simulation files.

## Supplied

| File | Origin |
| --- | --- |
| `dl/glb/2d44c05d/a.glb` | [Volvo 740](https://sketchfab.com/3d-models/volvo-740-2d44c05d36424ceb96e6da7451df782d) by [Dennis Andersson (bigslavehd)](https://sketchfab.com/bigslavehd), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original GLB contains the credit and licence. |
| `clips/auto.mset` | The film's adaptation of the same Volvo, under the same attribution. Production changes include scale, wheel separation, paint, lamps, surface treatment and conversion to MSET. See [auto.py](archive/py/auto.py) and [volvo.py](archive/py/volvo.py). Keep the credit, source, licence and change history when sharing. |
| `sets/lucht.hdr` | [Evening Road 01 (Pure Sky)](https://polyhaven.com/a/evening_road_01_puresky) by Sergej Majboroda, sky edit by Jarod Guest, [CC0](https://polyhaven.com/license). Production resized, oriented and warmed the sky and added a halo. The finished HDR is included as used. |
| `sets/water.mset`, `clips/vol/golf-s09-000.mset` | Film-generated canal surface and ripple normals. See [watervlak.py](archive/py/watervlak.py), [rimpel.py](archive/py/rimpel.py) and [getij.py](archive/py/getij.py). |
| `clips/vol/glas-s09.mset`, `clips/vol/glas-s09b.mset` | Film-generated headlight glass, bottles and fragments. The label is drawn in [fles.py](archive/py/fles.py#L44). |
| `sim/lang*`, `takes/auto.json`, `takes/vol/*.json` | Production rigid-body inputs, names, tracks, water-drag and debris data, plus the original camera, light and layer instructions. See [crash.py](archive/py/crash.py) and [shots.py](archive/py/shots.py). |

## What a full replay needs

Only restore missing layers if you already have authorised copies of the original exports. Copy the files marked `omitted` for the chosen take to the exact paths in the manifest, then run the same render command with `--complete`. That mode passes the original take straight to the player. There is no public download for the assembled game exports. A model download alone cannot reconstruct an animated scene file.

* **Volvo study.** Requires `sets/held.mset`, `sets/lo/stad.mset` and `sets/lo/west.mset` for the full surroundings.
* **Impact.** Both angles require the eight city sets in the manifest. Each also needs its own main clip, `clips/vol/s09-000.mset` or `clips/vol/s09b-000.mset`. These contain the vehicle together with game geometry and textures, including bicycles. They are withheld intact. No mesh was extracted from them.
* **City and animals.** The original bake reads the game's `assets/pakken/` tiles, façades and scans, `assets/atlas.json`, `assets/bakens.json` and `assets/dieren/beweging.{json,bin}`. The [municipal panorama catalogue](https://data.overheid.nl/dataset/jtwywakh0dstkg) covers source imagery from Gemeente Amsterdam ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The [panorama API](https://api.data.amsterdam.nl/panorama/panoramas/) supplies imagery alone. Rights to the assembled city, kits, texture atlases, animals and recorded motion were not established for redistribution.
* **Sky and canal bed.** To inspect the raw sources, obtain the 4K HDR from the sky link above as `dl/hdri/evening_road_01_puresky_4k.hdr`. [Mud Forest](https://polyhaven.com/a/mud_forest) by eye-candy.xyz ([CC0](https://polyhaven.com/license)) supplied the diffuse JPEG and 16-bit displacement PNG for [bodem.py](archive/py/bodem.py). Use `dl/ph/mud_forest/diff.jpg` and `dl/ph/mud_forest/disp.png`. Check [the original download hashes](downloads.sha256) before using them. The underwater environment, simulation caches and assembled underwater passes are excluded.
* **Finishing.** The title used licensed [Georgia Bold Italic](https://learn.microsoft.com/typography/font-list/georgia) and [Arial Bold](https://learn.microsoft.com/typography/font-list/arial). The font files, masks and audio are outside the playback example. There are no recordings, samples, music or mixes here.
