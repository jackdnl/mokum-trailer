# Production files and credits

The repository contains the player, renderer patch, scene and finishing scripts, camera data, Volvo source model, hero stills, title masks, rigid-body track and effects-only audio. The [release](https://github.com/jackdnl/mokum-trailer/releases/tag/assets-v1) holds the larger original files.

## Finding an asset

[manifest.csv](manifest.csv) maps each take to the exact file, package, byte count and SHA-256. The player runs one directory below the repository root. A reference such as `../sets/held.mset` resolves to `sets/held.mset`. [assets.json](assets.json) lists the contents of every release download. Each Zstandard file holds a single original scene file. The tar archives group related inputs. [SHA256SUMS](SHA256SUMS) covers original data in Git.

| Path | Contents |
| --- | --- |
| `takes/vol/` | Full-resolution take definitions for both edits and the three still cameras |
| `takes/klad/` | Production overrides for s05, s14 and s15, with the original lower-resolution city layers |
| `takes/foto/` | The seven take files used for 4K photography |
| `clips/vol/` | The car, animals, bikes, rail, water, lamp glass, bottles, feather detail, skid marks and breeze, split into the original frame ranges |
| `sets/` | Street, houses, canal, bridge, boats, elms, underwater set, water surfaces, environments and alternate detail levels |
| `assets/` | The game exports used to build the street, including city tiles, kit scans, landmark coordinates, animal animation and sound inputs |
| `sim/lang*`, `sim/romp.sdf`, `sim/fijn/` | The crash track, collision hull, debris and 178 water solver snapshots |
| `cache/` | Production bake inputs including wheel marks, leaf sprites, shell geometry and water normals |
| `titel/` | Original title and caption masks, metrics and lettering settings |
| `geluid/` | Original effects-only bounces, recording credits, input list and individual field recordings |

## Picture

* [Volvo 740](https://sketchfab.com/3d-models/volvo-740-2d44c05d36424ceb96e6da7451df782d) by [Dennis Andersson (bigslavehd)](https://sketchfab.com/bigslavehd), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original GLB at `dl/glb/2d44c05d/a.glb` contains the credit and licence. The production adaptation changed scale, wheel separation, paint, lamps, exhaust, materials and animation, added crash deformation and converted the model to MSET. See [auto.py](archive/py/auto.py) and [volvo.py](archive/py/volvo.py).
* Façade textures use [Kernregistratie Panoramabeelden](https://data.overheid.nl/dataset/jtwywakh0dstkg) by Gemeente Amsterdam, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The game processed and projected municipal imagery onto house fronts. [gevel.py](archive/py/gevel.py) adds windows, frames and rooms.
* [Evening Road 01 (Pure Sky)](https://polyhaven.com/a/evening_road_01_puresky) by Sergej Majboroda, sky edit by Jarod Guest, and [Mud Forest](https://polyhaven.com/a/mud_forest) by eye-candy.xyz, [CC0](https://polyhaven.com/license). Production oriented, resized and warmed the sky and added a halo. The canal floor uses the diffuse map and displacement scan. The [raw download hashes](downloads.sha256) and finished files are included.
* [Georgia Bold Italic](https://learn.microsoft.com/typography/font-list/georgia) and [Arial Bold](https://learn.microsoft.com/typography/font-list/arial) supplied the lettering. The film reads the supplied masks without needing the font binaries. [letters.swift](archive/mac/letters.swift) is the original CoreText rasterizer.

## Sound

The two `alleen-geluid` WAVs are the original 48 kHz stereo effects exports. [BRONNEN.txt](geluid/BRONNEN.txt) records the source links, contributors, changes and licence for each recording. The music credit describes the original film. The composition, instrumental samples, music stems, combined masters and scored videos are excluded.

Preserve applicable credits, licence links and change notices when reusing third-party material. Bloodshot's [MIT notice](engine/LICENSE) applies to Bloodshot. The asset-specific terms above apply to their respective files. No blanket licence is granted for the remaining original work.
