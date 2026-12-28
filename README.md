# Mokum — the canal crash

![The Volvo over the Prinsengracht](still-2.jpg)

A heron won't move. A red Volvo swerves, goes through the bicycles and railing, and lands in the canal. Two minutes later the bird is standing on its roof.

This is the Bloodshot source for the Mokum trailer. The [visual release](https://github.com/jackdnl/mokum-trailer/releases/tag/assets-v1) contains the original scene files for both cuts, including the Amsterdam streets, animals, car, glass and water. The player reads the actual takes. The [soundtrack release](https://github.com/jackdnl/mokum-trailer/releases/tag/soundtrack-v1) includes the finished films, the original score and the final mixes.

**Watch the original films** · [Wide, 46.25 s](https://github.com/jackdnl/mokum-trailer/releases/download/soundtrack-v1/mokum-trailer-1920x1080.mp4) · [Vertical, 15 s](https://github.com/jackdnl/mokum-trailer/releases/download/soundtrack-v1/mokum-vertical-1080x1920.mp4)

[Listen to “Half zeven”](https://github.com/jackdnl/mokum-trailer/releases/download/soundtrack-v1/alleen-muziek.wav) · [Read the composition](archive/py/muziek.py) · [Rebuild the soundtrack](SOUND.md)

[Approach](still-1.jpg) · [Impact](extra/still-5-hek.jpg) · [Airborne](extra/still-7-sprong.jpg) · [Splash](extra/still-6-plons.jpg) · [Aftermath](still-3.jpg) · [Closing shot](extra/still-4-half-zeven.jpg)

## Render a frame

Start with frame 48 of the underwater shot. It needs about 166 MB of downloads beyond Git. The same downloader works for a single frame of the crash, a shot, an edit or the whole project.

On Linux x86-64, install Git, Bash, Python 3.11+, curl, zstd, FFmpeg with libx264 and the [pinned Bloodshot Linux dependencies](https://github.com/anomalyco/bloodshot/blob/5de403854dd238a0c7e8acc22bc5391adccbd67c/docs/setup.md#linux-headless). These include an x86-64-v3 CPU, Clang with C23 `#embed`, glslc and FFmpeg 8.1+ development headers. Extract [wgpu-native v29.0.1.1](https://github.com/gfx-rs/wgpu-native/releases/tag/v29.0.1.1) to `~/.local/opt/wgpu-29` or set `WGPU_HOME` to the directory containing `include/` and `lib/`. The CPU tracer still needs a Vulkan device for the host. For software Vulkan, set `VK_DRIVER_FILES` to your installed Mesa Lavapipe ICD JSON.

```sh
git clone https://github.com/jackdnl/mokum-trailer.git
cd mokum-trailer
sha256sum -c SHA256SUMS
python3 tools/fetch.py s13 --frame 48
./build.sh
python3 tools/render.py s13 proof-canal --frame 48
```

Open `proof-canal/frames/f48.png`. This is a small, ungraded preview at 320×180 and 8 samples per pixel. The geometry, camera, shutter and lighting come directly from the production files.

For the impact, run the following on a machine with enough memory for the city. This downloads about 736 MB and expands to about 1.5 GB of scene data. Rendering needs additional memory for textures and acceleration structures.

```sh
python3 tools/fetch.py s09
python3 tools/render.py s09 proof-impact --size 640x360 --spp 16
```

Open `proof-impact/s09.mp4`. Shot previews are silent. Use a fresh output directory for each preview. Use `s09b` for the reverse angle or `auto` for the separate four-frame Volvo study.

## What made the shot work

The brief was to make one real Amsterdam corner convincing, give the car weight through the impact and end on a quiet joke. The scene uses the Egelantiersgracht corner after rain, Friday at 18:28. [The lighting code](archive/py/film.py) moves the sun 2.6° to align it with the street. During production, eight elms and two parked cars were removed from the line of action. The supplied files preserve those choices.

At **16.25 seconds**, [s09 and s09b](archive/py/shots.py#L332-L392) spend 40 screen frames on a fraction of a second. One camera sits 30 cm above the canal and looks along the quay. The reverse angle drops to 2 cm and tracks the nose of the car. Their simulation windows overlap at 3.37–3.41 seconds, so the viewer sees part of the same impact twice. [The bottles](archive/py/fles.py) start in a crate of 24 on a bicycle. [The glass pass](archive/py/glas.py) bakes fragments independently of the car.

[Read the production guide](archive/README.md) for the shot clocks, rigid bodies, dents, water solver, feathers, grading and final encode.

## Download options

| Command | Contents |
| --- | --- |
| `python3 tools/fetch.py s13 --frame 48 --list` | Show package sizes without downloading |
| `python3 tools/fetch.py film` | Wide shots, title inputs and finished mix (28.8 GB) |
| `python3 tools/fetch.py vertical` | Vertical shots, title inputs and finished mix (13.2 GB) |
| `python3 tools/fetch.py stills` | The three dedicated still cameras |
| `python3 tools/fetch.py sources` | Bake inputs, city, effects, stems, instruments and water simulation (9.1 GB) |
| `python3 tools/fetch.py masters` | Both finished MP4s under `masters/` (181 MB) |
| `python3 tools/fetch.py audio` | Scores, final mixes, stems, instruments and effects inputs (1.79 GB) |
| `python3 tools/fetch.py all` | All takes, alternate layers, source data, sound and finished films |
| `python3 tools/fetch.py all --check` | Verify a fully populated checkout offline |

The full download is about 50 GB. Allow 90 GB for the extracted project, plus space for the toolchain and renders. Downloads resume on rerun. The downloader checks the SHA-256 digest of each package and every extracted file and refuses to overwrite a different file. It removes the downloaded archives after extraction unless given `--keep`.

## Versions and scope

[build.sh](build.sh) fetches [Bloodshot 5de403854dd238a0c7e8acc22bc5391adccbd67c](https://github.com/anomalyco/bloodshot/tree/5de403854dd238a0c7e8acc22bc5391adccbd67c) into a new `bloodshot/` directory, applies [the production renderer changes](engine/look.patch), copies in the [player](engine/src/examples/flagship/mokum_film/main.blood) and builds with Blood 0.0.23 (`f3fc22cb0beab5bef698feaf274a7d472deb61af`). Setup downloads the pinned compiler and packages.

The public scripts replace machine-specific paths and job scheduling. The original assets, masks, effects tracks and take files are byte-for-byte copies. The finished films and audio downloads are also byte-for-byte copies. The original used both Metal and CPU rendering. Different backends and encoders can produce different pixels.

[Asset credits](ASSETS.md) · [Per-take references](manifest.csv) · [Visual and input hashes](assets.json) · [Sound and master hashes](soundtrack.json) · [Git asset hashes](SHA256SUMS) · [Bloodshot MIT notice](engine/LICENSE)

## Licence

Jack’s original work is under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE). See [scope and third-party credits](ASSETS.md#licence) for the code, recordings, artwork and release files.
