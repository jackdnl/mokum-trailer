# Mokum · making the canal crash

A heron won't move. A red Volvo swerves, goes through the bikes and the railing, and lands in the Prinsengracht. Two minutes later the bird is standing on the roof.

This is a **partial source release** of the Bloodshot trailer. You can play the original Volvo lighting study, render two isolated effects passes from the finished edit and run the shot list against the actual crash track. The Amsterdam streets, animals and main crash geometry depend on game assets outside this release. You won't see the Volvo crash in the isolated passes.

## Start with the edit

The brief was to make one real Amsterdam corner convincing, give the car weight through the impact and end on a quiet joke. The film uses the Egelantiersgracht corner after rain, Friday at 18:28. The sun was shifted 2.6° to align with the street to backlight the approach. See [film.py](archive/py/film.py) and [the sky preparation](archive/py/lucht.py).

With Python 3 and NumPy installed, start here. No renderer needed.

```sh
git clone https://github.com/jackdnl/mokum-trailer.git
cd mokum-trailer
sha256sum -c SHA256SUMS
MOKUM_ROOT="$PWD" PYTHONPATH=tools python3 -B archive/py/shots.py
```

Look for **16.25 s** in the output. [s09 and s09b](archive/py/shots.py#L332-L392) spend 40 screen frames on a fraction of a second. The first camera sits 30 cm above the canal and looks along the quay. The second drops to 2 cm and tracks the nose of the car. Their simulation windows overlap at 3.37–3.41 s, so you see part of the same impact twice. [The bottle simulation](archive/py/fles.py) starts with 24 empties in a bicycle crate. [The glass pass](archive/py/glas.py) bakes the flying pieces separately, which is why those two layers can still play here.

[Read the production code guide](archive/README.md) for the rigid bodies, dents, water solver, feathers and finishing passes. The main cut runs 1,110 frames at 24 fps. The vertical edit reframes the action for 360 frames. The 30 final take files cover the photographed shots of both edits and three stills. The title cards are separate.

## Render the available layers

Tested on x86-64 Linux with software Vulkan. Start with Git, Bash, Python 3, FFmpeg with libx264 and the [pinned Linux build dependencies](https://github.com/anomalyco/bloodshot/blob/5de403854dd238a0c7e8acc22bc5391adccbd67c/docs/setup.md#linux-headless), including a C23-capable Clang, glslc and FFmpeg development headers. Extract [wgpu-native v29.0.1.1](https://github.com/gfx-rs/wgpu-native/releases/tag/v29.0.1.1) to `~/.local/opt/wgpu-29` or set `WGPU_HOME` to the directory containing `include/` and `lib/`. The CPU tracer still needs a Vulkan device for the host. For software-only rendering, select the Mesa Lavapipe ICD installed by your distribution via `VK_DRIVER_FILES`.

```sh
./build.sh
python3 tools/render.py auto proof-car --frame 0
python3 tools/render.py s09 proof-glass
python3 tools/render.py s09b proof-reverse
```

Each output directory must be new. Open `proof-car/frames/f0.png`, `proof-glass/s09.mp4` and `proof-reverse/s09b.mp4`. Omit `--frame 0` for all four independent car tests. The two silent clips are 20 frames each. Expect isolated fragments against sky and water, with empty space where the city and crash would be. These are quick 320×180, 8-sample CPU previews. The final film had additional lighting in the missing layers, reflections, occlusion, denoising and post work.

[build.sh](build.sh) fetches [Bloodshot 5de4038](https://github.com/anomalyco/bloodshot/tree/5de403854dd238a0c7e8acc22bc5391adccbd67c) into a new `bloodshot/` directory, applies [the production renderer changes](engine/look.patch), installs the [player](engine/src/examples/flagship/mokum_film/main.blood) and builds with Blood 0.0.23 (`f3fc22cb0beab5bef698feaf274a7d472deb61af`). Setup downloads the pinned compiler and packages. No game installation is required.

[render.py](tools/render.py) writes a list of the available layers to the output directory and prints every omission. It leaves the original take, camera, shutter, material, light and geometry files untouched. Add `--complete` to require all original layers. This will stop on the first missing file in a public checkout.

## Files and rights

[Asset credits and dependencies](ASSETS.md) · [Per-take file manifest](manifest.csv) · [Checksums of original data](SHA256SUMS)

The takes, models, scene layers, sky and simulation data here are byte-for-byte copies. The archived Python and C++ source has been prepared for public reading. The build and playback helpers are new. No audio, finished film, game source or job infrastructure is included. Bloodshot's [MIT notice](engine/LICENSE) and the individual asset terms apply to their respective material. No blanket licence is granted for the remaining original work.
