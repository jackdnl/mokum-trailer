# Half zeven

“Half zeven” is the original waltz for the canal crash. The film runs at 24 frames per second. A beat lasts ten frames, so the railing impact at frame 390 falls exactly on beat 39, 16.25 seconds in. The vertical edit has its own 36-beat arrangement.

## Listen or watch

| Original file | Wide · 1,110 frames · 46.25 s | Vertical · 360 frames · 15 s |
| --- | --- | --- |
| Finished film | [1920×1080 MP4](https://github.com/jackdnl/mokum-trailer/releases/download/soundtrack-v1/mokum-trailer-1920x1080.mp4) | [1080×1920 MP4](https://github.com/jackdnl/mokum-trailer/releases/download/soundtrack-v1/mokum-vertical-1080x1920.mp4) |
| Final mix | [mokum.wav](https://github.com/jackdnl/mokum-trailer/releases/download/soundtrack-v1/mokum.wav) | [mokum-hoog.wav](https://github.com/jackdnl/mokum-trailer/releases/download/soundtrack-v1/mokum-hoog.wav) |
| Score alone | [alleen-muziek.wav](https://github.com/jackdnl/mokum-trailer/releases/download/soundtrack-v1/alleen-muziek.wav) | [alleen-muziek-hoog.wav](https://github.com/jackdnl/mokum-trailer/releases/download/soundtrack-v1/alleen-muziek-hoog.wav) |
| Effects alone | [alleen-geluid.wav](geluid/alleen-geluid.wav) | [alleen-geluid-hoog.wav](geluid/alleen-geluid-hoog.wav) |

The WAVs are stereo 48 kHz float32. Each channel has 2,220,000 samples in the wide cut and 720,000 in the vertical cut. Use the finished mix for picture. Adding the two solo bounces skips the cut-specific filtering, ducking, gain and peak limiting.

## Download and verify

From the repository root, choose any of these commands with Python 3.11+ and curl. No renderer is required.

```sh
python3 tools/fetch.py masters   # both original MP4s under masters/
python3 tools/fetch.py mix       # both finished WAVs under geluid/
python3 tools/fetch.py score     # both music-only WAVs
python3 tools/fetch.py audio     # all four WAVs, stems, instruments and effects inputs
python3 tools/fetch.py audio --check
```

For individual inputs use `stems`, `samples` or `foley`. [soundtrack.json](soundtrack.json) gives the path, byte count and SHA-256 of each original file and its [release download](https://github.com/jackdnl/mokum-trailer/releases/tag/soundtrack-v1). To check all eight downloads manually, put them beside [soundtrack.sha256](soundtrack.sha256) and run `sha256sum -c soundtrack.sha256`. The effects inputs come from `inputs-foley.tar` in [assets-v1](https://github.com/jackdnl/mokum-trailer/releases/tag/assets-v1). The effects bounces are in [SHA256SUMS](SHA256SUMS).

## Run the session

Use the [Python 3.12.11 environment](archive/README.md#run-the-edit) and FFmpeg on PATH with the ebur128 filter. After fetching `audio`, run these from the root to mix the archived 19 wide and 15 vertical stems with the original sound effects.

```sh
python tools/rebuild_audio.py film --from-stems
python tools/rebuild_audio.py vertical --from-stems
sha256sum geluid/mokum*.wav out/audio-*/geluid/mokum*.wav
```

To run the composition and sampler first, use new output directories.

```sh
python tools/rebuild_audio.py film --output out/score-film
python tools/rebuild_audio.py vertical --output out/score-vertical
```

The runner checks the inputs and creates a fresh work directory per cut. Inside it, look in `geluid/` for the final mix, effects and score. The full run also writes the stems there. The stems extend past picture for decay. The original scripts write in place, so use the runner to protect the references. For an input check alone, append `--check`. The [picture finishing commands](archive/README.md#render-and-finish-a-cut) use the original released WAVs. Fetch `masters` for the exact encoded films.

* [muziek.py](archive/py/muziek.py) holds the composition and the short edit. The runner sets `SNIT=hoog` for the vertical cut. [band.py](archive/py/band.py) reads the recorded instruments and the original pitch measurements in `geluid/instr/toon.json`. [orkest.py](archive/py/orkest.py) documents how those measurements were made.
* [geluid.py](archive/py/geluid.py) places sounds against the shot and car clocks. Its `master` function mixes the buses. `finish` targets −14.5 LUFS with a look-ahead limiter. [klank.py](archive/py/klank.py) supplies the audio utilities. The scripts use portable paths and a work-local loudness measurement file.
* The instrument archive contains the 1,276 local WAVs used for the production library. Each matched its Git blob in [Versilian Studios VSCO 2 Community Edition](https://github.com/sgossner/VSCO-2-CE/tree/52ceb8232052f43e60090dbdccc6eff7d0252ac2). The samples retain [CC0 1.0](geluid/VSCO-LICENSE). See [recording credits](geluid/BRONNEN.txt) for the other sounds and [licence scope](ASSETS.md#licence) before redistribution.

## What was checked

The mixer calculates the arriving engine sound from the camera’s distance and angle to the car. Production moved the s06 picture camera to the bonnet after the mix. [mix_camera.py](archive/py/mix_camera.py) preserves the earlier, behind-the-wheel position from the production snapshots for sound only. Using the final picture camera instead changes the car pass in both mixes.

Running both `--from-stems` commands on Linux x86-64 with Python 3.12.11 and FFmpeg 8.0.1 reproduced all six WAVs byte for byte, including the two final mixes. Both original MP4 audio streams start at zero and end with picture. Comparing decoded AAC with the corresponding WAV gave zero sample lag at three points per cut. AAC is lossy. The videos are the original files. The check did not regenerate stems from samples or re-encode picture.
