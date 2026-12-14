# Hockey Net Filter

Real-time removal of protective netting from live hockey camera feeds, using a small neural network running on an NVIDIA GPU. It sits between the camera and your production software as an NDI filter.

> **Status: working prototype, not yet stream-ready.** See [Current status](#current-status) for what works and what doesn't.

## The problem

High school hockey rinks hang black protective netting between the spectators and the ice. When a camera is placed behind that netting, as many rinks require, the net ends up in the shot. The camera pans and zooms to follow play, so the net drifts in and out of frame. It often covers the bottom half of the picture.

The net has two parts:

- **A thin mesh.** The lines are about 2 px wide on a grid of roughly 25 px at 1080p. The scene is clearly visible through the gaps, but the lines still add up to a distracting dark texture.
- **A thick rope.** A dark band, roughly 10-35 px wide, runs along the net's top edge. It hides the scene completely.

For a live stream the viewer sees ice, players and a grid of black lines in the same frame. Cropping the net out isn't an option, because it is in the same place as the action.

**Goal:** take the raw camera feed, remove the netting in real time at 1080p60, and hand a clean feed to the production software (vMix, in this project) with no noticeable delay.

## Approach

```
Camera / vMix  --NDI-->  [ netfilter.exe ]  --NDI-->  vMix input
                         NDI receive (UYVY)
                         CUDA: colour convert (+ resize for 720p)
                         TensorRT U-Net (FP16)
                         CUDA: convert back to UYVY
                         NDI send (UYVY)
```

1. **Model.** A small fully convolutional U-Net (`NetRemoverV5` in `netfilter/model.py`, about 1.8 M parameters) predicts a residual that is added to the input frame. Most of the work happens at half resolution and below, which keeps it fast. Pixels with no net should come out unchanged.
2. **Near-side net only.** Only the netting in front of the camera is removed. The training data includes many tiles from above the net, with ceiling beams, glass, posts and far-side netting, as examples that must come out unchanged.
3. **Training data.** There are no paired netted/clean frames for this camera, so they are generated:
   - Net-free tiles are cut from real match footage (`tools/tile_scores.py`, `tools/clean_tiles.py`, `tools/far_tiles.py`).
   - A net layer is composited on top. Some layers are procedural nets (`netfilter/netsynth.py`: grid, perspective, blur, rope). The rest are real net transparency and colour maps estimated from netted frames in the footage (`tools/harvest_alpha.py`, `tools/rope.py`), randomly rotated, scaled and flipped.
4. **Inference.** The model is exported to ONNX in FP16, built into a TensorRT engine, and run by a C++/CUDA application (`app/main.cu`). The colour conversion, resizing and format conversion all run on the GPU.

## Requirements

- Windows 11 and an NVIDIA RTX GPU (developed on an RTX 4090 Laptop GPU)
- [CUDA Toolkit 13.5](https://developer.nvidia.com/cuda-downloads) and [TensorRT 11.5](https://developer.nvidia.com/tensorrt) (the paths in `app/CMakeLists.txt` assume `C:\Program Files\TensorRT`)
- [NDI 6 SDK](https://ndi.video/for-developers/ndi-sdk/) (`C:\Program Files\NDI\NDI 6 SDK`)
- Visual Studio 2026 Build Tools with the C++ workload (CMake and Ninja are included)
- Python 3.14 with PyTorch (CUDA 13 build) for training
- FFmpeg for frame extraction

## Quick start

### 1. Build the live filter

```bat
cd app
build.bat
```

This produces `app\build\netfilter.exe` and `app\build\ndi_test.exe` and copies the NDI and TensorRT DLLs next to them.

### 2. Build a TensorRT engine from a trained model

Engines are specific to the GPU and TensorRT version, so build them on the machine that will run the stream. The engine's size sets the processing size: a 1080 engine outputs 1080p, a 720 engine outputs 720p (the 1080p input is resized on the GPU).

```bash
python -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\python -m pip install numpy opencv-python-headless onnx onnxruntime

.venv\Scripts\python -m netfilter.export_onnx ckpt\net_v6.pt 1080 1920 v5
.venv\Scripts\python -m netfilter.export_onnx ckpt\net_v6.pt 720 1280 v5
"C:\Program Files\TensorRT\bin\trtexec.exe" --onnx=ckpt\net_v6_1080.onnx --saveEngine=ckpt\net_v6_1080.engine
"C:\Program Files\TensorRT\bin\trtexec.exe" --onnx=ckpt\net_v6_720.onnx --saveEngine=ckpt\net_v6_720.engine
```

TensorRT 11 only builds strongly typed networks, so the FP16 precision comes from the exported ONNX file. `export_onnx.py` already does this. The last argument selects the model class: `v5` for `net_v5.pt` and `net_v6.pt`, `v4` for older checkpoints.

### 3. Run it

```bat
app\build\netfilter.exe ckpt\net_v6_1080.engine "<input NDI source name>" NETFILTER_OUT [--late drop|pass|none] [--keep-top <rows>]
```

- The second argument is a substring of the NDI source name to connect to.
- The third argument is the name of the NDI output. Add it as an NDI input in vMix.
- Press `b` to toggle bypass (frames pass through unmodified) and `q` to quit.
- Input can be UYVY or BGRA/BGRX at any size. Use the 720 engine to get a 720p60 output as a fallback.
- `--late` controls what happens when a frame takes longer than the frame interval:
  - `drop` (default) discards the next input frame.
  - `pass` sends the next frame unprocessed.
  - `none` never skips.
- `--keep-top N` copies the top N rows of the frame through unfiltered. Use `--keep-top 60` to keep the preview timestamp crisp.
- The console shows the output and input frame rates, GPU time, total time per frame, and counts of skipped and dropped frames.

### Previewing a recording

```bat
app\preview.bat "C:\path\to\recording.avi" 300 --timestamp
```

This streams the recording as the NDI source `NETIN`. The start time in seconds (here 300) and `--timestamp` are both optional. With `--timestamp`, a small yellow counter in the top centre of every frame shows the recording's file name and the position as `HH:MM:SS:FF`, where FF is the frame within the second. Run `netfilter.exe` against `NETIN` with `--keep-top 60`, then open NDI Studio Monitor and pick `NETOUT` for the filtered feed and `NETIN` for the original. Both show the same counter, so you can quote exact moments when reporting issues.

Other test tools: `ndi_test.exe send <raw_bgra_file> <name>` loops a raw 1080p BGRA file as an NDI source, and `ndi_test.exe grab <name> <out.raw> <count>` saves frames from an NDI source.

## Training your own model

The model is trained on your own footage. The scripts expect two source recordings; the paths are set at the top of `tools/extract_frames.py`.

```bash
python tools/extract_frames.py a            # 1 frame / 2 s  -> dataset/raw
python tools/extract_frames.py b
python tools/extract_frames.py a clips      # 9-frame clips  -> dataset/clips (for future temporal models)
python tools/extract_frames.py b clips
python tools/classify_net.py                # per-frame net score -> dataset/net_scores.csv
python tools/tile_scores.py                 # per-tile net score
python tools/clean_tiles.py                 # net-free tiles -> dataset/clean_tiles.csv
python tools/harvest_alpha.py               # real net alpha + colour maps -> dataset/alpha_bank.npy, fg_bank.npy
python tools/far_tiles.py                   # tiles above the rope, incl. far-side net -> dataset/far_candidates.csv
python tools/build_tiles2.py                # combined training tile list
python -m netfilter.train 40000 net_v5      # trains, saves ckpt/net_v5.pt (EMA weights)
NF_CROP=480 NF_BS=8 NF_ROPE_W=14 NF_PREAL=0.75 NF_SMIN=0.45 NF_LR=3e-4 python -m netfilter.train 25000 net_v6 ckpt/net_v5.pt   # fine-tune
```

Run these from the repository root with the virtual environment active. `netfilter/train.py` writes a before/after image of a few real crops to `samples/train/` every 1,000 steps, which is the best way to judge progress. The `dataset/` folder is large and is excluded from git.

## Repository layout

| Path | Purpose |
| --- | --- |
| `app/` | C++/CUDA live filter (`main.cu`), NDI test tool (`ndi_test.cpp`), CMake build |
| `netfilter/` | Model, synthetic net renderer, training and export scripts |
| `tools/` | Dataset extraction, clean-tile selection, real net harvesting |
| `baseline.py` | Simple non-learned baseline (blackhat detection + OpenCV inpainting) |

## Current status

Measured on an RTX 4090 Laptop GPU (Ryzen 9 7945HX), with `net_v6`:

| | Model only (TensorRT) | Whole app, GPU + copies |
| --- | --- | --- |
| 1080p | 5.7 ms | 6-8 ms per frame |
| 720p | 2.2 ms | 5.5 ms per frame |

**Working**
- The full live path runs at 1080p60 and at 720p60, with the filter using about 8 ms per frame or less. That leaves headroom for a slower GPU.
- The thin mesh is removed cleanly on real footage, with only a faint residual grid. Players and sticks look intact in the samples, and ceiling, glass and far-side structures are left alone.
- Late frames can be dropped, passed through, or never skipped (`--late`).

**Not yet working**
- **The top rope.** It is mostly removed in the common static view, but dashed fragments remain in wide, diagonal shots. Real examples of diagonal ropes are still scarce in the training set.
- **Ice detail under the rope.** Markings under the net, such as a faceoff dot, come out slightly smoothed.
- **Loopback frame rate.** In single-laptop loopback tests, ffmpeg, the NDI sender, the filter and two NDI streams all ran 1080p60 on one machine. The input rate varied from 43 to 60 fps depending on the clip. The filter itself stayed near 8 ms per frame in every run, so this looks like a limit of the test chain. It hasn't been tested inside vMix on the target studio PC.
- **Single frame only.** The model doesn't use neighbouring frames yet, so it can't use the net's movement across the scene as the camera pans.

**Planned**
1. Add many more rope examples: more real ropes, especially diagonal ones, and more realistic procedural ropes.
2. Add a temporal version that takes the previous frame as input.
3. Test inside vMix on the RTX A5000 studio PC and tune from there.

## Limitations

- A trained model is specific to the camera, venue and net it was trained on. Expect to retrain for a new rink.
- Where the net completely hides something, such as a puck behind the rope, the model has to guess what is there. Treat the output as a cosmetic improvement, not an accurate record of the play.
- The NDI path adds about one to three frames of latency, plus the processing time above.
- UYVY colour conversion assumes BT.709 limited range.

## Licence

MIT. See [LICENSE](LICENSE). NDI and TensorRT are subject to their own licences and are not redistributed here.
