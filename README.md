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
                         NDI receive
                         CUDA preprocess
                         TensorRT U-Net (FP16)
                         CUDA postprocess
                         NDI send
```

1. **Model.** A small fully convolutional U-Net, `netfilter/model.py`, predicts a residual that is added to the input frame. Pixels with no net should come out unchanged.
2. **Training data.** There are no paired netted/clean frames for this camera, so they are generated:
   - Net-free tiles are cut from real match footage (`tools/tile_scores.py`, `tools/clean_tiles.py`).
   - A net layer is composited on top. Half of the layers are procedural nets (`netfilter/netsynth.py`: grid, perspective, blur, rope). The rest are real net transparency and colour maps estimated from netted frames in the footage (`tools/harvest_alpha.py`, `tools/rope.py`), then randomly rotated and scaled.
3. **Inference.** The model is exported to ONNX in FP16, built into a TensorRT engine, and run by a C++/CUDA application (`app/main.cu`) that receives and sends video over NDI.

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

Engines are specific to the GPU and TensorRT version, so build one on the machine that will run the stream.

```bash
python -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\python -m pip install numpy opencv-python-headless onnx onnxruntime

.venv\Scripts\python -m netfilter.export_onnx ckpt\net_v4.pt
"C:\Program Files\TensorRT\bin\trtexec.exe" --onnx=ckpt\net_v4.onnx --saveEngine=ckpt\net_v4.engine
```

TensorRT 11 only builds strongly typed networks, so the FP16 precision comes from the exported ONNX file. `export_onnx.py` already does this.

### 3. Run it

```bat
app\build\netfilter.exe ckpt\net_v4.engine "<input NDI source name>" NETFILTER_OUT
```

- The second argument is a substring of the NDI source name to connect to.
- The third argument is the name of the NDI output. Add it as an NDI input in vMix.
- Press `b` to toggle bypass (frames pass through unmodified) and `q` to quit.
- Only 1920x1080 BGRA/BGRX frames are processed. Anything else is passed through.

To test without a camera, `ndi_test.exe send <raw_bgra_file> <name>` loops a raw 1080p BGRA file as an NDI source, `app\preview.bat <video> [start seconds]` streams any video file as the NDI source `NETIN` (decoded by FFmpeg), and `ndi_test.exe grab <name> <out.raw> <count>` saves frames from an NDI source.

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
python -m netfilter.train 30000             # trains, saves ckpt/net_v4.pt
```

Run these from the repository root with the virtual environment active. `netfilter/train.py` writes a before/after image of a few real net crops to `samples/train/` every 1,000 steps, which is the best way to judge progress. The `dataset/` folder is large and is excluded from git.

## Repository layout

| Path | Purpose |
| --- | --- |
| `app/` | C++/CUDA live filter (`main.cu`), NDI test tool (`ndi_test.cpp`), CMake build |
| `netfilter/` | Model, synthetic net renderer, training and export scripts |
| `tools/` | Dataset extraction, clean-tile selection, real net harvesting |
| `baseline.py` | Simple non-learned baseline (blackhat detection + OpenCV inpainting) |

## Current status

**Working**
- The full live path runs: NDI in, TensorRT, NDI out, tested end to end with a looped clip from a real recording.
- The thin mesh is removed cleanly on real footage, with only a faint residual grid. Players and sticks look intact in the samples.

**Not yet working**
- **Speed and stability.** `trtexec` reports about 20 ms per 1080p frame for the model. Inside the live app the GPU time measured 8-19 ms, and end-to-end frame rate over local NDI loopback fluctuated between about 12 and 60 fps. The cause hasn't been pinned down. Suspects are the CPU cost of NDI's BGRA compression and the GPU power state on a laptop. Switching NDI to UYVY, which halves the data, and running the network at half resolution are the planned fixes.
- **The top rope.** It is only partly removed and can leave dark blotches. This is worst for diagonal and very thick ropes, because clean real examples were only found for horizontal ropes.
- **Single frame only.** The model doesn't use neighbouring frames yet, so it can't use the net's movement across the scene as the camera pans.

**Planned**
1. Use UYVY for NDI in and out, and run the network at half resolution (pixel-unshuffle stem), to reach a steady 60 fps.
2. Add many more rope examples: more real ropes with scale and rotation, and more realistic procedural ropes.
3. Add a temporal version that takes the previous frame as input.

## Limitations

- A trained model is specific to the camera, venue and net it was trained on. Expect to retrain for a new rink.
- Where the net completely hides something, such as a puck behind the rope, the model has to guess what is there. Treat the output as a cosmetic improvement, not an accurate record of the play.
- The NDI path adds about one to three frames of latency, plus the processing time above.

## Licence

MIT. See [LICENSE](LICENSE). NDI and TensorRT are subject to their own licences and are not redistributed here.
