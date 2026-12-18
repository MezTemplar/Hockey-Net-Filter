# Hockey Net Filter

Real-time removal of protective netting from live hockey camera feeds, using a small neural network running on an NVIDIA GPU. It accepts an NDI feed or a UVC HDMI capture card and sends the filtered picture to production software over NDI.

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
Camera / vMix  --NDI--------------------\
                                         > [ netfilter.exe ] --NDI--> vMix input
HDMI capture card --Media Foundation----/
                         CUDA: colour convert (+ resize for 720p)
                         TensorRT U-Net (FP16)
                         CUDA: convert back to UYVY
```

1. **Model.** A small fully convolutional U-Net (`NetRemoverV5` in `netfilter/model.py`, about 1.8 M parameters) predicts a residual that is added to the input frame. Most of the work happens at half resolution and below, which keeps it fast. Pixels with no net should come out unchanged. A fixed post-step (`Calibrated`) then (a) trims any leftover over-brightening in the repainted ice, by comparing the output with the pixels the net doesn't touch (darken-only), and (b) smooths the coarse layer of the repaint (scale 20 px and up) with an edge-preserving filter, only where the network rewrote a lot of the picture. That removes most of the cloudy mottling a dense net leaves, and because it works on the coarse layer only, thin faint lines such as faceoff circles and the sticks are untouched. Both run inside the TensorRT engine and cost about 0.2 ms. (`Calibrated` also has a full-resolution smoothing option, `gf_eps`. It is off: it flattened faint faceoff circles and made white haze.)
2. **Rope: keep or remove.** Three trained models are provided. `net_k3` (recommended) and `net_k2` remove the mesh and leave the thick top rope in place. `net_k3` was also trained on perspective nets and motion blur, so it copes better with the big, oblique, sagging nets, but it can leave a faint mottled texture in repainted ice. `net_k2` is cleaner on the ice but leaves more net in those views. The rope is the hardest part to repaint and repainting it causes visible distortion, while a clean rope line looks natural. `net_v12` removes the rope as well. It works in the static views but leaves distorted patches in wide or oblique shots. Both are built and run the same way.
3. **Near-side net only.** Only the netting in front of the camera is removed. The training data includes tiles from above the net, with ceiling beams, glass and posts, as examples that must come out unchanged. Too many of these made the model timid about the rope, so there are only a few hundred of them.
4. **Training data.** There are no paired netted/clean frames for this camera, so they are generated:
   - Net-free tiles are cut from real match footage (`tools/tile_scores.py`, `tools/clean_tiles.py`, `tools/far_tiles.py`).
   - A net layer is composited on top. Some layers are procedural nets (`netfilter/netsynth.py`: grid, perspective, blur, rope). The rest are real net transparency and colour maps estimated from netted frames in the footage (`tools/harvest_alpha.py`, `tools/rope.py`), randomly rotated, scaled and flipped.
5. **Inference.** The model is exported to ONNX in FP16, built into a TensorRT engine, and run by a C++/CUDA application (`app/main.cu`). The colour conversion, resizing and format conversion all run on the GPU.

## Requirements

- Windows 11 and an NVIDIA RTX GPU (developed on an RTX 4090 Laptop GPU)
- [CUDA Toolkit 13.5](https://developer.nvidia.com/cuda-downloads) and [TensorRT 11.5](https://developer.nvidia.com/tensorrt) (the paths in `app/CMakeLists.txt` assume `C:\Program Files\TensorRT`)
- [NDI 6 SDK](https://ndi.video/for-developers/ndi-sdk/) (`C:\Program Files\NDI\NDI 6 SDK`)
- Visual Studio 2026 Build Tools with the C++ workload (CMake and Ninja are included)
- Python 3.14 with PyTorch (CUDA 13 build) for training
- FFmpeg for frame extraction

## Quick start

### 1. Build the live filter

```powershell
cd app
.\build.ps1
```

This produces `app\build\netfilter.exe` and `app\build\ndi_test.exe` and copies the NDI and TensorRT DLLs next to them. `preview.ps1` uses `cmd.exe` for the video pipe, so it works with any PowerShell 7 version.

### 2. Build a TensorRT engine from a trained model

Engines are specific to the GPU and TensorRT version, so build them on the machine that will run the stream. The engine's size sets the processing size: a 1080 engine outputs 1080p, a 720 engine outputs 720p (the 1080p input is resized on the GPU).

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\python -m pip install numpy opencv-python-headless onnx onnxruntime

.\.venv\Scripts\python -m netfilter.export_onnx ckpt\net_k3.pt 1080 1920 v5c
.\.venv\Scripts\python -m netfilter.export_onnx ckpt\net_k3.pt 720 1280 v5c
& "C:\Program Files\TensorRT\bin\trtexec.exe" --onnx=ckpt\net_k3_1080c.onnx --saveEngine=ckpt\net_k3_1080c.engine
& "C:\Program Files\TensorRT\bin\trtexec.exe" --onnx=ckpt\net_k3_720c.onnx --saveEngine=ckpt\net_k3_720c.engine
```

TensorRT 11 only builds strongly typed networks, so the FP16 precision comes from the exported ONNX file. `export_onnx.py` already does this. The last argument selects the model: `v5c` is the current model with the brightness calibration, `v5` is the same without it, and `v4` is for the older `net_v4.pt`.

### 3. Run it

```powershell
.\app\build\netfilter.exe ckpt\net_k3_1080c.engine "<input source name>" NETFILTER_OUT [--source ndi|hdmi] [--split] [--no-audio] [--late drop|pass|none] [--keep-top <rows>]
```

- NDI is the default source. Use `--source hdmi` to capture from a UVC device through Windows Media Foundation; the second argument then matches a case-insensitive substring of its friendly name.
- NDI audio is forwarded to the output by default; `--no-audio` disables it. HDMI/UVC capture audio is not forwarded.
- For the ezcap GAMEDOCK ULTRA, list its available modes with `.\app\build\netfilter.exe --list-hdmi`, then run:

  ```powershell
  .\app\build\netfilter.exe ckpt\net_k3_1080c.engine "ezcap" NETFILTER_OUT --source hdmi
  ```

- `--hdmi-mode 1920x1080@60` optionally selects a native width, height and frame rate; the requested rate must match within about 1%. If no native mode matches, the app prints the available modes.
- Run `--list-hdmi` with the HDMI source connected. Capture cards often advertise their 1080p modes only when a signal is present.
- HDMI capture can be NV12, YUY2 or MJPG and is converted to NDI UYVY. Lower-than-engine-size capture is resized up on the GPU. BT.709 limited range is assumed for YUV-to-RGB conversion; if the device only offers 720p30, the output will be 30 fps.
- The third argument is the name of the NDI output. Add it as an NDI input in vMix.
- Press `b` to toggle bypass (frames pass through unmodified) and `q` to quit.
- `--split` starts a full-resolution wipe of the same picture: the left half is original, the right half is filtered, with a thin blue centre line and bottom captions. Press `s` to toggle it while running. This is for live demos and checking the filter; use the unsplit vMix output for actual streaming.
- Input can be UYVY or BGRA/BGRX at any size. Use the 720 engine to get a 720p60 output as a fallback.
- `--late` controls what happens when a frame takes longer than the frame interval:
  - `drop` (default) discards the next input frame.
  - `pass` sends the next frame unprocessed.
  - `none` never skips.
- `--keep-top N` copies the top N rows of the frame through unfiltered. Use `--keep-top 60` to keep the preview timestamp crisp.
- The console shows the output and input frame rates, GPU time, total time per frame, and counts of skipped and dropped frames.

### Previewing a recording

```powershell
.\app\preview.ps1 "C:\path\to\recording.avi" 300 -Timestamp
```

This streams the recording as the NDI source `NETIN`. The start time in seconds (here 300) and `-Timestamp` are both optional. With `-Timestamp`, a small yellow counter in the top centre of every frame shows the recording's file name and the position as `HH:MM:SS:FF`, where FF is the frame within the second. If the recording has audio, `preview.ps1` also sends it as NDI audio on `NETIN`; use `-NoAudio` to disable it. Run `netfilter.exe` against `NETIN` with `--keep-top 60`, then open NDI Studio Monitor and pick `NETOUT` for the filtered feed and `NETIN` for the original. Both show the same counter, so you can quote exact moments when reporting issues. The audio is forwarded to the netfilter output (`NETOUT`/`NETFILTER_OUT`) as well.

Other test tools: `ndi_test.exe send <raw_bgra_file> <name>` loops a raw 1080p BGRA file as an NDI source, and `ndi_test.exe grab <name> <out.raw> <count>` saves frames from an NDI source. `ndi_test.exe pipe <ndi name> [fps] [uyvy] --audio <pipe name>` sends raw interleaved f32le audio from the named pipe as NDI audio (default 48000 Hz, 2 channels).

## Training your own model

The model is trained on your own footage. The scripts expect two source recordings; the paths are set at the top of `tools/extract_frames.py`.

```powershell
python tools/extract_frames.py a            # 1 frame / 2 s  -> dataset/raw
python tools/extract_frames.py b
python tools/extract_frames.py a clips      # 9-frame clips  -> dataset/clips (for future temporal models)
python tools/extract_frames.py b clips
python tools/classify_net.py                # per-frame net score -> dataset/net_scores.csv
python tools/tile_scores.py                 # per-tile net score
python tools/clean_tiles.py                 # net-free tiles -> dataset/clean_tiles.csv
python tools/harvest_alpha.py               # real net alpha + colour maps -> dataset/alpha_bank.npy, fg_bank.npy
$env:NF_ROPE_ONLY = 1; python tools/harvest_alpha.py; Remove-Item Env:NF_ROPE_ONLY   # rope-containing real nets -> dataset/alpha_bank_rope.npy, fg_bank_rope.npy
python tools/far_tiles.py                   # tiles above the rope -> dataset/far_candidates.csv
# dataset/clean_tiles5.csv = clean_tiles.csv plus 1,200 random far_candidates rows

# from scratch
$env:NF_BANK = 'rope'; $env:NF_TILES = 'dataset/clean_tiles.csv'; $env:NF_LR = 6e-4
python -m netfilter.train 40000 net_v11

# fine-tune, with numbered snapshots in ckpt/snap/ (this is net_v12, which removes the rope)
$env:NF_SNAP = 1; $env:NF_TILES = 'dataset/clean_tiles5.csv'; $env:NF_LR = 1.5e-4
python -m netfilter.train 10000 net_v12 ckpt/net_v11_mid.pt
Remove-Item Env:NF_BANK, Env:NF_TILES, Env:NF_LR, Env:NF_SNAP

# keep-rope models: continue from net_v12 and remove only the mesh
$env:NF_KEEP_ROPE = 1; $env:NF_SNAP = 1; $env:NF_BANK = 'rope,'; $env:NF_TILES = 'dataset/clean_tiles5.csv'; $env:NF_LR = 3e-4
python -m netfilter.train 15000 net_k1 ckpt/net_v12.pt   # I used the step-12000 snapshot from ckpt/snap/ as ckpt/net_k1.pt
$env:NF_MESH_W = 14; $env:NF_SMIN = 0.3; $env:NF_PREAL = 0.5; $env:NF_LR = 2e-4
python -m netfilter.train 15000 net_k2 ckpt/net_k1.pt

# net_k3: add perspective nets and motion blur (I used the step-6000 snapshot; later steps fit my synthetic nets better but the real frames worse)
$env:NF_P3D = 0.6; $env:NF_PMB = 0.3; $env:NF_MESH_W = 10; $env:NF_PREAL = 0.35; $env:NF_SMIN = 0.3; $env:NF_LR = 3e-4
python -m netfilter.train 25000 net_k3 ckpt/net_k2.pt
Remove-Item Env:NF_KEEP_ROPE, Env:NF_SNAP, Env:NF_BANK, Env:NF_TILES, Env:NF_LR, Env:NF_MESH_W, Env:NF_SMIN, Env:NF_PREAL, Env:NF_P3D, Env:NF_PMB
```

Run these in PowerShell from the repository root, with the virtual environment active (`.\.venv\Scripts\Activate.ps1`). `netfilter/train.py` writes a before/after image of a few real crops to `samples/train/` every 1,000 steps, and keeps a numbered copy of the weights in `ckpt/snap/` when `NF_SNAP=1`. Intermediate checkpoints differ a lot, so judge them with `tools/validate.py` (below) and pick the best one, not just the last. The `dataset/` folder is large and is excluded from git.

### Checking a model

```powershell
python tools/validate.py ckpt/net_k3.pt v5 cal
python tools/validate_all.py ckpt/net_k3.pt cal
```

This runs the model on three reported problem moments (`samples/report1/`, ignored by git, extracted from the first recording at 00:06:48:53 and 00:09:18:43) and prints three numbers: how much the net-free parts of the frame changed (collateral, should be under about 1), how much brighter the repainted ice is than the pixels the net never touched (bias, should be within about 1), how much thin-line mesh energy is left under the rope, and how many dark rope pixels are left. For a keep-rope model like `net_k2` the rope count is expected to stay high and the mesh number is the one that matters. `net_k2` gives collateral 0.6-0.8, bias +1.2, and about 7% of the mesh energy left in the static view. `tools/validate_all.py` scores a model on every reported frame at once (`samples/report1/r1` to `r20`): the fraction of thin-line net energy left in the lower 70% of the frame, the change in the top quarter, "sticks kept" on a frame with two sticks in open ice, and "cloudiness", the mid-frequency brightness variation in repainted ice (the coarse smoothing step above lowers it). With the twenty frames reported so far, `net_k3` leaves 0.42 of the net detail, collateral is 0.85, 100% of the sticks in the stick test frame are kept, and cloudiness is 5.1 (6.1 without the coarse smoothing). `net_v12` leaves under 0.5% of the rope pixels.

### Tried and rejected: training on real thin strands

In pans, motion blur smears the vertical net lines away and leaves the sharp horizontal strands, which the network treats as hockey-stick-like lines and mostly keeps. `tools/harvest_strands.py` finds long thin dark lines in dense groups in real netted frames, fills them in with OpenCV inpainting, and saves the result as a repair target (`NF_STRAND_W` in `netfilter/train.py` trains on it). It does remove more of the strands, but a hockey stick is also a thin dark line, and the model learned to repaint sticks, including in open ice. With extra identity tiles of sticks and ceiling, the stick-safe snapshots barely beat `net_k3`, and later ones lose the sticks. That model is not used. `tools/validate_all.py` now reports "sticks kept" on a frame with two sticks in open ice (`net_k3`: 1.00), so any future change that repaints sticks shows up immediately.

## Repository layout

| Path | Purpose |
| --- | --- |
| `app/` | C++/CUDA live filter (`main.cu`), NDI test tool (`ndi_test.cpp`), CMake build |
| `netfilter/` | Model, synthetic net renderer, training and export scripts |
| `tools/` | Dataset extraction, clean-tile selection, real net harvesting |
| `baseline.py` | Simple non-learned baseline (blackhat detection + OpenCV inpainting) |

## Current status

Measured on an RTX 4090 Laptop GPU (Ryzen 9 7945HX), with the `net_v12`, `net_k2` and `net_k3` models (the same size, so the same speed). These are best-case numbers with the GPU not shared with other applications. When other programs were using the GPU, mean times were twice as long:

| | Model + calibration (TensorRT, GPU idle otherwise) |
| --- | --- |
| 1080p | 4.7 ms |
| 720p | 2.0 ms |

**Working**
- The full live path runs at 1080p and 720p. Both engines are well inside the 16.7 ms budget for 60 fps when the GPU is running at full clocks.
- With `net_k2`, the mesh is removed and the rope is left as a clean dark line, with no repainting distortion. With `net_v12`, the thin mesh and the top rope are removed in the common static view and in the first two moments reported. Over 40 consecutive frames, under 1.5% of the rope pixels were left. Players, sticks, ceiling, scoreboard and glass are left alone.
- The repainted ice matches the brightness of the pixels the net never touched, to within about 1 level.
- Late frames can be dropped, passed through, or never skipped (`--late`).

**Not yet working**
- **Goal nets.** When the camera zooms in on a goal (00:04:06:07), `net_k3` fades the goal's own mesh, because it looks like the near-side net. The training data has too few goals to teach otherwise.
- **Far ends of the net.** The distant, fine-meshed end of a net, for example the top-left corner at 00:01:13:02 and the upper right at 00:01:39:30, is only partly removed (also 00:02:47:56, 00:03:43:15 and 00:04:23:24), and some net remains at the bottom edge during pans (00:02:24:21). Where a dense, far net is removed, the ice can still look slightly grey and mottled. Things I tried that did not help on real frames: a loss on 5-25 px brightness variation with finer training nets (smoother, but more net left), and running the model twice (10% less net for twice the GPU time).
- **Big oblique nets.** In the frames reported at 00:00:52:51, 00:01:25:41, 00:01:36:26 and 00:01:55:36, `net_k3` removes most of the near net, but some mesh remains under the rope and in the distant part of the net, and repainted ice can look mottled. In the motion-blurred pans (00:01:08:58, 00:01:22:19, 00:01:55:21, 00:02:01:12, 00:02:40:07) the horizontal strands stay sharp and most remain with `net_k3`. Removing them with a model that also keeps sticks is the open problem. Extra synthetic training made the real frames worse after about 6,000 steps, so the next gain needs real examples, not more rendered ones.
- **Mesh near the rope in oblique or sagging nets.** In the frame at 00:01:35:25 the strip of mesh within about 100 px under the rope is only partly removed. Lines there are curved and doubled by their shadows on the ice, which the training nets don't imitate well.
- **Wide diagonal shots.** Some rope remains, and a thin vertical support cord in the net is sometimes left behind.
- **Ice detail under the net.** Markings such as faceoff dots come out slightly smoothed.
- **Frame rate in practice.** The model is fast, but live frame rates on the development laptop varied a lot. In the Windows Balanced power plan the GPU runs at low clocks (500-1000 MHz) between frames, and the filter took 11-16 ms per frame instead of 6 ms. NDI Studio Monitor windows attached to the streams also take CPU from the NDI encode and decode. I tried filling idle GPU time to hold the clocks up, but it didn't help and I removed it. A high-performance power plan (for example "Turbo") is the fix to try first. It hasn't been tested inside vMix on the target RTX A5000 studio PC.
- **One unexplained frame.** A single live capture showed the rope still present, but I couldn't reproduce it. The engine output matched the PyTorch model to within 0.4 levels on the same input.
- **Single frame only.** The model doesn't use neighbouring frames yet, so it can't use the net's movement across the scene as the camera pans.

**Planned**
1. Add more real examples of wide, diagonal ropes and vertical cords.
2. Add a temporal version that takes the previous frame as input.
3. Test inside vMix on the RTX A5000 studio PC and tune from there.

## Limitations

- A trained model is specific to the camera, venue and net it was trained on. Expect to retrain for a new rink.
- Where the net completely hides something, such as a puck behind the rope, the model has to guess what is there. Treat the output as a cosmetic improvement, not an accurate record of the play.
- The NDI path adds about one to three frames of latency, plus the processing time above.
- UYVY colour conversion assumes BT.709 limited range.

## Licence

MIT. See [LICENSE](LICENSE). NDI and TensorRT are subject to their own licences and are not redistributed here.
