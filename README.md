<p align="center">
<img src="assets/logo.png" alt="DeepBryo logo" width="200" height="200">
</p>

# DeepBryo desktop

AI-assisted segmentation and morphometric characterisation of cheilostome
bryozoans, as a native application for **Windows, macOS and Linux**.

This is a reimplementation of [DeepBryo](https://github.com/agporto/DeepBryo)
(Python, Streamlit, mmdetection, CUDA) in Rust with a [Slint](https://slint.dev)
interface. It needs no Python, no CUDA and no server: the Swin Mask R-CNN runs
through [ONNX Runtime](https://onnxruntime.ai) on the CPU of any machine, and
on the GPU where one is available.

It contains

* **`deepbryo`**, the desktop application, with the controls of the web app:
  class selection, confidence threshold, border filter, automated filtering,
  two-point scale tool, measurement table and CSV export;
* **`deepbryo-cli`**, the batch tool, a drop-in replacement for `app-cli.py`;
* **`tools/export_onnx.py`**, which converts a DeepBryo checkpoint (`.pth`)
  into the model files the application loads.

## Status

The detection pipeline, the measurements, the automated filter and the CSV
output are tested against the original code (see
[docs/VERIFICATION.md](docs/VERIFICATION.md)). Two things could not be checked
when this port was written and need a first run on your side:

1. **The trained weights.** The port was developed without `deepbryo_tiny.pth`
   (random weights with the same layout were used instead). Convert your
   checkpoint as described under [The model](#the-model) and compare a few
   images with the Python app.
2. **GPU acceleration and the Windows and macOS builds.** They were written
   on Linux and are built and smoke-tested by the GitHub workflows in this
   repository, not by hand. The CPU path is the tested one; if the GPU path
   misbehaves, choose *Run on: CPU only* in the app.

## Install

Download the bundle for your system from the
[releases page](../../releases), unpack it and start DeepBryo. (The bundles are
built by the *Release* workflow when a tag such as `v0.1.0` is pushed.)

| System | File | Notes |
| --- | --- | --- |
| Windows 10/11 (64-bit) | `DeepBryo-…-windows-x64.zip` | Run `deepbryo.exe`. Uses DirectML on any DirectX 12 GPU. |
| macOS 13 or newer | `DeepBryo-…-macos-universal.zip` | Apple Silicon and Intel. The app is not notarised: the first time, right-click it and choose *Open*. Uses CoreML. |
| Linux (x86-64) | `DeepBryo-…-linux-x64.tar.gz` | Run `./deepbryo`. CPU only. |
| Linux with an NVIDIA GPU | `DeepBryo-…-linux-x64-cuda.tar.gz` | Needs the CUDA 13 runtime libraries and cuDNN installed (see ONNX Runtime's [CUDA requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)); otherwise it runs on the CPU. |

If a bundle was built without the model, the application asks for the model
folder when it starts (see [The model](#the-model)).

## Using the application

Open an image (JPG, PNG, TIF or BMP). The image is histogram-equalised and
analysed, and the detected structures are drawn over it.

| Control | What it does |
| --- | --- |
| Object class | Show all structures or one class (autozooid, orifice, avicularium, spiramen, ovicell, ascopore, opesia). |
| Show labels / bounding boxes / structure IDs | What is drawn on top of the masks. |
| Confidence threshold | Hide detections the model is less sure about. |
| Distance from image border | Drop objects closer than the given number of pixels to the left, top, right or bottom edge. |
| Automated filtering, Strictness | The app's shape-based filter that removes occluded or malformed objects. |
| Remove objects from the output by ID | Type IDs, or click objects in the image, to leave them out of the table and the CSV. They turn grey. |
| Set image scale using two points | Click the two ends of the scale bar and enter its length in μm. The table then reports mm and mm². |
| Save CSV… | Writes the table in the same layout as the Python app. |
| Run on | *Auto* uses the GPU when ONNX Runtime can; *CPU only* never does. |

Scroll to zoom, drag to move the image, *Fit* to see all of it.

## Batch processing

```
deepbryo-cli -i INPUT_DIR -o OUT_DIR [options]

  -c, --class <CLASS>          all (default) or one class name
  -p, --padding <L> <T> <R> <B>  minimum distance from the image border, pixels
  -t, --confidence <VALUE>     confidence threshold (default 0.5)
  -a, --autofilter             enable the automated filter
  -s, --strictness <VALUE>     strictness of the automated filter (default 0.5)
      --scale <VALUE>          pixels per μm; results are then in mm (also: -sc)
      --model-dir <DIR>        model folder (default: the bundled one)
      --device <auto|cpu>      where to run the network (default auto)
      --overlay-dir <DIR>      also save each image with its masks drawn
      --overwrite              redo images whose CSV already exists
```

One `<image name>.csv` is written per image. Images whose CSV exists are
skipped, as in `app-cli.py`.

## The model

The weights are not part of this repository. Convert your checkpoint once:

```
uv run tools/export_onnx.py path/to/deepbryo_tiny.pth --zip
```

([uv](https://docs.astral.sh/uv/) installs what the script needs; or use any
Python ≥ 3.10 with `torch`, `onnx`, `onnxruntime` and `numpy`. No mmdetection,
mmcv or GPU is required.) The script

* rebuilds the network layers in plain PyTorch and loads the checkpoint
  strictly, so a checkpoint with a different layout is rejected instead of
  being converted wrongly;
* writes `models/deepbryo-tiny/` with `backbone.onnx`, `bbox_head.onnx`,
  `mask_head.onnx` and `model.json` (about 190 MB);
* compares the ONNX output with PyTorch;
* with `--zip`, also writes `models/deepbryo-tiny-onnx.zip`.

The application looks for a folder containing `model.json` in this order:
`DEEPBRYO_MODEL_DIR`, the folder chosen in the app earlier, `models/` next to
the executable (`Contents/Resources/models` in the macOS app), `models/` in the
working directory, and the per-user data folder
(`%APPDATA%\DeepBryo\models`, `~/Library/Application Support/DeepBryo/models`,
`~/.local/share/DeepBryo/models`).

To have the release workflow put the model into the bundles, attach the zip to
a release tagged `model-v1`:

```
gh release create model-v1 models/deepbryo-tiny-onnx.zip --title "DeepBryo model"
```

**Class names.** The checkpoint only stores class numbers. This port names
them like the Python app does (`autozooid, orifice, avicularium, spiramen,
ovicell, ascopore, opesia`). The repository's
`configs/swin/mask_config_serve_tiny.py` lists them in a different
(alphabetical) order; if that is the order your model was trained with, pass
`--classes` to the export script.

## Building from source

Rust 1.95 or newer. On Linux also install
`libfontconfig1-dev libxkbcommon-dev libwayland-dev libegl1-mesa-dev`.

```
cargo build --release
python packaging/fetch_onnxruntime.py --target linux-x64 --out dist/ort      # or windows-x64, macos-universal, …
python packaging/package.py --ort-dir dist/ort --model-dir models/deepbryo-tiny --name linux-x64
```

`package.py` writes the bundle to `dist/`. To run without packaging, point the
programs at the library and the model:

```
DEEPBRYO_ORT_DYLIB=dist/ort/libonnxruntime.so DEEPBRYO_MODEL_DIR=models/deepbryo-tiny target/release/deepbryo
```

ONNX Runtime 1.23 or newer is required. `cargo test -p deepbryo-core` runs the
tests against the stored OpenCV, XGBoost and pandas reference values.

Layout: `crates/core` (pipeline library), `crates/app` (Slint GUI),
`crates/cli` (batch tool), `tools/` (model conversion and the scripts that
produced the reference values), `packaging/` (bundles).

## Differences from the Python application

* Runs on the CPU and on macOS; the Python app needs an NVIDIA GPU.
* Masks are computed only for the detections that pass the current filters,
  and again when a filter is relaxed. The results are the same; it is faster.
* A mask without a measurable outline (empty, a single pixel, a one-pixel
  line) is skipped in the table and removed by the automated filter. The
  Python app stops with an error on such a mask.
* Objects removed by ID stay removed when a filter changes and the IDs shift;
  in the Python app the typed IDs then point at different objects.
* Every kept object is drawn. mmdetection's `show_result` silently hides
  objects with a score of 0.3 or less even when the threshold is lower.
* Class colours are fixed (colour-blind-safe palette) instead of random.
* The table is shown by default; a third click with the scale tool starts a
  new measurement.
* `deepbryo-cli` names the CSV after the full file stem (`image.jpeg` →
  `image.csv`; `app-cli.py` cuts the last four characters) and skips files
  that are not images.
* Histogram equalisation: OpenCV rounds the last few pixels of each image row
  differently from the rest, depending on the CPU. This port treats all pixels
  alike, so a small share of values differs by one grey level.
* Very large images are shown at up to 4096 px on the longer side
  (`DEEPBRYO_MAX_DISPLAY` changes that); the analysis always uses the full
  image.

## Citing DeepBryo

```bibtex
@article{DiMartino_DeepBryo,
  author  = {Di Martino, Emanuela and Berning, Bjorn and Gordon, Dennis P. and Kuklinski, Piotr and Liow, Lee Hsiang and Ramsfjell, Mali H. and Ribeiro, Henrique L. and Smith, Abigail M. and Taylor, Paul D. and Voje, Kjetil L. and Waeschenbach, Andrea and Porto, Arthur},
  title   = {DeepBryo: a web app for AI-assisted morphometric characterization of cheilostome bryozoans},
  year    = {2022},
  doi     = {10.1101/2022.11.17.516938},
  journal = {bioRxiv}
}
```

## Licence

DeepBryo is distributed under the terms in [LICENSE](LICENSE). Third-party
components are listed in [THIRD-PARTY.md](THIRD-PARTY.md). The interface is
made with Slint under its royalty-free desktop licence; the attribution it
requires is shown in the *About* box.
