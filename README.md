<p align="center">
  <img src="assets/logo.png" alt="DeepBryo logo" width="160" height="160">
</p>

<h1 align="center">DeepBryo</h1>

<p align="center">
  <strong>AI-assisted segmentation and morphometric characterisation of cheilostome bryozoans</strong><br>
  Native desktop application &amp; batch CLI for <strong>Windows, macOS, and Linux</strong> — no Python, no CUDA, and no server required.
</p>

<p align="center">
  <a href="#install">Install</a> &bull;
  <a href="#walkthrough">Walkthrough</a> &bull;
  <a href="#controls--shortcuts">Controls &amp; Shortcuts</a> &bull;
  <a href="#batch-processing">Batch CLI</a> &bull;
  <a href="#the-model">The Model</a> &bull;
  <a href="#building-from-source">Build</a> &bull;
  <a href="#citing-deepbryo">Cite</a>
</p>

---

<p align="center">
  <img src="docs/screenshots/main-dark.png" alt="DeepBryo desktop interface showing a segmented bryozoan SEM micrograph with structure summaries, confidence histogram, and scale bar" width="100%">
</p>

DeepBryo desktop is a native Rust + [Slint](https://slint.dev) reimplementation of [DeepBryo](https://github.com/agporto/DeepBryo) (Python, Streamlit, mmdetection). It runs the trained Swin-T Mask R-CNN directly through [ONNX Runtime](https://onnxruntime.ai) on the CPU of any machine, and accelerates on the GPU (CoreML, DirectML, or CUDA) where available.

### Highlights

* **Zero setup:** Download the bundle for your OS and open a micrograph (`JPG`, `PNG`, `TIF`, or `BMP`).
* **7 bryozoan structures:** Segments *autozooid*, *orifice*, *avicularium*, *spiramen*, *ovicell*, *ascopore*, and *opesia* with a colour-blind-safe palette.
* **Verified numerical parity:** Detection pipeline, OpenCV-equivalent shape metrics, XGBoost automated damage filter, and CSV export are verified against the original Python app ([docs/VERIFICATION.md](docs/VERIFICATION.md)).
* **Interactive + High-throughput:** Includes both **`deepbryo`** (native GUI) and **`deepbryo-cli`** (drop-in batch replacement for `app-cli.py`).

---

## Install

Download the bundle for your system from the [**Releases page**](../../releases), unpack it, and start `deepbryo`.

| System | Archive | Acceleration &amp; Notes |
| --- | --- | --- |
| **Windows 10/11 (64-bit)** | `DeepBryo-…-windows-x64.zip` | Run `deepbryo.exe`. Uses **DirectML** on any DirectX 12 GPU (falls back to CPU). |
| **macOS 13+** | `DeepBryo-…-macos-universal.zip` | Apple Silicon &amp; Intel, uses **CoreML**. Not notarised: on first launch, right-click and choose *Open*. |
| **Linux (x86-64)** | `DeepBryo-…-linux-x64.tar.gz` | Run `./deepbryo`. CPU build. |
| **Linux (NVIDIA GPU)** | `DeepBryo-…-linux-x64-cuda.tar.gz` | Uses **CUDA** if CUDA 13 + cuDNN runtime libraries are installed ([requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)); otherwise falls back to CPU. |

> [!NOTE]
> The CPU path is the primary tested path; GPU acceleration and the Windows/macOS bundles are built and smoke-tested by GitHub Actions. If GPU acceleration misbehaves on your hardware, switch to **Processor only** in the top-right menu.

---

## Walkthrough

### 1. Micrograph-First Workspace &amp; Live Summaries

Open any micrograph and DeepBryo automatically histogram-equalises it, segments all structures, and summarises them in the side panel alongside an SEM-style data bar (filename, kept count, scale, and a dynamic scale bar that follows the zoom).

* **Structures list:** Shows count, median of the active measurement (*Area*, *Length*, *Width*, *Perimeter*, *Circularity*, or *Solidity*), and every individual structure as a tick on a shared axis. Click any class row to hide or show it.
* **Confidence histogram:** Visualises the model's score distribution; drag the threshold marker to drop lower-confidence detections in real time.

### 2. Inspecting Structures &amp; Automated Filtering

<p align="center">
  <img src="docs/screenshots/inspect-filter.png" alt="DeepBryo inspecting a selected ovicell with edge margin shading and automated damage filtering enabled" width="100%">
</p>

* **Click any structure** on the micrograph to inspect its individual morphometrics (area, length, width, perimeter, circularity, solidity, orientation, confidence) and highlight its position on the class distribution axis.
* **Exclude outliers:** Click *Leave out of the results* (or press `X` / `Delete`) to exclude a structure from the summary and CSV. Excluded structures turn grey and can be restored individually or all at once.
* **Edge margin:** Specify left, top, right, and bottom margins in pixels to exclude partial structures near the frame border — the excluded band is shaded directly over the micrograph.
* **Drop damaged structures:** Runs DeepBryo's embedded XGBoost classifier to remove occluded or malformed outlines, adjustable from lenient to strict.

### 3. Two-Point Scale Calibration, Overlays &amp; Themes

<p align="center">
  <img src="docs/screenshots/scale-light.png" alt="DeepBryo light theme with the two-point scale bar tool active and bounding box and ID overlays shown" width="100%">
</p>

* **Scale tool:** Click *Mark the scale bar*, click both ends of the micrograph's scale bar, and enter its length in `µm`. All on-screen summaries switch to `µm`/`mm`, CSV exports switch to `mm`/`mm²`, and the scale persists as you step through a folder of micrographs.
* **Display overlays:** Toggle *Fill*, *Boxes*, *Names*, and *Numbers* independently without re-running inference.
* **Light &amp; Dark themes:** Switch themes or execution device (*Automatic* vs. *Processor only*) from the top-right menu.

---

## Controls &amp; Shortcuts

| Control / Shortcut | Action |
| --- | --- |
| Scroll wheel | Zoom in / out around cursor |
| Click &amp; drag | Pan across the micrograph |
| `F` | Fit micrograph to window |
| `←` / `→` | Previous / next image in the current folder |
| `O` | Open another micrograph |
| Click structure | Inspect morphometrics in the side panel |
| `X` or `Delete` | Exclude / restore the selected structure |
| `Esc` | Deselect structure or exit scale mode |

---

## Batch Processing

`deepbryo-cli` processes whole folders of micrographs and writes one `<image stem>.csv` per image in the exact layout of `app-cli.py` (skipping images whose CSV already exists unless `--overwrite` is passed).

```bash
deepbryo-cli -i INPUT_DIR -o OUT_DIR [options]
```

| Option | Description |
| --- | --- |
| `-i, --input-dir <DIR>` | Folder containing micrographs to analyse (required) |
| `-o, --out-dir <DIR>` | Output folder for CSV measurement tables (required) |
| `-c, --class <CLASS>` | `all` (default) or one class (`autozooid`, `orifice`, `avicularium`, `spiramen`, `ovicell`, `ascopore`, `opesia`) |
| `-p, --padding <L> <T> <R> <B>` | Minimum distance from image border in pixels |
| `-t, --confidence <VALUE>` | Confidence threshold (default `0.5`) |
| `-a, --autofilter` | Enable the automated XGBoost damage filter |
| `-s, --strictness <VALUE>` | Autofilter strictness `0..1` (default `0.5`; keeps original `app-cli.py` direction) |
| `--scale, -sc <VALUE>` | Pixels per `µm`; outputs measurements in `mm` / `mm²` |
| `--overlay-dir <DIR>` | Also save each micrograph with its detected masks drawn |
| `--model-dir <DIR>` | Model folder (default: bundled model) |
| `--device <auto\|cpu>` | Execution device (default `auto`) |
| `--overwrite` | Re-process images whose CSV already exists |

---

## The Model

Release bundles built with the `model-v1` asset already include the converted `deepbryo-tiny` ONNX weights. If you run from source or train a custom checkpoint, convert any DeepBryo `.pth` checkpoint once:

```bash
uv run tools/export_onnx.py path/to/deepbryo-tiny.pth --zip
```

([uv](https://docs.astral.sh/uv/) installs the CPU Python dependencies automatically; or use any Python ≥ 3.10 with `torch`, `onnx`, `onnxruntime`, and `numpy` — no `mmdetection`, `mmcv`, or GPU needed.)

The script:
* rebuilds the Swin-T Mask R-CNN layers in plain PyTorch and loads the checkpoint with `strict=True`;
* writes `models/deepbryo-tiny/` containing `backbone.onnx`, `bbox_head.onnx`, `mask_head.onnx`, and `model.json` (~190 MB);
* verifies every ONNX graph against PyTorch using ONNX Runtime;
* with `--zip`, writes `models/deepbryo-tiny-onnx.zip`.

**Model lookup order:** `DEEPBRYO_MODEL_DIR` → folder chosen in the app → `models/` next to the executable (`Contents/Resources/models` on macOS) → `./models/` → per-user data folder (`%APPDATA%\DeepBryo\models`, `~/Library/Application Support/DeepBryo/models`, `~/.local/share/DeepBryo/models`).

**Publishing model weights for release bundles:** Run the *Publish model* GitHub Actions workflow (which downloads `deepbryo-tiny.pth`, verifies its SHA-256, exports and checks the ONNX graphs, and publishes `model-v1`), or upload manually:

```bash
gh release create model-v1 models/deepbryo-tiny-onnx.zip --title "DeepBryo model"
```

**Class names:** The checkpoint stores numeric class IDs. DeepBryo maps them in the order used by the Python app (`autozooid, orifice, avicularium, spiramen, ovicell, ascopore, opesia`), verified against `deepbryo-tiny.pth` on bryozoan micrographs. For custom models trained with a different class order, pass `--classes` to `tools/export_onnx.py`.

---

## Building from Source

Requires **Rust 1.95+** and **ONNX Runtime 1.23+**. On Linux, install the Slint GUI build libraries:

```bash
sudo apt-get install -y libfontconfig1-dev libxkbcommon-dev libxkbcommon-x11-dev \
    libwayland-dev libegl1-mesa-dev libgles2-mesa-dev
```

Build, fetch ONNX Runtime, and assemble a portable bundle:

```bash
cargo build --release
python packaging/fetch_onnxruntime.py --target linux-x64 --out dist/ort      # or windows-x64, macos-universal, ...
python packaging/package.py --ort-dir dist/ort --model-dir models/deepbryo-tiny --name linux-x64
```

To run directly from `target/release` without packaging:

```bash
DEEPBRYO_ORT_DYLIB=dist/ort/libonnxruntime.so \
DEEPBRYO_MODEL_DIR=models/deepbryo-tiny \
./target/release/deepbryo
```

Run the verification test suite against the stored OpenCV, XGBoost, and pandas fixtures:

```bash
cargo test -p deepbryo-core
```

**Workspace layout:** `crates/core` (inference & morphometrics library), `crates/app` (Slint desktop GUI), `crates/cli` (`deepbryo-cli`), `tools/` (ONNX & autofilter exporters + verification scripts), `packaging/` (cross-platform bundler).

---

<details>
<summary><strong>Differences from the original Python application</strong></summary>

* Runs natively on the CPU and on macOS; the Python app requires an NVIDIA GPU.
* Masks are computed lazily only for detections that pass the current filters (and recomputed if filters are relaxed) — identical results, faster interaction.
* Degenerate masks without a measurable outline (empty, single pixel, or 1-pixel line) are skipped in the table and dropped by the automated filter instead of raising an error.
* Structures excluded by click stay excluded even when filter changes shift object IDs.
* Every kept object is drawn (mmdetection's `show_result` silently hides objects with score ≤ 0.3 even when the threshold is lower).
* Class colours use a fixed colour-blind-safe palette (Okabe–Ito) instead of random colours.
* Multiple classes can be shown or hidden simultaneously; scale persists across images in a folder.
* **Autofilter strictness:** In the Python app a *higher* number removes *fewer* objects. The GUI slider runs *lenient → strict* left to right; `deepbryo-cli -s` keeps the original direction for script compatibility.
* `deepbryo-cli` uses the full file stem (`image.jpeg` → `image.csv`, whereas `app-cli.py` slices `[:-4]`) and skips non-image files.
* **Histogram equalisation:** OpenCV rounds the last few pixels of each row differently from the SIMD body depending on the CPU. This port treats all pixels uniformly, so a tiny fraction of pixels may differ by ±1 grey level.
* Very large micrographs are displayed at up to 4096 px on the longer side (`DEEPBRYO_MAX_DISPLAY` overrides this); analysis always runs on the full-resolution image.

</details>

---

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

DeepBryo is distributed under the terms in [LICENSE](LICENSE). Third-party components are listed in [THIRD-PARTY.md](THIRD-PARTY.md). The interface is built with Slint under its royalty-free desktop licence; the attribution it requires is shown in the *About* box.
