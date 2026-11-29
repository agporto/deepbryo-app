# How this port was checked against the original

The goal of the port is that an image gives the same detections and the same
CSV as the Python application. Each stage was compared with the code it
replaces. The reference values in `crates/core/tests/fixtures/` were produced
by the scripts in `tools/` with the library versions of the original
environment (PyTorch 1.10, mmcv-full 1.4.0, the repository's own mmdetection
2.11, OpenCV 4.6, pycocotools, XGBoost 1.5.2, pandas).

The trained weights were not available while the port was written. Wherever
the network itself is involved, a **random-weight checkpoint with exactly the
layout of `deepbryo_tiny.pth`** was used (`tools/dev/make_random_checkpoint.py`).
That tests the arithmetic of the whole pipeline; it says nothing about how
well the trained model works, which is unchanged by the port.

## What runs in `cargo test`

| Test | Compared with | Result |
| --- | --- | --- |
| `geometry` | OpenCV `findContours`, `contourArea`, `arcLength`, `moments`, `convexHull`, `minAreaRect`, `HuMoments` as called by `mask_stats()`; pycocotools `toBbox`. 90 synthetic shapes, each also shifted to large coordinates, and 300 masks predicted by the network | area, perimeter, solidity, circularity, centre: identical; rectangle sides and angle: identical to one unit in the last place of single precision; Hu moments to 7 significant digits |
| `preprocess` | `cv2.cvtColor` + `equalizeHist` as in `app.py`; `cv2.resize` as used by `mmcv.imrescale` | resize: bit-identical; equalisation: identical except for OpenCV's CPU-dependent rounding of the last pixels of each row (off by one level) |
| `autofilter` | `XGBClassifier.predict_proba` of the app's pickled model on 400 feature vectors | differences below 2e-6 |
| `table` | the app's own `summarize()` (taken from `app.py` at run time) followed by pandas `to_csv()` | byte-identical CSV in pixels and in mm |
| unit tests in `detect` | anchor generator, `delta2bbox` docstring example, NMS, RoI level mapping | pass |

## End-to-end comparison with mmdetection

`tests/reference.rs` runs the complete Rust pipeline (ONNX graphs, proposals,
NMS, RoIAlign, box and mask heads, mask pasting) and compares it with
`inference_detector()` of the original code for the same checkpoint. On three
images of different size and orientation, starting from the same equalised
pixels:

* 1499 of 1500 detections reproduced (the remaining one is a tie within
  floating-point noise of a top-500 cut),
* boxes within 0.0011 px, scores within 2e-5,
* 37 of 1.56 million mask pixels different.

The same test passes with ONNX Runtime 1.23.2, 1.24.4 and 1.32.0.

`tools/dev/run_original_cli.py` runs the unmodified `app-cli.py` on the CPU and
`tools/dev/compare_csv.py` compares its CSV files with `deepbryo-cli`'s. For
three option sets (defaults; one class with border padding, automated filter
and scale; automated filter with a high threshold) every image gave the same
number of rows; 1,173 of 1,179 rows agreed to within 0.02 %, and the other 6
differ by one or two mask pixels at the 0.5 threshold.

Random weights make the network far more sensitive to its input than a trained
model is, so with them the one-level differences of the equalisation step
(previous table) are enough to change some detections. The comparisons above
therefore start from OpenCV's equalised image (`deepbryo-cli --pre-equalized`).

## Verification with the trained weights

The original trained checkpoint (`deepbryo-tiny.pth`, SHA-256
`f6c47086e4f87ab7fdb2bbf66607dbdb0470f69bef76852c51eebc906beb9a0c`) was
exported with `tools/export_onnx.py` (`strict=True` weight loading succeeded
with all keys matching) and verified against PyTorch with ONNX Runtime:

* `backbone.onnx`: max relative difference `3.32e-06`
* `bbox_head.onnx`: max relative difference `1.73e-07`
* `mask_head.onnx`: max relative difference `6.85e-07`

`tests/smoke.rs` and `deepbryo-cli` (including the automated filter and mask
overlays) were run end-to-end with the exported model on ONNX Runtime 1.32.0
on CPU, confirming both segmentation quality and the default class ordering
(`autozooid, orifice, avicularium, spiramen, ovicell, ascopore, opesia`).

To also run a direct mmdetection comparison in the original Python environment:

```
# reference detections from the original code
PYTHONPATH=/path/to/DeepBryo python tools/dev/make_mmdet_reference.py \
    /path/to/DeepBryo inference/deepbryo-tiny.pth ref/reference.json image1.jpg image2.jpg
```

Then, with the exported model:

```
uv run tools/export_onnx.py inference/deepbryo-tiny.pth
DEEPBRYO_ORT_DYLIB=dist/ort/libonnxruntime.so \
DEEPBRYO_TEST_MODEL_DIR=models/deepbryo-tiny \
DEEPBRYO_TEST_REFERENCE=ref/reference.json \
cargo test --release -p deepbryo-core --test reference -- --nocapture
```

Or simply run `app-cli.py` and `deepbryo-cli` on the same folder and compare:

```
python tools/dev/compare_csv.py out_python out_rust
```

## What has not been tested

* The Windows and macOS builds beyond what the CI workflow does: build, unit
  tests, and an end-to-end run of the CLI on the CPU with a random-weight
  model.
* GPU execution (CoreML, DirectML, CUDA). The application checks that the
  provider can run the three graphs when the model is loaded and falls back to
  the CPU if it cannot, also when a later run fails.
* The window on real displays: it was exercised on Linux with the software
  renderer under a virtual display, with scripted clicks and keys (open,
  analyse, zoom, pan, select and leave out a structure, hide a kind, edge
  margin, scale tool, stepping through a folder, menu, light and dark theme).
