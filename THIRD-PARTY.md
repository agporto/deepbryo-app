# Third-party components

DeepBryo desktop builds on the following work.

| Component | Use | Licence |
| --- | --- | --- |
| [mmdetection](https://github.com/open-mmlab/mmdetection) 2.11 and [mmcv](https://github.com/open-mmlab/mmcv) 1.4 | `crates/core/src/detect.rs` re-implements their Mask R-CNN post-processing (anchors, box decoding, NMS, RoIAlign, mask pasting); `tools/export_onnx.py` re-implements the FPN, RPN and RoI head layers | Apache-2.0 |
| [Swin Transformer](https://github.com/microsoft/Swin-Transformer) | backbone re-implemented in `tools/export_onnx.py` | MIT |
| [OpenCV](https://opencv.org) | `crates/core/src/geometry.rs` and `imgproc.rs` are ports of its contour, moment, convex hull, minimum-area rectangle, colour conversion, histogram equalisation and resize routines | Apache-2.0 |
| [ONNX Runtime](https://onnxruntime.ai) | runs the network; shipped as a shared library in the bundles | MIT |
| [DirectML](https://github.com/microsoft/DirectML) | shipped in the Windows bundle | MIT |
| [XGBoost](https://xgboost.ai) | the automated filter is an XGBoost model, evaluated by `crates/core/src/autofilter.rs` | Apache-2.0 |
| [Slint](https://slint.dev) | user interface | Slint Royalty-free Desktop, Mobile, and Web Applications License v2.0 (attribution in the About box) |
| [IBM Plex](https://github.com/IBM/plex) Sans and Mono | interface typefaces, embedded in the application (`assets/fonts`) | SIL Open Font License 1.1 |
| Rust crates (`ort`, `image`, `rayon`, `serde`, `clap`, `rfd`, …) | see `Cargo.lock` | MIT and/or Apache-2.0 |
