//! DeepBryo core: AI-assisted segmentation and morphometrics of cheilostome
//! bryozoans, as in the original Python/Streamlit application, without
//! Python.
//!
//! * [`engine`] loads the exported Swin Mask R-CNN and runs it with ONNX
//!   Runtime (GPU where available, CPU otherwise),
//! * [`detect`] holds the detection maths between the network graphs,
//! * [`geometry`] measures masks the way OpenCV does,
//! * [`autofilter`] is the app's XGBoost "automated filtering",
//! * [`pipeline`] ties it together: filters, table, CSV.

pub mod autofilter;
pub mod detect;
pub mod engine;
pub mod geometry;
pub mod imgproc;
pub mod mask;
pub mod pipeline;
pub mod render;

pub use autofilter::AutoFilter;
pub use engine::{find_model_dir, find_onnxruntime, Detections, Device, Engine, ModelMeta};
pub use mask::Mask;
pub use pipeline::{summarize, to_csv, Analysis, FilterSettings, Object, Row};
