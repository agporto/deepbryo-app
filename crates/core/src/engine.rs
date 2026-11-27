//! Loading the exported model and running it with ONNX Runtime.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use image::RgbImage;
use ort::session::Session;
use ort::value::TensorRef;
use serde::Deserialize;

use crate::detect::{self, BBox, FeatureMap, RawDetection, RcnnConfig, RpnConfig};
use crate::imgproc;
use crate::mask::Mask;

/// `model.json`, written by `tools/export_onnx.py`.
#[derive(Debug, Clone, Deserialize)]
pub struct ModelMeta {
    pub format: u32,
    pub name: String,
    pub classes: Vec<String>,
    pub preprocess: PreprocessMeta,
    pub rpn: RpnMeta,
    pub rcnn: RcnnMeta,
    #[serde(default)]
    pub source_checkpoint: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PreprocessMeta {
    pub max_long_edge: u32,
    pub max_short_edge: u32,
    pub size_divisor: u32,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

#[derive(Debug, Clone, Deserialize)]
pub struct RpnMeta {
    pub strides: Vec<u32>,
    pub anchor_scale: f32,
    pub anchor_ratios: Vec<f32>,
    pub nms_pre: usize,
    pub max_per_img: usize,
    pub nms_iou: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RcnnMeta {
    pub roi_strides: Vec<u32>,
    pub finest_scale: f32,
    pub bbox_stds: [f32; 4],
    pub score_thr: f32,
    pub nms_iou: f32,
    pub max_per_img: usize,
    pub mask_thr: f32,
}

/// Which hardware to run the networks on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Device {
    /// GPU acceleration if ONNX Runtime offers it on this machine
    /// (CoreML on macOS, DirectML on Windows, CUDA on Linux), else CPU.
    #[default]
    Auto,
    Cpu,
}

impl Device {
    pub fn as_str(&self) -> &'static str {
        match self {
            Device::Auto => "auto",
            Device::Cpu => "cpu",
        }
    }
}

impl std::str::FromStr for Device {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "auto" | "gpu" => Ok(Device::Auto),
            "cpu" => Ok(Device::Cpu),
            other => bail!("unknown device '{other}' (expected 'auto' or 'cpu')"),
        }
    }
}

const BACKBONE: &str = "backbone.onnx";
const BBOX_HEAD: &str = "bbox_head.onnx";
const MASK_HEAD: &str = "mask_head.onnx";
const ROI_BBOX: usize = 7;
const ROI_MASK: usize = 14;
const MASK_SIZE: usize = 28;

struct Sessions {
    backbone: Session,
    bbox: Session,
    mask: Session,
    /// Human readable name of the execution provider in use.
    provider: String,
    accelerated: bool,
}

/// The loaded model.
pub struct Engine {
    env: ort::environment::Environment,
    dir: PathBuf,
    meta: ModelMeta,
    sessions: Mutex<Sessions>,
}

/// Network outputs kept for one image so that masks can be computed later
/// for exactly the detections that are needed.
pub struct ImageFeatures {
    feats: Vec<FeatureMap>,
    scale_w: f32,
    scale_h: f32,
}

/// Raw result for one image: every detection the network produced
/// (score > `score_thr`, at most `max_per_img`), grouped by class.
pub struct Detections {
    pub width: u32,
    pub height: u32,
    pub items: Vec<RawDetection>,
    /// `masks[i]` belongs to `items[i]`; `None` until requested.
    pub masks: Vec<Option<Mask>>,
    pub features: Option<ImageFeatures>,
    /// Seconds spent in the detection stage.
    pub seconds: f32,
}

/// Locate the ONNX Runtime shared library shipped with the application.
///
/// Search order: `DEEPBRYO_ORT_DYLIB` / `ORT_DYLIB_PATH`, then the folder of
/// the executable and its usual companions (`lib/`, macOS `Frameworks/`).
pub fn find_onnxruntime() -> Option<PathBuf> {
    for var in ["DEEPBRYO_ORT_DYLIB", "ORT_DYLIB_PATH"] {
        if let Some(p) = std::env::var_os(var) {
            let p = PathBuf::from(p);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    let exe = std::env::current_exe().ok()?;
    let exe = exe.canonicalize().unwrap_or(exe);
    let dir = exe.parent()?;
    let mut dirs = vec![dir.to_path_buf(), dir.join("lib")];
    if let Some(up) = dir.parent() {
        dirs.push(up.join("Frameworks"));
        dirs.push(up.join("lib"));
        dirs.push(up.join("lib").join("deepbryo"));
    }
    dirs.push(std::env::current_dir().ok()?.join("lib"));
    for d in dirs {
        if let Some(p) = onnxruntime_in(&d) {
            return Some(p);
        }
    }
    None
}

fn onnxruntime_in(dir: &Path) -> Option<PathBuf> {
    let mut best: Option<PathBuf> = None;
    for entry in std::fs::read_dir(dir).ok()?.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        let lower = name.to_ascii_lowercase();
        if lower.contains("providers") {
            continue;
        }
        let is_lib = if cfg!(windows) {
            lower == "onnxruntime.dll"
        } else if cfg!(target_os = "macos") {
            lower.starts_with("libonnxruntime") && lower.ends_with(".dylib")
        } else {
            lower.starts_with("libonnxruntime") && lower.contains(".so")
        };
        if is_lib {
            let p = entry.path();
            // prefer the shortest name (the unversioned library)
            if best.as_ref().is_none_or(|b| p.as_os_str().len() < b.as_os_str().len()) {
                best = Some(p);
            }
        }
    }
    best
}

/// Find a folder containing `model.json`.
///
/// Search order: `DEEPBRYO_MODEL_DIR`, `models/` next to the executable (and
/// the macOS bundle's `Resources/models`), `models/` in the working
/// directory, then the per-user data folder.
pub fn find_model_dir() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("DEEPBRYO_MODEL_DIR") {
        let p = PathBuf::from(p);
        if let Some(d) = model_dir_in(&p) {
            return Some(d);
        }
    }
    let mut roots = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        let exe = exe.canonicalize().unwrap_or(exe);
        if let Some(dir) = exe.parent() {
            roots.push(dir.join("models"));
            if let Some(up) = dir.parent() {
                roots.push(up.join("Resources").join("models"));
                roots.push(up.join("share").join("deepbryo").join("models"));
                roots.push(up.join("models"));
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd.join("models"));
    }
    if let Some(d) = user_model_root() {
        roots.push(d);
    }
    roots.iter().find_map(|r| model_dir_in(r))
}

/// Per-user data folder of the application (`<data dir>/DeepBryo`).
pub fn user_data_dir() -> Option<PathBuf> {
    let base = if cfg!(windows) {
        std::env::var_os("APPDATA").map(PathBuf::from)
    } else if cfg!(target_os = "macos") {
        std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Library").join("Application Support"))
    } else {
        std::env::var_os("XDG_DATA_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local").join("share")))
    }?;
    Some(base.join("DeepBryo"))
}

/// Per-user folder where a model can be installed
/// (`<data dir>/DeepBryo/models`).
pub fn user_model_root() -> Option<PathBuf> {
    user_data_dir().map(|d| d.join("models"))
}

/// `dir` itself if it holds a model, else its first sub-folder that does.
pub fn model_dir_in(dir: &Path) -> Option<PathBuf> {
    if dir.join("model.json").is_file() {
        return Some(dir.to_path_buf());
    }
    let mut subs: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.join("model.json").is_file())
        .collect();
    subs.sort();
    subs.into_iter().next()
}

/// Windows resolves the DLLs that `onnxruntime.dll` depends on from the
/// folder of the executable and the system folders, not from the folder of
/// `onnxruntime.dll` itself.  Loading its companions first makes a runtime
/// that lives elsewhere (`DEEPBRYO_ORT_DYLIB`) use its own DirectML instead of
/// the older one that ships with Windows.
#[cfg(windows)]
fn preload_companions(lib: &Path) {
    let Some(dir) = lib.parent() else { return };
    for name in ["DirectML.dll", "onnxruntime_providers_shared.dll"] {
        let path = dir.join(name);
        if path.is_file() {
            // stays loaded for the life of the process
            if let Ok(handle) = unsafe { libloading::Library::new(&path) } {
                std::mem::forget(handle);
            }
        }
    }
}

fn build_session(env: &ort::environment::Environment, path: &Path, accelerated: bool) -> Result<Session> {
    let mut builder = Session::builder(env).map_err(|e| anyhow!("{e}"))?;
    if accelerated {
        #[cfg(target_os = "macos")]
        {
            use ort::ep::coreml::{ComputeUnits, ModelFormat};
            let ep = ort::ep::CoreML::default()
                .with_model_format(ModelFormat::MLProgram)
                .with_compute_units(ComputeUnits::All)
                .build()
                .error_on_failure();
            builder = builder.with_execution_providers([ep]).map_err(|e| anyhow!("{e}"))?;
        }
        #[cfg(target_os = "windows")]
        {
            // DirectML requires sequential execution without memory patterns
            builder = builder.with_memory_pattern(false).map_err(|e| anyhow!("{e}"))?;
            builder = builder.with_parallel_execution(false).map_err(|e| anyhow!("{e}"))?;
            let ep = ort::ep::DirectML::default().build().error_on_failure();
            builder = builder.with_execution_providers([ep]).map_err(|e| anyhow!("{e}"))?;
        }
        #[cfg(target_os = "linux")]
        {
            let ep = ort::ep::CUDA::default().build().error_on_failure();
            builder = builder.with_execution_providers([ep]).map_err(|e| anyhow!("{e}"))?;
        }
    }
    builder
        .commit_from_file(path)
        .map_err(|e| anyhow!("cannot load {}: {e}", path.display()))
}

fn accelerated_provider_name() -> &'static str {
    if cfg!(target_os = "macos") {
        "CoreML"
    } else if cfg!(target_os = "windows") {
        "DirectML"
    } else {
        "CUDA"
    }
}

fn build_sessions(env: &ort::environment::Environment, dir: &Path, device: Device) -> Result<Sessions> {
    let load = |accelerated: bool| -> Result<Sessions> {
        Ok(Sessions {
            backbone: build_session(env, &dir.join(BACKBONE), accelerated)?,
            bbox: build_session(env, &dir.join(BBOX_HEAD), accelerated)?,
            mask: build_session(env, &dir.join(MASK_HEAD), accelerated)?,
            provider: if accelerated {
                accelerated_provider_name().to_string()
            } else {
                "CPU".to_string()
            },
            accelerated,
        })
    };
    if device == Device::Auto {
        // Try the accelerated provider and make sure it can actually run the
        // three graphs before relying on it.
        match load(true).and_then(|mut s| warm_up(&mut s).map(|()| s)) {
            Ok(s) => return Ok(s),
            Err(e) => eprintln!(
                "[deepbryo] {} is not available ({e:#}); using the CPU",
                accelerated_provider_name()
            ),
        }
    }
    load(false)
}

/// Run each graph once on a tiny input.
fn warm_up(s: &mut Sessions) -> Result<()> {
    let image = vec![0f32; 3 * 64 * 64];
    let tensor = TensorRef::from_array_view(([1usize, 3, 64, 64], image.as_slice())).map_err(|e| anyhow!("{e}"))?;
    let channels = {
        let out = s
            .backbone
            .run(ort::inputs!["image" => tensor])
            .map_err(|e| anyhow!("backbone: {e}"))?;
        let (shape, _) = out["feat0"].try_extract_tensor::<f32>().map_err(|e| anyhow!("{e}"))?;
        shape[1] as usize
    };
    let roi = vec![0f32; channels * ROI_BBOX * ROI_BBOX];
    let tensor = TensorRef::from_array_view(([1usize, channels, ROI_BBOX, ROI_BBOX], roi.as_slice()))
        .map_err(|e| anyhow!("{e}"))?;
    s.bbox
        .run(ort::inputs!["roi_feats" => tensor])
        .map_err(|e| anyhow!("box head: {e}"))?;
    let roi = vec![0f32; channels * ROI_MASK * ROI_MASK];
    let tensor = TensorRef::from_array_view(([1usize, channels, ROI_MASK, ROI_MASK], roi.as_slice()))
        .map_err(|e| anyhow!("{e}"))?;
    s.mask
        .run(ort::inputs!["roi_feats" => tensor])
        .map_err(|e| anyhow!("mask head: {e}"))?;
    Ok(())
}

impl Engine {
    /// Load the model in `model_dir` (a folder written by
    /// `tools/export_onnx.py`).  `onnxruntime` is the path of the ONNX
    /// Runtime shared library; pass `None` to search for it.
    pub fn load(model_dir: &Path, onnxruntime: Option<&Path>, device: Device) -> Result<Engine> {
        let meta_path = model_dir.join("model.json");
        let meta: ModelMeta = serde_json::from_slice(
            &std::fs::read(&meta_path).with_context(|| format!("cannot read {}", meta_path.display()))?,
        )
        .with_context(|| format!("invalid {}", meta_path.display()))?;
        if meta.format != 1 {
            bail!(
                "{} was written by a newer exporter (format {})",
                meta_path.display(),
                meta.format
            );
        }
        for f in [BACKBONE, BBOX_HEAD, MASK_HEAD] {
            if !model_dir.join(f).is_file() {
                bail!("{} is missing from {}", f, model_dir.display());
            }
        }
        if meta.rpn.strides.len() != meta.rcnn.roi_strides.len() + 1 || meta.classes.is_empty() {
            bail!("{} describes an unsupported model layout", meta_path.display());
        }

        let lib = match onnxruntime {
            Some(p) => p.to_path_buf(),
            None => find_onnxruntime().ok_or_else(|| {
                anyhow!(
                    "the ONNX Runtime library was not found next to the application \
                     (set DEEPBRYO_ORT_DYLIB to its path)"
                )
            })?,
        };
        #[cfg(windows)]
        preload_companions(&lib);
        let env = ort::init_from(&lib)
            .map_err(|e| anyhow!("cannot load ONNX Runtime from {}: {e}", lib.display()))?
            .with_name("deepbryo")
            .build()
            .map_err(|e| anyhow!("cannot start ONNX Runtime: {e}"))?;
        let sessions = build_sessions(&env, model_dir, device)?;
        Ok(Engine {
            env,
            dir: model_dir.to_path_buf(),
            meta,
            sessions: Mutex::new(sessions),
        })
    }

    pub fn meta(&self) -> &ModelMeta {
        &self.meta
    }

    pub fn classes(&self) -> &[String] {
        &self.meta.classes
    }

    pub fn model_dir(&self) -> &Path {
        &self.dir
    }

    /// Name of the execution provider currently in use ("CPU", "CoreML", ...).
    pub fn provider(&self) -> String {
        self.sessions.lock().unwrap().provider.clone()
    }

    fn rpn_cfg(&self) -> RpnConfig {
        let r = &self.meta.rpn;
        RpnConfig {
            strides: r.strides.clone(),
            anchor_scale: r.anchor_scale,
            anchor_ratios: r.anchor_ratios.clone(),
            nms_pre: r.nms_pre,
            max_per_img: r.max_per_img,
            nms_iou: r.nms_iou,
        }
    }

    fn rcnn_cfg(&self) -> RcnnConfig {
        let r = &self.meta.rcnn;
        RcnnConfig {
            roi_strides: r.roi_strides.clone(),
            finest_scale: r.finest_scale,
            bbox_stds: r.bbox_stds,
            score_thr: r.score_thr,
            nms_iou: r.nms_iou,
            max_per_img: r.max_per_img,
            mask_thr: r.mask_thr,
        }
    }

    /// Run `f` with the sessions; if an accelerated provider fails at run
    /// time, switch to the CPU once and retry.
    fn with_sessions<T>(&self, mut f: impl FnMut(&mut Sessions) -> Result<T>) -> Result<T> {
        let mut guard = self.sessions.lock().unwrap();
        match f(&mut guard) {
            Ok(v) => Ok(v),
            Err(e) if guard.accelerated => {
                eprintln!("[deepbryo] {} failed ({e:#}); retrying on the CPU", guard.provider);
                *guard = build_sessions(&self.env, &self.dir, Device::Cpu)?;
                f(&mut guard)
            }
            Err(e) => Err(e),
        }
    }

    /// Detect objects in an image that has already been through
    /// [`imgproc::equalize_value`].  Masks are not computed yet; call
    /// [`Engine::compute_masks`] for the detections you need.
    pub fn detect(&self, img: &RgbImage) -> Result<Detections> {
        let t0 = Instant::now();
        let p = &self.meta.preprocess;
        let input = imgproc::to_tensor(img, p.max_long_edge, p.max_short_edge, p.size_divisor, p.mean, p.std);
        let n_levels = self.meta.rcnn.roi_strides.len();

        // backbone + FPN + RPN
        let (feats, rpn_scores, rpn_deltas) = self.with_sessions(|s| {
            let tensor = TensorRef::from_array_view(([1usize, 3, input.pad_h, input.pad_w], input.data.as_slice()))
                .map_err(|e| anyhow!("{e}"))?;
            let outputs = s
                .backbone
                .run(ort::inputs!["image" => tensor])
                .map_err(|e| anyhow!("backbone: {e}"))?;
            let mut feats = Vec::with_capacity(n_levels);
            for i in 0..n_levels {
                let (shape, data) = outputs[format!("feat{i}").as_str()]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| anyhow!("{e}"))?;
                if shape.len() != 4 || shape[0] != 1 {
                    bail!("unexpected feature map shape {shape:?}");
                }
                feats.push(FeatureMap {
                    c: shape[1] as usize,
                    h: shape[2] as usize,
                    w: shape[3] as usize,
                    data: data.to_vec(),
                });
            }
            let scores = outputs["rpn_scores"]
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow!("{e}"))?
                .1
                .to_vec();
            let deltas = outputs["rpn_deltas"]
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow!("{e}"))?
                .1
                .to_vec();
            Ok((feats, scores, deltas))
        })?;

        // feature map sizes of all RPN levels (the last one is a stride-2
        // subsampling of the coarsest FPN level)
        let mut sizes: Vec<(usize, usize)> = feats.iter().map(|f| (f.h, f.w)).collect();
        let last = *sizes.last().unwrap();
        for _ in n_levels..self.meta.rpn.strides.len() {
            let prev = *sizes.last().unwrap_or(&last);
            sizes.push((prev.0.div_ceil(2), prev.1.div_ceil(2)));
        }
        let proposals = detect::rpn_proposals(
            &rpn_scores,
            &rpn_deltas,
            &sizes,
            &self.rpn_cfg(),
            input.img_w as f32,
            input.img_h as f32,
        );
        drop(rpn_scores);
        drop(rpn_deltas);

        // box head
        let rcnn = self.rcnn_cfg();
        let rois: Vec<BBox> = proposals.iter().map(|p| p.bbox).collect();
        let nc = self.meta.classes.len();
        let mut scores = Vec::with_capacity(rois.len() * (nc + 1));
        let mut deltas = Vec::with_capacity(rois.len() * nc * 4);
        const CHUNK: usize = 512;
        for chunk in rois.chunks(CHUNK) {
            let roi_feats = detect::extract_roi_features(&feats, &rcnn.roi_strides, rcnn.finest_scale, chunk, ROI_BBOX);
            let c = feats[0].c;
            let (sc, dl) = self.with_sessions(|s| {
                let tensor = TensorRef::from_array_view(([chunk.len(), c, ROI_BBOX, ROI_BBOX], roi_feats.as_slice()))
                    .map_err(|e| anyhow!("{e}"))?;
                let out = s
                    .bbox
                    .run(ort::inputs!["roi_feats" => tensor])
                    .map_err(|e| anyhow!("box head: {e}"))?;
                let sc = out["scores"]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| anyhow!("{e}"))?
                    .1
                    .to_vec();
                let dl = out["deltas"]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| anyhow!("{e}"))?
                    .1
                    .to_vec();
                Ok((sc, dl))
            })?;
            if sc.len() != chunk.len() * (nc + 1) || dl.len() != chunk.len() * nc * 4 {
                bail!("the box head does not match the {} classes listed in model.json", nc);
            }
            scores.extend_from_slice(&sc);
            deltas.extend_from_slice(&dl);
        }
        // mmdet (test_mixins.simple_test_bboxes) treats proposals whose y2 is
        // exactly 0 as batch padding: their class scores and deltas are zeroed
        // before the softmax.
        for (i, r) in rois.iter().enumerate() {
            if r[3] == 0.0 {
                scores[i * (nc + 1)..(i + 1) * (nc + 1)].fill(1.0 / (nc + 1) as f32);
                deltas[i * nc * 4..(i + 1) * nc * 4].fill(0.0);
            }
        }
        let mut items = detect::bbox_detections(
            &rois,
            &scores,
            &deltas,
            nc,
            &rcnn,
            input.img_w as f32,
            input.img_h as f32,
            input.scale_w,
            input.scale_h,
        );
        // simple_test_mask drops detections whose rescaled y2 is 0 (again the
        // padding convention); such a box has no area, so drop it here too.
        items.retain(|d| d.bbox[3] * input.scale_h != 0.0);

        let n = items.len();
        Ok(Detections {
            width: img.width(),
            height: img.height(),
            items,
            masks: vec![None; n],
            features: Some(ImageFeatures {
                feats,
                scale_w: input.scale_w,
                scale_h: input.scale_h,
            }),
            seconds: t0.elapsed().as_secs_f32(),
        })
    }

    /// Compute the masks of the given detections (indices into
    /// `dets.items`) that do not have one yet.
    pub fn compute_masks(&self, dets: &mut Detections, indices: &[usize]) -> Result<()> {
        let todo: Vec<usize> = indices
            .iter()
            .copied()
            .filter(|&i| i < dets.items.len() && dets.masks[i].is_none())
            .collect();
        if todo.is_empty() {
            return Ok(());
        }
        let feat = dets
            .features
            .as_ref()
            .ok_or_else(|| anyhow!("the image features were released; run detection again"))?;
        let rcnn = self.rcnn_cfg();
        let nc = self.meta.classes.len();
        let c = feat.feats[0].c;
        const CHUNK: usize = 32;
        for chunk in todo.chunks(CHUNK) {
            // det_bboxes * scale_factor: back to the network's input scale
            let rois: Vec<BBox> = chunk
                .iter()
                .map(|&i| {
                    let b = dets.items[i].bbox;
                    [
                        b[0] * feat.scale_w,
                        b[1] * feat.scale_h,
                        b[2] * feat.scale_w,
                        b[3] * feat.scale_h,
                    ]
                })
                .collect();
            let roi_feats =
                detect::extract_roi_features(&feat.feats, &rcnn.roi_strides, rcnn.finest_scale, &rois, ROI_MASK);
            let probs = self.with_sessions(|s| {
                let tensor = TensorRef::from_array_view(([chunk.len(), c, ROI_MASK, ROI_MASK], roi_feats.as_slice()))
                    .map_err(|e| anyhow!("{e}"))?;
                let out = s
                    .mask
                    .run(ort::inputs!["roi_feats" => tensor])
                    .map_err(|e| anyhow!("mask head: {e}"))?;
                Ok(out["masks"]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| anyhow!("{e}"))?
                    .1
                    .to_vec())
            })?;
            let per = MASK_SIZE * MASK_SIZE;
            if probs.len() != chunk.len() * nc * per {
                bail!("the mask head does not match the {} classes listed in model.json", nc);
            }
            for (k, &i) in chunk.iter().enumerate() {
                let d = dets.items[i];
                let off = (k * nc + d.class_id) * per;
                // get_seg_masks: boxes at input scale divided by the scale factor
                let r = rois[k];
                let b = [
                    r[0] / feat.scale_w,
                    r[1] / feat.scale_h,
                    r[2] / feat.scale_w,
                    r[3] / feat.scale_h,
                ];
                dets.masks[i] = Some(detect::paste_mask(
                    &probs[off..off + per],
                    MASK_SIZE,
                    &b,
                    dets.width,
                    dets.height,
                    rcnn.mask_thr,
                ));
            }
        }
        Ok(())
    }
}

impl Detections {
    /// Free the cached network features (masks can no longer be added).
    pub fn release_features(&mut self) {
        self.features = None;
    }
}
