//! Background thread: owns the model and the current image, and does all
//! heavy work so that the window stays responsive.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::time::Instant;

use anyhow::{Context, Result};
use deepbryo_core::engine::{self, Device, Engine};
use deepbryo_core::geometry::ShapeStats;
use deepbryo_core::pipeline::{summarize, to_csv, Analysis, FilterSettings, Object, Row};
use deepbryo_core::render::OverlayStyle;
use deepbryo_core::{imgproc, render, AutoFilter};
use image::RgbImage;
use slint::{Rgb8Pixel, SharedPixelBuffer};

/// The measurement summarised per structure class in the side panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Metric {
    #[default]
    Area,
    Length,
    Width,
    Perimeter,
    Circularity,
    Solidity,
}

impl Metric {
    pub const ALL: [Metric; 6] = [
        Metric::Area,
        Metric::Length,
        Metric::Width,
        Metric::Perimeter,
        Metric::Circularity,
        Metric::Solidity,
    ];

    pub fn from_index(i: i32) -> Metric {
        Metric::ALL.get(i.max(0) as usize).copied().unwrap_or_default()
    }

    /// Value in pixels (or pixels², or as a ratio).
    fn value(self, s: &ShapeStats) -> f64 {
        match self {
            Metric::Area => s.area,
            Metric::Length => s.major_axis() as f64,
            Metric::Width => s.minor_axis() as f64,
            Metric::Perimeter => s.perimeter,
            Metric::Circularity => s.circularity,
            Metric::Solidity => s.solidity,
        }
    }

    fn kind(self) -> Kind {
        match self {
            Metric::Area => Kind::Area,
            Metric::Length | Metric::Width | Metric::Perimeter => Kind::Length,
            Metric::Circularity | Metric::Solidity => Kind::Ratio,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Length,
    Area,
    Ratio,
}

/// A number with `sig` significant digits.
pub fn sig(v: f64, sig: i32) -> String {
    if v == 0.0 || !v.is_finite() {
        return if v == 0.0 { "0".into() } else { "–".into() };
    }
    let mag = v.abs().log10().floor() as i32;
    let decimals = (sig - 1 - mag).max(0) as usize;
    let s = format!("{:.*}", decimals, v);
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s
    }
}

/// A measurement in pixels turned into text, in micrometres or millimetres
/// when the scale (pixels per µm) is known.
fn format_value(px: f64, kind: Kind, scale: Option<f64>) -> String {
    match (kind, scale) {
        (Kind::Ratio, _) => sig(px, 3),
        (Kind::Length, None) => format!("{} px", sig(px, 4)),
        (Kind::Area, None) => format!("{} px²", sig(px, 4)),
        (Kind::Length, Some(s)) => {
            let um = px / s;
            if um >= 1000.0 {
                format!("{} mm", sig(um / 1000.0, 3))
            } else {
                format!("{} µm", sig(um, 3))
            }
        }
        (Kind::Area, Some(s)) => {
            let um2 = px / (s * s);
            if um2 >= 10_000.0 {
                format!("{} mm²", sig(um2 / 1.0e6, 3))
            } else {
                format!("{} µm²", sig(um2, 3))
            }
        }
    }
}

/// Sidebar settings that change the result or how it is drawn.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    pub filter: FilterSettings,
    /// Pixels per micrometre, if the scale has been set.
    pub scale: Option<f64>,
    /// Tint the inside of the masks.
    pub fill: bool,
    pub metric: Metric,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            filter: FilterSettings::default(),
            scale: None,
            fill: true,
            metric: Metric::default(),
        }
    }
}

pub enum Cmd {
    LoadModel {
        dir: Option<PathBuf>,
        device: Device,
    },
    Open(PathBuf),
    /// Previous (-1) or next (+1) image in the folder of the current one.
    Step(i32),
    Settings(Settings),
    /// Click on the image (image pixel coordinates): select what is there.
    SelectAt {
        x: f32,
        y: f32,
    },
    Deselect,
    /// Remove the selected structure from the results, or put it back.
    ToggleSelected,
    RestoreAll,
    SaveCsv(PathBuf),
    Quit,
}

pub struct ObjData {
    pub bbox: [f32; 4],
    pub id: usize,
    pub label: String,
    pub color: [u8; 3],
    pub excluded: bool,
}

/// One row of the "Structures" list.
pub struct ClassSummary {
    pub index: usize,
    pub name: String,
    pub color: [u8; 3],
    /// Structures of this class in the results.
    pub count: usize,
    pub hidden: bool,
    /// Median of the chosen measurement, as text.
    pub summary: String,
    /// Each structure's position on the shared axis, 0..1.
    pub ticks: Vec<f32>,
    /// Position of the median on the axis, or -1.
    pub median: f32,
}

pub struct Selected {
    pub id: usize,
    pub class_index: usize,
    pub title: String,
    pub color: [u8; 3],
    pub excluded: bool,
    pub details: Vec<(String, String)>,
    /// Position on the axis of the "Structures" list, or -1.
    pub tick: f32,
}

/// Everything the window needs to show after a change.
pub struct View {
    pub file_name: String,
    /// Position in the folder, 1-based, and number of images in it.
    pub folder_pos: (usize, usize),
    pub width: u32,
    pub height: u32,
    pub image: SharedPixelBuffer<Rgb8Pixel>,
    pub objects: Vec<ObjData>,
    pub classes: Vec<ClassSummary>,
    pub axis_lo: String,
    pub axis_hi: String,
    /// Detection confidence histogram, bar heights 0..1.
    pub score_hist: Vec<f32>,
    /// Structures in the results (what "Save measurements" writes).
    pub kept: usize,
    pub total: usize,
    pub removed: usize,
    pub selected: Option<Selected>,
    /// A new image was opened: fit it to the view.
    pub new_image: bool,
    pub seconds: f32,
    pub provider: String,
}

pub enum Event {
    Busy(String),
    ModelLoaded {
        name: String,
        provider: String,
        dir: PathBuf,
    },
    ModelMissing(String),
    View(Box<View>),
    Notice(String),
    Error(String),
}

pub const SCORE_BINS: usize = 28;

struct Current {
    name: String,
    analysis: Analysis,
    /// The equalised image at display resolution and its scale.
    base: RgbImage,
    display_scale: f32,
    objects: Vec<Object>,
    /// Detections removed from the results (indices into the detections).
    excluded: BTreeSet<usize>,
    /// The selected detection.
    selected: Option<usize>,
    rows: Vec<Row>,
    seconds: f32,
}

struct Worker<F: Fn(Event)> {
    emit: F,
    engine: Option<Engine>,
    auto: AutoFilter,
    settings: Settings,
    current: Option<Current>,
    /// The image on screen, re-analysed when the model is reloaded.
    current_path: Option<PathBuf>,
    /// The images of the current folder, for stepping through them.
    folder: Vec<PathBuf>,
    max_display: u32,
}

/// Run the worker until `Cmd::Quit` or the channel closes. `emit` is called
/// from this thread for every event.
pub fn run(rx: Receiver<Cmd>, emit: impl Fn(Event), max_display: u32) {
    let auto = match AutoFilter::embedded() {
        Ok(a) => a,
        Err(e) => {
            emit(Event::Error(format!("{e:#}")));
            return;
        }
    };
    let mut w = Worker {
        emit,
        engine: None,
        auto,
        settings: Settings::default(),
        current: None,
        current_path: None,
        folder: Vec::new(),
        max_display,
    };
    while let Ok(first) = rx.recv() {
        // Coalesce queued commands: only the newest settings matter, which
        // keeps slider drags responsive.
        let mut queue = vec![first];
        loop {
            match rx.try_recv() {
                Ok(c) => {
                    if matches!((queue.last(), &c), (Some(Cmd::Settings(_)), Cmd::Settings(_))) {
                        queue.pop();
                    }
                    queue.push(c);
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => return,
            }
        }
        for cmd in queue {
            if matches!(cmd, Cmd::Quit) {
                return;
            }
            if let Err(e) = w.handle(cmd) {
                (w.emit)(Event::Error(format!("{e:#}")));
            }
        }
    }
}

fn images_in_folder_of(path: &Path) -> Vec<PathBuf> {
    let Some(dir) = path.parent() else {
        return vec![path.to_path_buf()];
    };
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|rd| {
            rd.flatten()
                .map(|e| e.path())
                .filter(|p| p.is_file() && imgproc::is_supported_image(p))
                .collect()
        })
        .unwrap_or_default();
    files.sort();
    if !files.iter().any(|p| p == path) {
        files.push(path.to_path_buf());
        files.sort();
    }
    files
}

impl<F: Fn(Event)> Worker<F> {
    fn handle(&mut self, cmd: Cmd) -> Result<()> {
        match cmd {
            Cmd::LoadModel { dir, device } => self.load_model(dir, device),
            Cmd::Open(path) => self.open(&path),
            Cmd::Step(delta) => {
                let Some(cur) = &self.current_path else { return Ok(()) };
                let Some(i) = self.folder.iter().position(|p| p == cur) else {
                    return Ok(());
                };
                let j = i as i64 + delta as i64;
                if j < 0 || j >= self.folder.len() as i64 {
                    return Ok(());
                }
                let next = self.folder[j as usize].clone();
                self.open(&next)
            }
            Cmd::Settings(s) => {
                if s != self.settings {
                    self.settings = s;
                    self.refresh(false)?;
                }
                Ok(())
            }
            Cmd::SelectAt { x, y } => {
                if let Some(cur) = &mut self.current {
                    let hit = if x < 0.0 || y < 0.0 {
                        None
                    } else {
                        let (px, py) = (x as u32, y as u32);
                        // where masks overlap, the smallest is the one meant
                        cur.objects
                            .iter()
                            .filter(|o| o.stats.is_some())
                            .filter(|o| cur.analysis.mask(o.det).is_some_and(|m| m.get(px, py)))
                            .min_by(|a, b| {
                                let area = |o: &Object| (o.bbox[2] - o.bbox[0]) * (o.bbox[3] - o.bbox[1]);
                                area(a).total_cmp(&area(b))
                            })
                            .map(|o| o.det)
                    };
                    if hit != cur.selected {
                        cur.selected = hit;
                        self.refresh(false)?;
                    }
                }
                Ok(())
            }
            Cmd::Deselect => {
                if let Some(cur) = &mut self.current {
                    if cur.selected.take().is_some() {
                        self.refresh(false)?;
                    }
                }
                Ok(())
            }
            Cmd::ToggleSelected => {
                if let Some(cur) = &mut self.current {
                    if let Some(det) = cur.selected {
                        if !cur.excluded.remove(&det) {
                            cur.excluded.insert(det);
                        }
                        self.refresh(false)?;
                    }
                }
                Ok(())
            }
            Cmd::RestoreAll => {
                if let Some(cur) = &mut self.current {
                    if !cur.excluded.is_empty() {
                        cur.excluded.clear();
                        self.refresh(false)?;
                    }
                }
                Ok(())
            }
            Cmd::SaveCsv(path) => {
                if let Some(cur) = &self.current {
                    std::fs::write(&path, to_csv(&cur.rows))
                        .with_context(|| format!("cannot write {}", path.display()))?;
                    let n = cur.rows.len();
                    (self.emit)(Event::Notice(format!(
                        "Saved {n} structure{} to {}",
                        if n == 1 { "" } else { "s" },
                        path.file_name()
                            .map(|f| f.to_string_lossy().to_string())
                            .unwrap_or_default()
                    )));
                }
                Ok(())
            }
            Cmd::Quit => Ok(()),
        }
    }

    fn load_model(&mut self, dir: Option<PathBuf>, device: Device) -> Result<()> {
        (self.emit)(Event::Busy("Loading the model".into()));
        let dir = dir
            .and_then(|d| engine::model_dir_in(&d))
            .or_else(engine::find_model_dir);
        let Some(dir) = dir else {
            (self.emit)(Event::ModelMissing(
                "DeepBryo needs its model files: backbone.onnx, bbox_head.onnx, mask_head.onnx and model.json. \
                 Convert your checkpoint with tools/export_onnx.py, then choose the folder it wrote."
                    .into(),
            ));
            return Ok(());
        };
        match Engine::load(&dir, None, device) {
            Ok(engine) => {
                (self.emit)(Event::ModelLoaded {
                    name: engine.meta().name.clone(),
                    provider: engine.provider(),
                    dir,
                });
                self.engine = Some(engine);
                self.current = None;
                if let Some(path) = self.current_path.clone() {
                    self.open(&path)?;
                }
            }
            Err(e) => (self.emit)(Event::ModelMissing(format!(
                "The model in {} could not be loaded: {e:#}",
                dir.display()
            ))),
        }
        Ok(())
    }

    fn open(&mut self, path: &Path) -> Result<()> {
        let Some(engine) = &self.engine else {
            anyhow::bail!("the model is not loaded yet");
        };
        if !self.folder.iter().any(|p| p == path) {
            self.folder = images_in_folder_of(path);
        }
        self.current_path = Some(path.to_path_buf());
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        (self.emit)(Event::Busy(format!("Analysing {name}")));
        let t0 = Instant::now();
        let img = imgproc::load_rgb(path)?;
        let (analysis, equalized) = Analysis::run(engine, &img)?;
        let (base, display_scale) = render::display_base(&equalized, self.max_display);
        self.current = Some(Current {
            name,
            analysis,
            base,
            display_scale,
            objects: Vec::new(),
            excluded: BTreeSet::new(),
            selected: None,
            rows: Vec::new(),
            seconds: t0.elapsed().as_secs_f32(),
        });
        self.refresh(true)
    }

    /// Re-apply the filters and send the result to the window.
    fn refresh(&mut self, new_image: bool) -> Result<()> {
        let (Some(engine), Some(cur)) = (&self.engine, &mut self.current) else {
            return Ok(());
        };
        if !new_image {
            (self.emit)(Event::Busy(String::new()));
        }
        let s = &self.settings;
        cur.objects = cur.analysis.select(engine, &s.filter, &self.auto)?;
        if cur.selected.is_some_and(|d| !cur.objects.iter().any(|o| o.det == d)) {
            cur.selected = None;
        }
        let excluded_ids: Vec<usize> = cur
            .objects
            .iter()
            .filter(|o| cur.excluded.contains(&o.det))
            .map(|o| o.id)
            .collect();
        cur.rows = summarize(&cur.objects, engine.classes(), &cur.name, s.scale, &excluded_ids);
        let style = OverlayStyle {
            fill: s.fill,
            outline: true,
        };
        let overlay = render::render_overlay(
            &cur.base,
            cur.display_scale,
            &cur.analysis,
            &cur.objects,
            &excluded_ids,
            style,
        );
        let image =
            SharedPixelBuffer::<Rgb8Pixel>::clone_from_slice(overlay.as_raw(), overlay.width(), overlay.height());

        let classes = engine.classes();
        let class_name = |i: usize| classes.get(i).map(String::as_str).unwrap_or("?");
        // A detection whose mask has no measurable outline (a stray pixel or
        // two) cannot be in the results, so it is not shown either.
        let objects: Vec<ObjData> = cur
            .objects
            .iter()
            .filter(|o| o.stats.is_some())
            .map(|o| ObjData {
                bbox: o.bbox,
                id: o.id,
                label: format!("{} {:.2}", class_name(o.class_id), o.score),
                color: render::class_color(o.class_id),
                excluded: excluded_ids.contains(&o.id),
            })
            .collect();

        // ---- per-class summary of the chosen measurement
        let metric = s.metric;
        let kind = metric.kind();
        let in_results = |o: &&Object| o.stats.is_some() && !cur.excluded.contains(&o.det);
        let mut per_class: Vec<Vec<f64>> = vec![Vec::new(); classes.len()];
        for o in cur.objects.iter().filter(in_results) {
            if let (Some(st), Some(list)) = (&o.stats, per_class.get_mut(o.class_id)) {
                let v = metric.value(st);
                if v.is_finite() && v > 0.0 {
                    list.push(v);
                }
            }
        }
        // shared axis: logarithmic for sizes (classes differ by orders of
        // magnitude), 0..1 for shape ratios
        let all = per_class.iter().flatten().copied();
        let (min, max) = all.fold((f64::INFINITY, 0.0f64), |(lo, hi), v| (lo.min(v), hi.max(v)));
        let (lo, hi) = if kind == Kind::Ratio {
            (0.0, 1.0)
        } else if max <= 0.0 {
            (1.0, 10.0)
        } else if max / min < 1.5 {
            (min / 1.5, max * 1.5)
        } else {
            (min / 1.15, max * 1.15)
        };
        let position = |v: f64| -> f32 {
            let t = if kind == Kind::Ratio {
                (v - lo) / (hi - lo)
            } else {
                (v.ln() - lo.ln()) / (hi.ln() - lo.ln())
            };
            t.clamp(0.0, 1.0) as f32
        };
        let (axis_lo, axis_hi) = if max <= 0.0 && kind != Kind::Ratio {
            (String::new(), String::new())
        } else {
            (format_value(lo, kind, s.scale), format_value(hi, kind, s.scale))
        };
        let class_rows: Vec<ClassSummary> = per_class
            .iter()
            .enumerate()
            .map(|(i, values)| {
                let mut sorted = values.clone();
                sorted.sort_by(|a, b| a.total_cmp(b));
                let median = if sorted.is_empty() {
                    None
                } else if sorted.len() % 2 == 1 {
                    Some(sorted[sorted.len() / 2])
                } else {
                    Some((sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2]) / 2.0)
                };
                ClassSummary {
                    index: i,
                    name: class_name(i).to_string(),
                    color: render::class_color(i),
                    count: values.len(),
                    hidden: s.filter.hidden_classes.contains(&i),
                    summary: median.map(|m| format_value(m, kind, s.scale)).unwrap_or_default(),
                    ticks: sorted.iter().map(|&v| position(v)).collect(),
                    median: median.map(&position).unwrap_or(-1.0),
                }
            })
            .collect();

        // ---- confidence histogram over the detections of the shown classes
        let mut bins = [0u32; SCORE_BINS];
        for d in cur
            .analysis
            .dets
            .items
            .iter()
            .filter(|d| !s.filter.hidden_classes.contains(&d.class_id))
        {
            let b = ((d.score.clamp(0.0, 1.0) * SCORE_BINS as f32) as usize).min(SCORE_BINS - 1);
            bins[b] += 1;
        }
        let top = bins.iter().copied().max().unwrap_or(0).max(1) as f32;
        let score_hist = bins.iter().map(|&b| (b as f32 / top).sqrt()).collect();

        // ---- the selected structure
        let selected = cur
            .selected
            .and_then(|det| cur.objects.iter().find(|o| o.det == det))
            .map(|o| {
                let mut details = Vec::new();
                let mut tick = -1.0;
                if let Some(st) = &o.stats {
                    let v = |m: Metric| format_value(m.value(st), m.kind(), s.scale);
                    details.push(("Area".to_string(), v(Metric::Area)));
                    details.push(("Length".to_string(), v(Metric::Length)));
                    details.push(("Width".to_string(), v(Metric::Width)));
                    details.push(("Perimeter".to_string(), v(Metric::Perimeter)));
                    details.push(("Circularity".to_string(), v(Metric::Circularity)));
                    details.push(("Solidity".to_string(), v(Metric::Solidity)));
                    details.push(("Orientation".to_string(), format!("{}°", sig(st.angle as f64, 3))));
                    let value = metric.value(st);
                    if value.is_finite() && value > 0.0 {
                        tick = position(value);
                    }
                } else {
                    details.push(("Outline".to_string(), "too small to measure".to_string()));
                }
                details.push(("Confidence".to_string(), format!("{:.2}", o.score)));
                let name = class_name(o.class_id);
                let mut title = name.to_string();
                if let Some(first) = title.get_mut(0..1) {
                    first.make_ascii_uppercase();
                }
                Selected {
                    id: o.id,
                    class_index: o.class_id,
                    title: format!("{title} {}", o.id),
                    color: render::class_color(o.class_id),
                    excluded: cur.excluded.contains(&o.det),
                    details,
                    tick,
                }
            });

        let pos = self
            .current_path
            .as_ref()
            .and_then(|p| self.folder.iter().position(|f| f == p))
            .map(|i| (i + 1, self.folder.len()))
            .unwrap_or((1, 1));
        (self.emit)(Event::View(Box::new(View {
            file_name: cur.name.clone(),
            folder_pos: pos,
            width: cur.analysis.dets.width,
            height: cur.analysis.dets.height,
            image,
            objects,
            classes: class_rows,
            axis_lo,
            axis_hi,
            score_hist,
            kept: cur.rows.len(),
            total: cur.analysis.dets.items.len(),
            removed: excluded_ids.len(),
            selected,
            new_image,
            seconds: cur.seconds,
            provider: engine.provider(),
        })));
        Ok(())
    }
}
