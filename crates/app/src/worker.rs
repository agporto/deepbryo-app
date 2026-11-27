//! Background thread: owns the model and the current image, and does all
//! heavy work so that the window stays responsive.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::time::Instant;

use anyhow::{Context, Result};
use deepbryo_core::engine::{self, Device, Engine};
use deepbryo_core::pipeline::{summarize, to_csv, Analysis, FilterSettings, Object, Row};
use deepbryo_core::{imgproc, render, AutoFilter};
use image::RgbImage;
use slint::{Rgb8Pixel, SharedPixelBuffer};

/// Sidebar settings that change the result.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Settings {
    pub filter: FilterSettings,
    /// Pixels per micrometre, if the scale has been set.
    pub scale: Option<f64>,
}

pub enum Cmd {
    LoadModel {
        dir: Option<PathBuf>,
        device: Device,
    },
    Open(PathBuf),
    Settings(Settings),
    /// Object ids typed into the "remove by ID" field.
    SetExcluded(Vec<usize>),
    /// Click on the image (image pixel coordinates).
    ToggleAt {
        x: f32,
        y: f32,
    },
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

/// Everything the window needs to show after a change.
pub struct View {
    pub file_name: String,
    pub width: u32,
    pub height: u32,
    pub image: SharedPixelBuffer<Rgb8Pixel>,
    pub objects: Vec<ObjData>,
    pub rows: Vec<Row>,
    pub excluded_ids: Vec<usize>,
    /// Rewrite the "remove by ID" field with `excluded_ids`.
    pub sync_excluded_text: bool,
    /// A new image was opened: fit it to the view.
    pub new_image: bool,
    pub status: String,
    pub scaled: bool,
}

pub enum Event {
    Busy(String),
    ModelLoaded {
        name: String,
        classes: Vec<String>,
        provider: String,
        dir: PathBuf,
    },
    ModelMissing(String),
    View(Box<View>),
    Status(String),
    Error(String),
}

struct Current {
    name: String,
    analysis: Analysis,
    /// The equalised image at display resolution and its scale.
    base: RgbImage,
    display_scale: f32,
    objects: Vec<Object>,
    /// Detections removed from the output (indices into the detections).
    excluded: BTreeSet<usize>,
    rows: Vec<Row>,
    detect_seconds: f32,
}

struct Worker<F: Fn(Event)> {
    emit: F,
    engine: Option<Engine>,
    auto: AutoFilter,
    settings: Settings,
    current: Option<Current>,
    /// The image on screen, re-analysed when the model is reloaded.
    current_path: Option<PathBuf>,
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

impl<F: Fn(Event)> Worker<F> {
    fn handle(&mut self, cmd: Cmd) -> Result<()> {
        match cmd {
            Cmd::LoadModel { dir, device } => self.load_model(dir, device),
            Cmd::Open(path) => self.open(&path),
            Cmd::Settings(s) => {
                if s != self.settings {
                    self.settings = s;
                    self.refresh(true, false)?;
                }
                Ok(())
            }
            Cmd::SetExcluded(ids) => {
                if let Some(cur) = &mut self.current {
                    cur.excluded = cur
                        .objects
                        .iter()
                        .filter(|o| ids.contains(&o.id))
                        .map(|o| o.det)
                        .collect();
                    self.refresh(false, false)?;
                }
                Ok(())
            }
            Cmd::ToggleAt { x, y } => {
                if let Some(cur) = &mut self.current {
                    if x < 0.0 || y < 0.0 {
                        return Ok(());
                    }
                    let (px, py) = (x as u32, y as u32);
                    // the object drawn last is on top; prefer the smallest hit
                    let hit = cur
                        .objects
                        .iter()
                        .filter(|o| cur.analysis.mask(o.det).is_some_and(|m| m.get(px, py)))
                        .min_by(|a, b| {
                            let area = |o: &Object| (o.bbox[2] - o.bbox[0]) * (o.bbox[3] - o.bbox[1]);
                            area(a).total_cmp(&area(b))
                        })
                        .map(|o| o.det);
                    if let Some(det) = hit {
                        if !cur.excluded.remove(&det) {
                            cur.excluded.insert(det);
                        }
                        self.refresh(true, false)?;
                    }
                }
                Ok(())
            }
            Cmd::SaveCsv(path) => {
                if let Some(cur) = &self.current {
                    std::fs::write(&path, to_csv(&cur.rows))
                        .with_context(|| format!("cannot write {}", path.display()))?;
                    (self.emit)(Event::Status(format!(
                        "Saved {} rows to {}",
                        cur.rows.len(),
                        path.display()
                    )));
                }
                Ok(())
            }
            Cmd::Quit => Ok(()),
        }
    }

    fn load_model(&mut self, dir: Option<PathBuf>, device: Device) -> Result<()> {
        (self.emit)(Event::Busy("Loading the model…".into()));
        let dir = dir
            .and_then(|d| engine::model_dir_in(&d))
            .or_else(engine::find_model_dir);
        let Some(dir) = dir else {
            (self.emit)(Event::ModelMissing(
                "DeepBryo needs its model files (backbone.onnx, bbox_head.onnx, mask_head.onnx and model.json). \
                 Convert your checkpoint with tools/export_onnx.py, then choose the folder it wrote."
                    .into(),
            ));
            return Ok(());
        };
        match Engine::load(&dir, None, device) {
            Ok(engine) => {
                (self.emit)(Event::ModelLoaded {
                    name: engine.meta().name.clone(),
                    classes: engine.classes().to_vec(),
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
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        (self.emit)(Event::Busy(format!("Analysing {name}…")));
        let t0 = Instant::now();
        self.current_path = None;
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
            rows: Vec::new(),
            detect_seconds: t0.elapsed().as_secs_f32(),
        });
        self.current_path = Some(path.to_path_buf());
        self.refresh(true, true)
    }

    /// Re-apply the filters and send the result to the window.
    fn refresh(&mut self, sync_excluded_text: bool, new_image: bool) -> Result<()> {
        let (Some(engine), Some(cur)) = (&self.engine, &mut self.current) else {
            return Ok(());
        };
        if !new_image {
            (self.emit)(Event::Busy(String::new()));
        }
        cur.objects = cur.analysis.select(engine, &self.settings.filter, &self.auto)?;
        let excluded_ids: Vec<usize> = cur
            .objects
            .iter()
            .filter(|o| cur.excluded.contains(&o.det))
            .map(|o| o.id)
            .collect();
        cur.rows = summarize(
            &cur.objects,
            engine.classes(),
            &cur.name,
            self.settings.scale,
            &excluded_ids,
        );
        let overlay = render::render_overlay(&cur.base, cur.display_scale, &cur.analysis, &cur.objects, &excluded_ids);
        let image =
            SharedPixelBuffer::<Rgb8Pixel>::clone_from_slice(overlay.as_raw(), overlay.width(), overlay.height());

        let classes = engine.classes();
        let objects = cur
            .objects
            .iter()
            .map(|o| ObjData {
                bbox: o.bbox,
                id: o.id,
                label: format!(
                    "{} {:.2}",
                    classes.get(o.class_id).map(String::as_str).unwrap_or("?"),
                    o.score
                ),
                color: render::class_color(o.class_id),
                excluded: excluded_ids.contains(&o.id),
            })
            .collect();
        let n = cur.objects.len();
        let status = format!(
            "{} object{} shown of {} detected · analysis {:.1} s · {}",
            n,
            if n == 1 { "" } else { "s" },
            cur.analysis.dets.items.len(),
            cur.detect_seconds,
            engine.provider()
        );
        (self.emit)(Event::View(Box::new(View {
            file_name: cur.name.clone(),
            width: cur.analysis.dets.width,
            height: cur.analysis.dets.height,
            image,
            objects,
            rows: cur.rows.clone(),
            excluded_ids,
            sync_excluded_text,
            new_image,
            status,
            scaled: self.settings.scale.is_some(),
        })));
        Ok(())
    }
}
