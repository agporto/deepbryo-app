//! DeepBryo desktop application.
// no console window on Windows release builds
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod worker;

use std::path::PathBuf;
use std::rc::Rc;

use deepbryo_core::engine::{self, Device};
use deepbryo_core::imgproc;
use deepbryo_core::pipeline::{self, FilterSettings, Row};
use slint::{ComponentHandle, Model, ModelRc, SharedString, StandardListViewItem, VecModel};
use worker::{Cmd, Event, Settings};

slint::include_modules!();

struct Args {
    model_dir: Option<PathBuf>,
    device: Option<Device>,
    image: Option<PathBuf>,
}

fn parse_args() -> Args {
    let mut args = Args {
        model_dir: None,
        device: None,
        image: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--model-dir" => args.model_dir = it.next().map(PathBuf::from),
            "--device" => {
                args.device = it.next().and_then(|d| d.parse().ok());
            }
            "-h" | "--help" => {
                println!("Usage: deepbryo [--model-dir DIR] [--device auto|cpu] [IMAGE]");
                std::process::exit(0);
            }
            "-V" | "--version" => {
                println!("deepbryo {}", env!("CARGO_PKG_VERSION"));
                std::process::exit(0);
            }
            other if !other.starts_with('-') => args.image = Some(PathBuf::from(other)),
            _ => {}
        }
    }
    args
}

/// Choices remembered between sessions (`<data dir>/DeepBryo/settings.json`).
#[derive(Default, Clone)]
struct Saved {
    model_dir: Option<PathBuf>,
    device: Option<Device>,
}

fn load_saved() -> Saved {
    let read = || -> Option<serde_json::Value> {
        let file = engine::user_data_dir()?.join("settings.json");
        serde_json::from_slice(&std::fs::read(file).ok()?).ok()
    };
    let Some(v) = read() else { return Saved::default() };
    Saved {
        model_dir: v
            .get("model_dir")
            .and_then(|d| d.as_str())
            .map(PathBuf::from)
            .filter(|d| d.join("model.json").is_file()),
        device: v.get("device").and_then(|d| d.as_str()).and_then(|d| d.parse().ok()),
    }
}

fn store_saved(saved: &Saved) {
    let Some(data) = engine::user_data_dir() else { return };
    if std::fs::create_dir_all(&data).is_err() {
        return;
    }
    let mut v = serde_json::Map::new();
    if let Some(d) = &saved.model_dir {
        v.insert("model_dir".into(), d.to_string_lossy().into());
    }
    if let Some(d) = saved.device {
        v.insert("device".into(), d.as_str().into());
    }
    let _ = std::fs::write(
        data.join("settings.json"),
        serde_json::to_vec_pretty(&v).unwrap_or_default(),
    );
}

/// Pixels per micrometre from the scale tool, if it is active and complete.
fn current_scale(ui: &AppWindow) -> Option<f64> {
    if !ui.get_scale_mode() {
        return None;
    }
    let pts = ui.get_scale_points();
    if pts.row_count() != 2 {
        return None;
    }
    let (a, b) = (pts.row_data(0)?, pts.row_data(1)?);
    pipeline::scale_from_points(
        (a.x as f64, a.y as f64),
        (b.x as f64, b.y as f64),
        ui.get_scale_length() as f64,
    )
}

fn read_settings(ui: &AppWindow) -> Settings {
    let class = ui.get_class_index();
    let padding = if ui.get_pad_enabled() {
        [
            ui.get_pad_left() as f32,
            ui.get_pad_top() as f32,
            ui.get_pad_right() as f32,
            ui.get_pad_bottom() as f32,
        ]
    } else {
        [0.0; 4]
    };
    Settings {
        filter: FilterSettings {
            class: if class <= 0 { None } else { Some(class as usize - 1) },
            confidence: ui.get_confidence(),
            padding,
            autofilter: ui.get_autofilter(),
            strictness: ui.get_strictness(),
        },
        scale: current_scale(ui),
    }
}

fn update_scale_text(ui: &AppWindow) {
    let n = ui.get_scale_points().row_count();
    let text = match (n, current_scale(ui)) {
        (2, Some(s)) => format!("Success! Your scale is {} pixels per μm.", trim_float(s, 5)),
        (2, None) => "Enter the length of the scale bar.".to_string(),
        (1, _) => "Now click the other end of the scale bar.".to_string(),
        _ => "Click the two ends of the scale bar in the image.".to_string(),
    };
    ui.set_scale_text(text.into());
}

/// Parse "3, 7 12" into ids.
fn parse_ids(text: &str) -> Vec<usize> {
    let mut ids: Vec<usize> = text
        .split(|c: char| !c.is_ascii_digit())
        .filter(|s| !s.is_empty())
        .filter_map(|s| s.parse().ok())
        .collect();
    ids.sort_unstable();
    ids.dedup();
    ids
}

/// A number with `sig` significant digits for the on-screen table (the CSV
/// keeps full precision).
fn trim_float(v: f64, sig: i32) -> String {
    if v == 0.0 || !v.is_finite() {
        return if v == 0.0 { "0".into() } else { v.to_string() };
    }
    let mag = v.abs().log10().floor() as i32;
    if !(-4..9).contains(&mag) {
        return format!("{:.*e}", (sig - 1) as usize, v);
    }
    let decimals = (sig - 1 - mag).max(0) as usize;
    let s = format!("{:.*}", decimals, v);
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s
    }
}

fn table_model(rows: &[Row]) -> ModelRc<ModelRc<StandardListViewItem>> {
    let item = |s: String| StandardListViewItem::from(SharedString::from(s));
    let out: Vec<ModelRc<StandardListViewItem>> = rows
        .iter()
        .map(|r| {
            let mut cells = vec![
                item(r.id.to_string()),
                item(r.category.clone()),
                item(trim_float(r.bbox_width, 5)),
                item(trim_float(r.bbox_height, 5)),
                item(trim_float(r.area, 5)),
                item(trim_float(r.perimeter, 5)),
                item(trim_float(r.solidity, 4)),
                item(trim_float(r.circularity, 4)),
                item(trim_float(r.eccentricity, 4)),
                item(trim_float(r.major_axis, 5)),
                item(trim_float(r.minor_axis, 5)),
                item(trim_float(r.angle, 4)),
                item(r.center_x.to_string()),
                item(r.center_y.to_string()),
            ];
            cells.extend(r.hu.iter().map(|&h| item(trim_float(h, 4))));
            cells.push(item(trim_float(r.confidence as f64, 4)));
            cells.push(item(r.unit.to_string()));
            ModelRc::new(VecModel::from(cells))
        })
        .collect();
    ModelRc::new(VecModel::from(out))
}

/// Apply a worker event to the window (runs on the UI thread).
fn apply(ui: &AppWindow, event: Event) {
    match event {
        Event::Busy(msg) => {
            ui.set_busy(true);
            if !msg.is_empty() {
                ui.set_status(msg.into());
            }
        }
        Event::ModelLoaded {
            name,
            classes,
            provider,
            dir,
        } => {
            let mut options: Vec<SharedString> = vec!["all".into()];
            options.extend(classes.iter().map(SharedString::from));
            // keep the selected class when the same model is reloaded
            let selected = ui.get_class_index();
            let keep = selected >= 0 && (selected as usize) < options.len();
            ui.set_class_options(ModelRc::new(VecModel::from(options)));
            ui.set_class_index(if keep { selected } else { 0 });
            ui.set_model_ready(true);
            ui.set_model_message("".into());
            ui.set_device_text(format!("Running on {provider}").into());
            ui.set_model_info(format!("Model: {name} ({})", dir.display()).into());
            ui.set_error_text("".into());
            ui.set_busy(false);
            ui.set_status("Ready".into());
            // make sure the worker filters with what the sidebar shows
            ui.invoke_settings_changed();
        }
        Event::ModelMissing(msg) => {
            ui.set_model_ready(false);
            ui.set_model_message(msg.into());
            ui.set_busy(false);
            ui.set_status("No model loaded".into());
        }
        Event::View(v) => {
            ui.set_error_text("".into());
            ui.set_file_name(v.file_name.into());
            ui.set_view_image(slint::Image::from_rgb8(v.image));
            ui.set_image_width(v.width as i32);
            ui.set_image_height(v.height as i32);
            let objects: Vec<ObjView> = v
                .objects
                .iter()
                .map(|o| ObjView {
                    x: o.bbox[0],
                    y: o.bbox[1],
                    w: o.bbox[2] - o.bbox[0],
                    h: o.bbox[3] - o.bbox[1],
                    id: o.id as i32,
                    label: o.label.as_str().into(),
                    tint: slint::Color::from_rgb_u8(o.color[0], o.color[1], o.color[2]),
                    excluded: o.excluded,
                })
                .collect();
            ui.set_objects(ModelRc::new(VecModel::from(objects)));
            ui.set_table_rows(table_model(&v.rows));
            ui.set_table_count(v.rows.len() as i32);
            ui.set_table_note(
                if v.objects.is_empty() {
                    "No objects detected."
                } else if v.scaled {
                    "The following table reports values in mm or mm²."
                } else {
                    "You have not set the scale yet. The current table reports values in pixels."
                }
                .into(),
            );
            if v.sync_excluded_text {
                let text = v
                    .excluded_ids
                    .iter()
                    .map(|i| i.to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                if parse_ids(&ui.get_excluded_text()) != v.excluded_ids {
                    ui.set_excluded_text(text.into());
                }
            }
            if v.new_image {
                ui.invoke_fit_view();
            }
            ui.set_status(v.status.into());
            ui.set_busy(false);
        }
        Event::Status(msg) => {
            ui.set_status(msg.into());
            ui.set_busy(false);
        }
        Event::Error(msg) => {
            ui.set_error_text(msg.into());
            ui.set_busy(false);
            ui.set_status("Error".into());
        }
    }
}

/// Developer aid for automated UI checks: `DEEPBRYO_DEV_PRESET` is a comma
/// separated list such as `labels,boxes,ids,autofilter,confidence=0.9`.
fn apply_dev_preset(ui: &AppWindow) {
    let Ok(preset) = std::env::var("DEEPBRYO_DEV_PRESET") else {
        return;
    };
    for item in preset.split(',') {
        let (key, value) = item.split_once('=').unwrap_or((item, ""));
        match key.trim() {
            "labels" => ui.set_show_labels(true),
            "boxes" => ui.set_show_boxes(true),
            "ids" => ui.set_show_ids(true),
            "autofilter" => ui.set_autofilter(true),
            "notable" => ui.set_show_table(false),
            "about" => ui.set_about_open(true),
            "scalemode" => ui.set_scale_mode(true),
            "padding" => {
                ui.set_pad_enabled(true);
                let v: i32 = value.parse().unwrap_or(0);
                ui.set_pad_left(v);
                ui.set_pad_top(v);
                ui.set_pad_right(v);
                ui.set_pad_bottom(v);
            }
            "confidence" => ui.set_confidence(value.parse().unwrap_or(0.5)),
            "strictness" => ui.set_strictness(value.parse().unwrap_or(0.5)),
            "class" => ui.set_class_index(value.parse().unwrap_or(0)),
            "scale" => {
                // scale=x1:y1:x2:y2:length
                let v: Vec<f32> = value.split(':').filter_map(|s| s.parse().ok()).collect();
                if v.len() == 5 {
                    ui.set_scale_mode(true);
                    ui.set_scale_length(v[4] as i32);
                    ui.set_scale_points(ModelRc::new(VecModel::from(vec![
                        ScalePoint { x: v[0], y: v[1] },
                        ScalePoint { x: v[2], y: v[3] },
                    ])));
                }
            }
            _ => {}
        }
    }
}

/// Developer aid: replay one pointer action (window coordinates).
fn dev_action(ui: &AppWindow, action: &str) {
    use slint::platform::{PointerEventButton, WindowEvent};
    use slint::LogicalPosition;
    let parts: Vec<&str> = action.split(':').collect();
    let num = |i: usize| parts.get(i).and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
    let w = ui.window();
    let at = LogicalPosition::new(num(1), num(2));
    match parts.first().copied() {
        Some("click") => {
            w.dispatch_event(WindowEvent::PointerMoved { position: at });
            w.dispatch_event(WindowEvent::PointerPressed {
                position: at,
                button: PointerEventButton::Left,
            });
            w.dispatch_event(WindowEvent::PointerReleased {
                position: at,
                button: PointerEventButton::Left,
            });
        }
        Some("scroll") => {
            w.dispatch_event(WindowEvent::PointerMoved { position: at });
            w.dispatch_event(WindowEvent::PointerScrolled {
                position: at,
                delta_x: 0.0,
                delta_y: num(3),
            });
        }
        Some("drag") => {
            let to = LogicalPosition::new(num(3), num(4));
            let mid = LogicalPosition::new((num(1) + num(3)) / 2.0, (num(2) + num(4)) / 2.0);
            w.dispatch_event(WindowEvent::PointerMoved { position: at });
            w.dispatch_event(WindowEvent::PointerPressed {
                position: at,
                button: PointerEventButton::Left,
            });
            w.dispatch_event(WindowEvent::PointerMoved { position: mid });
            w.dispatch_event(WindowEvent::PointerMoved { position: to });
            w.dispatch_event(WindowEvent::PointerReleased {
                position: to,
                button: PointerEventButton::Left,
            });
        }
        _ => {}
    }
}

fn main() -> Result<(), slint::PlatformError> {
    let args = parse_args();
    let ui = AppWindow::new()?;
    ui.set_version(env!("CARGO_PKG_VERSION").into());
    ui.set_scale_points(ModelRc::new(VecModel::<ScalePoint>::default()));
    apply_dev_preset(&ui);
    update_scale_text(&ui);

    let (tx, rx) = std::sync::mpsc::channel::<Cmd>();
    let max_display: u32 = std::env::var("DEEPBRYO_MAX_DISPLAY")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4096);

    // Developer aid: save a picture of the window after the first result
    // (or after the given event count) and quit.
    let screenshot = std::env::var_os("DEEPBRYO_DEV_SCREENSHOT").map(PathBuf::from);
    let shot_timer = Rc::new(slint::Timer::default());

    let weak = ui.as_weak();
    let emit = {
        let weak = weak.clone();
        move |event: Event| {
            let weak = weak.clone();
            let _ = slint::invoke_from_event_loop(move || {
                if let Some(ui) = weak.upgrade() {
                    apply(&ui, event);
                }
            });
        }
    };
    let worker = std::thread::Builder::new()
        .name("deepbryo-worker".into())
        .spawn(move || worker::run(rx, emit, max_display))
        .expect("cannot start the worker thread");

    // command line > DEEPBRYO_DEVICE > remembered choice > automatic
    let saved = Rc::new(std::cell::RefCell::new(load_saved()));
    let device = args
        .device
        .or_else(|| std::env::var("DEEPBRYO_DEVICE").ok().and_then(|d| d.parse().ok()))
        .or(saved.borrow().device)
        .unwrap_or_default();
    ui.set_device_index(if device == Device::Cpu { 1 } else { 0 });
    let model_dir = Rc::new(std::cell::RefCell::new(
        args.model_dir.clone().or_else(|| saved.borrow().model_dir.clone()),
    ));
    let _ = tx.send(Cmd::LoadModel {
        dir: model_dir.borrow().clone(),
        device,
    });
    let _ = tx.send(Cmd::Settings(read_settings(&ui)));
    if let Some(image) = args.image.clone() {
        let _ = tx.send(Cmd::Open(image));
    }

    let send_settings = {
        let (tx, weak) = (tx.clone(), weak.clone());
        move || {
            if let Some(ui) = weak.upgrade() {
                let _ = tx.send(Cmd::Settings(read_settings(&ui)));
            }
        }
    };

    ui.on_open_image({
        let tx = tx.clone();
        move || {
            if let Some(path) = rfd::FileDialog::new()
                .add_filter("Images", imgproc::IMAGE_EXTENSIONS)
                .pick_file()
            {
                let _ = tx.send(Cmd::Open(path));
            }
        }
    });
    let selected_device = {
        let weak = weak.clone();
        move || match weak.upgrade().map(|ui| ui.get_device_index()) {
            Some(1) => Device::Cpu,
            _ => Device::Auto,
        }
    };
    ui.on_choose_model({
        let (tx, saved, model_dir, selected_device) =
            (tx.clone(), saved.clone(), model_dir.clone(), selected_device.clone());
        move || {
            if let Some(dir) = rfd::FileDialog::new()
                .set_title("Folder with the DeepBryo model")
                .pick_folder()
            {
                if let Some(found) = engine::model_dir_in(&dir) {
                    saved.borrow_mut().model_dir = Some(found.clone());
                    store_saved(&saved.borrow());
                    *model_dir.borrow_mut() = Some(found);
                }
                let _ = tx.send(Cmd::LoadModel {
                    dir: Some(dir),
                    device: selected_device(),
                });
            }
        }
    });
    ui.on_device_changed({
        let (tx, saved, model_dir, selected_device) =
            (tx.clone(), saved.clone(), model_dir.clone(), selected_device.clone());
        move || {
            let device = selected_device();
            saved.borrow_mut().device = Some(device);
            store_saved(&saved.borrow());
            let _ = tx.send(Cmd::LoadModel {
                dir: model_dir.borrow().clone(),
                device,
            });
        }
    });
    ui.on_save_csv({
        let (tx, weak) = (tx.clone(), weak.clone());
        move || {
            let Some(ui) = weak.upgrade() else { return };
            let name = ui.get_file_name().to_string();
            let stem = std::path::Path::new(&name)
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "deepbryo".into());
            if let Some(path) = rfd::FileDialog::new()
                .add_filter("CSV", &["csv"])
                .set_file_name(format!("{stem}.csv"))
                .save_file()
            {
                let _ = tx.send(Cmd::SaveCsv(path));
            }
        }
    });
    ui.on_settings_changed({
        let f = send_settings.clone();
        move || f()
    });
    ui.on_excluded_edited({
        let tx = tx.clone();
        move |text| {
            let _ = tx.send(Cmd::SetExcluded(parse_ids(&text)));
        }
    });
    ui.on_image_clicked({
        let (tx, weak, send_settings) = (tx.clone(), weak.clone(), send_settings.clone());
        move |x, y| {
            let Some(ui) = weak.upgrade() else { return };
            if ui.get_scale_mode() {
                let (w, h) = (ui.get_image_width() as f32, ui.get_image_height() as f32);
                if x < 0.0 || y < 0.0 || x > w || y > h {
                    return;
                }
                let pts = ui.get_scale_points();
                let mut v: Vec<ScalePoint> = pts.iter().collect();
                if v.len() >= 2 {
                    v.clear(); // a third click starts a new measurement
                }
                v.push(ScalePoint { x, y });
                ui.set_scale_points(ModelRc::new(VecModel::from(v)));
                update_scale_text(&ui);
                send_settings();
            } else {
                let _ = tx.send(Cmd::ToggleAt { x, y });
            }
        }
    });
    ui.on_scale_changed({
        let (weak, send_settings) = (weak.clone(), send_settings.clone());
        move || {
            if let Some(ui) = weak.upgrade() {
                update_scale_text(&ui);
                send_settings();
            }
        }
    });
    ui.on_scale_reset({
        let (weak, send_settings) = (weak.clone(), send_settings.clone());
        move || {
            if let Some(ui) = weak.upgrade() {
                ui.set_scale_points(ModelRc::new(VecModel::<ScalePoint>::default()));
                update_scale_text(&ui);
                send_settings();
            }
        }
    });

    if let Some(path) = screenshot {
        let weak = weak.clone();
        let delay: u64 = std::env::var("DEEPBRYO_DEV_SCREENSHOT_MS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1500);
        let wait_for_image = args.image.is_some();
        let started = std::time::Instant::now();
        let ready_since = std::cell::Cell::new(None::<std::time::Instant>);
        // DEEPBRYO_DEV_ACTIONS="click:800:300;scroll:800:300:240;drag:700:300:760:340"
        let actions: std::cell::RefCell<std::collections::VecDeque<String>> = std::cell::RefCell::new(
            std::env::var("DEEPBRYO_DEV_ACTIONS")
                .unwrap_or_default()
                .split(';')
                .filter(|s| !s.is_empty())
                .map(String::from)
                .collect(),
        );
        shot_timer.start(
            slint::TimerMode::Repeated,
            std::time::Duration::from_millis(250),
            move || {
                let Some(ui) = weak.upgrade() else { return };
                let ready =
                    !ui.get_busy() && (!wait_for_image || ui.get_image_width() > 0 || !ui.get_error_text().is_empty());
                if !ready && started.elapsed().as_secs() < 600 {
                    ready_since.set(None);
                    return;
                }
                let since = ready_since.get().unwrap_or_else(|| {
                    let now = std::time::Instant::now();
                    ready_since.set(Some(now));
                    now
                });
                // scripted pointer input, one action per tick once the view is idle
                if let Some(action) = actions.borrow_mut().pop_front() {
                    dev_action(&ui, &action);
                    ready_since.set(Some(std::time::Instant::now()));
                    return;
                }
                if since.elapsed().as_millis() as u64 >= delay {
                    match ui.window().take_snapshot() {
                        Ok(buf) => {
                            let img = image::RgbaImage::from_raw(buf.width(), buf.height(), buf.as_bytes().to_vec());
                            if let Some(img) = img {
                                let _ = img.save(&path);
                            }
                        }
                        Err(e) => eprintln!("screenshot failed: {e}"),
                    }
                    let _ = slint::quit_event_loop();
                }
            },
        );
    }

    ui.run()?;
    let _ = tx.send(Cmd::Quit);
    let _ = worker.join();
    Ok(())
}
