//! DeepBryo desktop application.
// no console window on Windows release builds
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod worker;

use std::path::PathBuf;
use std::rc::Rc;

use deepbryo_core::engine::{self, Device};
use deepbryo_core::imgproc;
use deepbryo_core::pipeline::{self, FilterSettings};
use slint::{ComponentHandle, Model, ModelRc, SharedString, VecModel};
use worker::{Cmd, Event, Metric, Settings};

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
    /// `Some(false)` once the light theme was chosen; dark is the default.
    dark: Option<bool>,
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
        dark: v.get("dark").and_then(|d| d.as_bool()),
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
    if let Some(d) = saved.dark {
        v.insert("dark".into(), d.into());
    }
    let _ = std::fs::write(
        data.join("settings.json"),
        serde_json::to_vec_pretty(&v).unwrap_or_default(),
    );
}

/// Pixels per micrometre from the two marked points and the entered length.
/// The scale stays in force after the tool is closed.
fn current_scale(ui: &AppWindow) -> Option<f64> {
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

fn read_settings(ui: &AppWindow, hidden: &[usize]) -> Settings {
    Settings {
        filter: FilterSettings {
            class: None,
            hidden_classes: hidden.to_vec(),
            confidence: ui.get_confidence(),
            padding: [
                ui.get_pad_left() as f32,
                ui.get_pad_top() as f32,
                ui.get_pad_right() as f32,
                ui.get_pad_bottom() as f32,
            ],
            autofilter: ui.get_autofilter(),
            strictness: ui.get_strictness(),
        },
        scale: current_scale(ui),
        fill: ui.get_fill(),
        metric: Metric::from_index(ui.get_metric_index()),
    }
}

/// Update what the scale tool says and the scale shown in the window.
fn update_scale(ui: &AppWindow) {
    let n = ui.get_scale_points().row_count();
    let scale = current_scale(ui);
    let hint = match (n, scale) {
        (2, Some(_)) => "Scale marked. Click again to start over.",
        (2, None) => "Enter the length of the scale bar",
        (1, _) => "Now click the other end of the scale bar",
        _ => "Click one end of the scale bar",
    };
    ui.set_scale_hint(hint.into());
    ui.set_px_per_um(scale.unwrap_or(0.0) as f32);
}

fn rgb(c: [u8; 3]) -> slint::Color {
    slint::Color::from_rgb_u8(c[0], c[1], c[2])
}

/// Apply a worker event to the window (runs on the UI thread).
fn apply(ui: &AppWindow, event: Event) {
    match event {
        Event::Busy(msg) => {
            ui.set_busy(true);
            ui.set_busy_text(msg.into());
        }
        Event::ModelLoaded { name, provider, dir } => {
            ui.set_model_ready(true);
            ui.set_model_message("".into());
            ui.set_device_text(format!("Ready. The model runs on the {}.", device_words(&provider)).into());
            ui.set_model_info(format!("Model {name}, from {}", dir.display()).into());
            ui.set_error_text("".into());
            ui.set_busy(false);
            // make sure the worker filters with what the panel shows
            ui.invoke_settings_changed();
        }
        Event::ModelMissing(msg) => {
            ui.set_model_ready(false);
            ui.set_model_message(msg.into());
            ui.set_busy(false);
        }
        Event::View(v) => {
            ui.set_error_text("".into());
            ui.set_file_name(v.file_name.into());
            ui.set_folder_index(v.folder_pos.0 as i32);
            ui.set_folder_count(v.folder_pos.1 as i32);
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
                    tint: rgb(o.color),
                    excluded: o.excluded,
                })
                .collect();
            ui.set_objects(ModelRc::new(VecModel::from(objects)));
            let rows: Vec<ClassRow> = v
                .classes
                .iter()
                .map(|c| ClassRow {
                    index: c.index as i32,
                    name: c.name.as_str().into(),
                    tint: rgb(c.color),
                    count: c.count as i32,
                    hidden: c.hidden,
                    summary: c.summary.as_str().into(),
                    ticks: ModelRc::new(VecModel::from(c.ticks.clone())),
                    median: c.median,
                })
                .collect();
            ui.set_classes(ModelRc::new(VecModel::from(rows)));
            ui.set_axis_lo(v.axis_lo.into());
            ui.set_axis_hi(v.axis_hi.into());
            ui.set_score_bins(ModelRc::new(VecModel::from(v.score_hist)));
            ui.set_kept(v.kept as i32);
            ui.set_total(v.total as i32);
            ui.set_removed(v.removed as i32);
            match v.selected {
                Some(sel) => {
                    ui.set_selected_id(sel.id as i32);
                    ui.set_selected_class(sel.class_index as i32);
                    ui.set_selected_tick(sel.tick);
                    ui.set_selected_title(sel.title.into());
                    ui.set_selected_tint(rgb(sel.color));
                    ui.set_selected_excluded(sel.excluded);
                    let details: Vec<Detail> = sel
                        .details
                        .into_iter()
                        .map(|(label, value)| Detail {
                            label: label.into(),
                            value: value.into(),
                        })
                        .collect();
                    ui.set_selected_details(ModelRc::new(VecModel::from(details)));
                }
                None => {
                    ui.set_selected_id(-1);
                    ui.set_selected_class(-1);
                    ui.set_selected_tick(-1.0);
                }
            }
            ui.set_run_text(
                format!(
                    "Analysed in {} s on the {}.",
                    worker::sig(v.seconds as f64, 2),
                    device_words(&v.provider)
                )
                .into(),
            );
            if v.new_image {
                ui.invoke_fit_view();
                ui.set_notice("".into());
                // a half-marked scale bar belongs to the previous image
                if ui.get_scale_points().row_count() == 1 {
                    ui.invoke_scale_reset();
                }
            }
            ui.set_busy(false);
        }
        Event::Notice(msg) => {
            ui.set_notice(msg.into());
            ui.set_busy(false);
        }
        Event::Error(msg) => {
            ui.set_error_text(msg.into());
            ui.set_busy(false);
        }
    }
}

/// "CPU" / "CoreML" / ... in the words used in the window.
fn device_words(provider: &str) -> String {
    match provider {
        "CPU" => "processor".to_string(),
        other => format!("graphics card ({other})"),
    }
}

/// Developer aid for automated UI checks: `DEEPBRYO_DEV_PRESET` is a comma
/// separated list such as `names,boxes,numbers,autofilter,confidence=0.9`.
fn apply_dev_preset(ui: &AppWindow, hidden: &mut Vec<usize>) {
    let Ok(preset) = std::env::var("DEEPBRYO_DEV_PRESET") else {
        return;
    };
    for item in preset.split(',') {
        let (key, value) = item.split_once('=').unwrap_or((item, ""));
        match key.trim() {
            "names" => ui.set_show_labels(true),
            "boxes" => ui.set_show_boxes(true),
            "numbers" => ui.set_show_ids(true),
            "nofill" => ui.set_fill(false),
            "autofilter" => ui.set_autofilter(true),
            "about" => ui.set_about_open(true),
            "light" => {
                ui.set_dark(false);
                ui.invoke_apply_theme();
            }
            "scalemode" => ui.set_scale_mode(true),
            "padding" => {
                let v: i32 = value.parse().unwrap_or(0);
                ui.set_pad_left(v);
                ui.set_pad_top(v);
                ui.set_pad_right(v);
                ui.set_pad_bottom(v);
            }
            "confidence" => ui.set_confidence(value.parse().unwrap_or(0.5)),
            "strictness" => ui.set_strictness(value.parse().unwrap_or(0.5)),
            "metric" => ui.set_metric_index(value.parse().unwrap_or(0)),
            "hide" => hidden.extend(value.split(':').filter_map(|v| v.parse::<usize>().ok())),
            "scale" => {
                // scale=x1:y1:x2:y2:length
                let v: Vec<f32> = value.split(':').filter_map(|s| s.parse().ok()).collect();
                if v.len() == 5 {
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
        Some("key") => {
            // key:<text>  (e.g. key:x); "del", "esc", "left", "right" for the named keys
            let text: SharedString = match parts.get(1).copied().unwrap_or("") {
                "del" => slint::platform::Key::Delete.into(),
                "esc" => slint::platform::Key::Escape.into(),
                "left" => slint::platform::Key::LeftArrow.into(),
                "right" => slint::platform::Key::RightArrow.into(),
                other => other.into(),
            };
            w.dispatch_event(WindowEvent::KeyPressed { text: text.clone() });
            w.dispatch_event(WindowEvent::KeyReleased { text });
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

    let saved = Rc::new(std::cell::RefCell::new(load_saved()));
    // dark unless the light theme was chosen before
    ui.set_dark(saved.borrow().dark.unwrap_or(true));
    ui.invoke_apply_theme();

    // kinds of structure hidden in the "Structures" list
    let hidden = Rc::new(std::cell::RefCell::new(Vec::<usize>::new()));
    apply_dev_preset(&ui, &mut hidden.borrow_mut());
    update_scale(&ui);

    let (tx, rx) = std::sync::mpsc::channel::<Cmd>();
    let max_display: u32 = std::env::var("DEEPBRYO_MAX_DISPLAY")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4096);

    // Developer aid: save a picture of the window once it is idle and quit.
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
    let _ = tx.send(Cmd::Settings(read_settings(&ui, &hidden.borrow())));
    if let Some(image) = args.image.clone() {
        let _ = tx.send(Cmd::Open(image));
    }

    let send_settings = {
        let (tx, weak, hidden) = (tx.clone(), weak.clone(), hidden.clone());
        move || {
            if let Some(ui) = weak.upgrade() {
                let _ = tx.send(Cmd::Settings(read_settings(&ui, &hidden.borrow())));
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
    ui.on_step({
        let tx = tx.clone();
        move |delta| {
            let _ = tx.send(Cmd::Step(delta));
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
    ui.on_theme_changed({
        let (weak, saved) = (weak.clone(), saved.clone());
        move || {
            if let Some(ui) = weak.upgrade() {
                saved.borrow_mut().dark = Some(ui.get_dark());
                store_saved(&saved.borrow());
            }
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
    ui.on_toggle_class({
        let (hidden, send_settings) = (hidden.clone(), send_settings.clone());
        move |index| {
            if index < 0 {
                return;
            }
            let index = index as usize;
            {
                let mut h = hidden.borrow_mut();
                if let Some(pos) = h.iter().position(|&c| c == index) {
                    h.remove(pos);
                } else {
                    h.push(index);
                }
            }
            send_settings();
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
                let mut v: Vec<ScalePoint> = ui.get_scale_points().iter().collect();
                if v.len() >= 2 {
                    v.clear(); // a third click starts a new measurement
                }
                v.push(ScalePoint { x, y });
                ui.set_scale_points(ModelRc::new(VecModel::from(v)));
                update_scale(&ui);
                send_settings();
            } else {
                let _ = tx.send(Cmd::SelectAt { x, y });
            }
        }
    });
    ui.on_toggle_selected({
        let tx = tx.clone();
        move || {
            let _ = tx.send(Cmd::ToggleSelected);
        }
    });
    ui.on_deselect({
        let tx = tx.clone();
        move || {
            let _ = tx.send(Cmd::Deselect);
        }
    });
    ui.on_restore_all({
        let tx = tx.clone();
        move || {
            let _ = tx.send(Cmd::RestoreAll);
        }
    });
    ui.on_scale_changed({
        let (weak, send_settings) = (weak.clone(), send_settings.clone());
        move || {
            if let Some(ui) = weak.upgrade() {
                update_scale(&ui);
                send_settings();
            }
        }
    });
    ui.on_scale_reset({
        let (weak, send_settings) = (weak.clone(), send_settings.clone());
        move || {
            if let Some(ui) = weak.upgrade() {
                ui.set_scale_points(ModelRc::new(VecModel::<ScalePoint>::default()));
                update_scale(&ui);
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
