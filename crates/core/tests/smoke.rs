//! End-to-end run through ONNX Runtime on any exported model (trained or
//! random-weight), checking properties that must always hold.  CI runs this
//! on Windows, macOS and Linux.  Skipped unless these are set:
//!
//!   DEEPBRYO_ORT_DYLIB       ONNX Runtime shared library
//!   DEEPBRYO_TEST_MODEL_DIR  folder written by tools/export_onnx.py

mod common;

use std::path::PathBuf;

use deepbryo_core::engine::{Device, Engine};
use deepbryo_core::pipeline::{summarize, to_csv, Analysis, FilterSettings, CSV_HEADER};
use deepbryo_core::{imgproc, render, AutoFilter};

#[test]
fn pipeline_runs_and_is_consistent() {
    let Some(model_dir) = std::env::var_os("DEEPBRYO_TEST_MODEL_DIR") else {
        eprintln!("skipped: DEEPBRYO_TEST_MODEL_DIR not set");
        return;
    };
    let engine = Engine::load(&PathBuf::from(model_dir), None, Device::Cpu).unwrap();
    let auto = AutoFilter::embedded().unwrap();
    let nc = engine.classes().len();
    assert!(nc >= 1);

    let img = imgproc::load_rgb(&common::fixtures().join("pre_3_src.png")).unwrap();
    let (w, h) = (img.width() as f32, img.height() as f32);
    let (mut analysis, eq) = Analysis::run(&engine, &img).unwrap();
    let max = engine.meta().rcnn.max_per_img;
    let n = analysis.dets.items.len();
    assert!(n <= max, "{n} detections, limit {max}");
    println!(
        "{n} detections in {:.1} s on {}",
        analysis.dets.seconds,
        engine.provider()
    );

    // detections: valid classes, boxes inside the image, grouped by class and
    // sorted by score inside a class
    let items = analysis.dets.items.clone();
    for (i, d) in items.iter().enumerate() {
        assert!(d.class_id < nc);
        assert!(d.score > engine.meta().rcnn.score_thr && d.score <= 1.0);
        let b = d.bbox;
        assert!(
            b[0] >= 0.0 && b[1] >= 0.0 && b[2] <= w + 0.01 && b[3] <= h + 0.01 && b[0] <= b[2] && b[1] <= b[3],
            "{b:?}"
        );
        if i > 0 {
            let p = &items[i - 1];
            assert!(p.class_id < d.class_id || (p.class_id == d.class_id && p.score >= d.score));
        }
    }

    // filters only ever remove objects
    let loose = FilterSettings {
        confidence: 0.0,
        ..Default::default()
    };
    let all = analysis.select(&engine, &loose, &auto).unwrap();
    assert_eq!(all.len(), n);
    let strict = FilterSettings {
        confidence: 0.9,
        ..Default::default()
    };
    let high = analysis.select(&engine, &strict, &auto).unwrap();
    assert!(high.len() <= all.len());
    assert!(high.iter().all(|o| o.score >= 0.9));
    assert!(high.iter().enumerate().all(|(i, o)| o.id == i));
    let padded = FilterSettings {
        confidence: 0.9,
        padding: [50.0; 4],
        ..Default::default()
    };
    let inner = analysis.select(&engine, &padded, &auto).unwrap();
    assert!(inner.len() <= high.len());
    assert!(inner
        .iter()
        .all(|o| o.bbox[0] >= 50.0 && o.bbox[1] >= 50.0 && o.bbox[2] <= w - 50.0 && o.bbox[3] <= h - 50.0));
    let filtered = FilterSettings {
        confidence: 0.9,
        autofilter: true,
        strictness: 0.5,
        ..Default::default()
    };
    assert!(analysis.select(&engine, &filtered, &auto).unwrap().len() <= high.len());
    if nc > 1 {
        let hide = FilterSettings {
            confidence: 0.0,
            hidden_classes: vec![0, 1],
            ..Default::default()
        };
        let rest = analysis.select(&engine, &hide, &auto).unwrap();
        assert!(rest.iter().all(|o| o.class_id > 1));
        assert_eq!(rest.len(), items.iter().filter(|d| d.class_id > 1).count());
        let one = FilterSettings {
            confidence: 0.0,
            class: Some(1),
            ..Default::default()
        };
        let sel = analysis.select(&engine, &one, &auto).unwrap();
        assert!(sel.iter().all(|o| o.class_id == 1));
        assert_eq!(sel.len(), items.iter().filter(|d| d.class_id == 1).count());
    }

    // masks lie inside the image and near their box; measurements are sane
    for o in &all {
        let m = analysis.mask(o.det).expect("mask computed");
        assert!(m.x0 + m.w <= img.width() && m.y0 + m.h <= img.height());
        if let Some(s) = &o.stats {
            let [x, y, bw, bh] = m.tight_bbox();
            assert!(x as f32 >= o.bbox[0] - 2.0 && y as f32 >= o.bbox[1] - 2.0);
            assert!((x + bw) as f32 <= o.bbox[2] + 2.0 && (y + bh) as f32 <= o.bbox[3] + 2.0);
            assert!(s.area > 0.0 && s.perimeter > 0.0);
            assert!(s.solidity > 0.0 && s.solidity <= 1.0 + 1e-9);
            assert!(s.circularity > 0.0);
            // the outline runs through pixel centres, so it encloses less
            // than the mask's bounding box (holes count as enclosed)
            assert!(s.area <= (bw as f64) * (bh as f64));
            assert!(m.area() > 0);
        }
    }

    // table and CSV
    let rows = summarize(&high, engine.classes(), "pre_3_src.png", None, &[]);
    let csv = to_csv(&rows);
    assert!(csv.starts_with(CSV_HEADER));
    assert_eq!(csv.lines().count(), rows.len() + 1);
    let scaled = summarize(&high, engine.classes(), "pre_3_src.png", Some(2.0), &[]);
    for (a, b) in rows.iter().zip(&scaled) {
        assert!((a.area / 4.0e6 - b.area).abs() <= 1e-12 * a.area.max(1.0));
        assert_eq!(b.unit, "mm");
    }
    if let Some(first) = high.first() {
        let without = summarize(&high, engine.classes(), "pre_3_src.png", None, &[first.id]);
        assert!(without.iter().all(|r| r.id != first.id));
    }

    // the overlay has the image's size, at full and reduced resolution
    let overlay = render::render_overlay(&eq, 1.0, &analysis, &high, &[], render::OverlayStyle::default());
    assert_eq!(overlay.dimensions(), eq.dimensions());
    let (small, scale) = render::display_base(&eq, 400);
    assert!(small.width().max(small.height()) <= 400 && scale < 1.0);
    let overlay = render::render_overlay(
        &small,
        scale,
        &analysis,
        &high,
        &[],
        render::OverlayStyle {
            fill: false,
            outline: true,
        },
    );
    assert_eq!(overlay.dimensions(), small.dimensions());

    // a second run gives the same detections
    let (again, _) = Analysis::run(&engine, &img).unwrap();
    assert_eq!(again.dets.items.len(), n);
    for (a, b) in again.dets.items.iter().zip(&items) {
        assert_eq!(a.class_id, b.class_id);
        assert!((a.score - b.score).abs() < 1e-4);
    }
}
