//! End-to-end comparison with the original mmdetection pipeline.
//!
//! Needs files that are not in the repository, so it only runs when these
//! environment variables are set (see docs/VERIFICATION.md):
//!
//!   DEEPBRYO_ORT_DYLIB       ONNX Runtime shared library
//!   DEEPBRYO_TEST_MODEL_DIR  folder written by tools/export_onnx.py
//!   DEEPBRYO_TEST_REFERENCE  JSON written by tools/dev/make_mmdet_reference.py
//!                            for the same checkpoint

mod common;

use std::path::PathBuf;

use deepbryo_core::engine::{Device, Engine};
use deepbryo_core::Mask;

fn iou(a: &Mask, b: &Mask) -> f64 {
    let x0 = a.x0.min(b.x0);
    let y0 = a.y0.min(b.y0);
    let x1 = (a.x0 + a.w).max(b.x0 + b.w);
    let y1 = (a.y0 + a.h).max(b.y0 + b.h);
    let (mut inter, mut union) = (0u64, 0u64);
    for y in y0..y1 {
        for x in x0..x1 {
            let (p, q) = (a.get(x, y), b.get(x, y));
            inter += (p && q) as u64;
            union += (p || q) as u64;
        }
    }
    if union == 0 {
        1.0
    } else {
        inter as f64 / union as f64
    }
}

#[test]
fn detections_match_mmdetection() {
    let (Some(model_dir), Some(reference)) = (
        std::env::var_os("DEEPBRYO_TEST_MODEL_DIR"),
        std::env::var_os("DEEPBRYO_TEST_REFERENCE"),
    ) else {
        eprintln!("skipped: DEEPBRYO_TEST_MODEL_DIR / DEEPBRYO_TEST_REFERENCE not set");
        return;
    };
    let reference = PathBuf::from(reference);
    let fx: serde_json::Value = serde_json::from_slice(&std::fs::read(&reference).unwrap()).unwrap();
    let engine = Engine::load(&PathBuf::from(model_dir), None, Device::Cpu).unwrap();

    let mut failures = Vec::new();
    for im in fx["images"].as_array().unwrap() {
        let name = im["image"].as_str().unwrap();
        let eq_path = reference.parent().unwrap().join(im["equalized"].as_str().unwrap());
        let eq = image::open(&eq_path).unwrap().to_rgb8();
        let mut dets = engine.detect(&eq).unwrap();
        let all: Vec<usize> = (0..dets.items.len()).collect();
        engine.compute_masks(&mut dets, &all).unwrap();

        let (mut n_ref, mut n_match) = (0usize, 0usize);
        let (mut max_box, mut max_score, mut min_iou, mut px_diff, mut px_total) = (0f32, 0f32, 1f64, 0u64, 0u64);
        for (class_id, items) in im["classes"].as_array().unwrap().iter().enumerate() {
            let ours: Vec<usize> = (0..dets.items.len())
                .filter(|&i| dets.items[i].class_id == class_id)
                .collect();
            let mut used = vec![false; ours.len()];
            let theirs = items.as_array().unwrap();
            n_ref += theirs.len();
            for t in theirs {
                let tb: Vec<f32> = t["bbox"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_f64().unwrap() as f32)
                    .collect();
                let ts = t["score"].as_f64().unwrap() as f32;
                // Equal or nearly equal scores can be ordered differently, so
                // pair each reference detection with our closest one.
                let best = ours
                    .iter()
                    .enumerate()
                    .filter(|(k, _)| !used[*k])
                    .map(|(k, &i)| {
                        let d = &dets.items[i];
                        let db = (0..4).map(|c| (d.bbox[c] - tb[c]).abs()).fold(0f32, f32::max);
                        (k, i, db, (d.score - ts).abs())
                    })
                    .filter(|&(_, _, db, ds)| db < 0.25 && ds < 5e-3)
                    .min_by(|a, b| a.2.total_cmp(&b.2));
                let Some((k, i, db, ds)) = best else { continue };
                used[k] = true;
                n_match += 1;
                max_box = max_box.max(db);
                max_score = max_score.max(ds);
                let tm = &t["mask"];
                let their_mask = if tm["w"].as_u64().unwrap() == 0 {
                    Mask::empty()
                } else {
                    common::unpack_mask(tm, tm["x"].as_u64().unwrap() as u32, tm["y"].as_u64().unwrap() as u32)
                };
                let our_mask = dets.masks[i].as_ref().unwrap();
                let (a, b) = (our_mask.area(), their_mask.area());
                let v = iou(our_mask, &their_mask);
                let union = ((a + b) as f64 / (1.0 + v)).round() as u64;
                px_total += union;
                px_diff += ((1.0 - v) * union as f64).round() as u64;
                if a + b > 200 {
                    min_iou = min_iou.min(v);
                }
            }
        }
        println!(
            "{name}: {n_match}/{n_ref} detections matched; max box diff {max_box:.4} px, max score diff {max_score:.2e}, \
             min mask IoU {min_iou:.5}, differing mask pixels {px_diff} of {px_total}"
        );
        // A handful of detections may differ where two candidates are within
        // floating-point noise of an NMS or top-k decision.
        if (n_match as f64) < 0.98 * n_ref as f64 || dets.items.len().abs_diff(n_ref) > n_ref / 50 {
            failures.push(format!(
                "{name}: only {n_match} of {n_ref} mmdet detections reproduced ({} produced)",
                dets.items.len()
            ));
        }
        if min_iou < 0.98 || px_diff as f64 > 0.002 * px_total as f64 {
            failures.push(format!(
                "{name}: masks differ from mmdet (min IoU {min_iou:.4}, {px_diff} of {px_total} px)"
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "{} problems:\n{}",
        failures.len(),
        failures[..failures.len().min(30)].join("\n")
    );
}
