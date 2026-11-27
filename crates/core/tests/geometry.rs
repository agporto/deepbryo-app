//! Shape measurements against OpenCV 4.6 / pycocotools reference values
//! (tools/dev/make_cv_fixtures.py).

mod common;

use deepbryo_core::geometry::mask_stats;

fn close(a: f64, b: f64, rel: f64, abs: f64) -> bool {
    (a - b).abs() <= abs + rel * a.abs().max(b.abs())
}

fn check(name: &str, got: &deepbryo_core::geometry::ShapeStats, want: &serde_json::Value, errors: &mut Vec<String>) {
    let f = |k: &str| want[k].as_f64().unwrap();
    let mut cmp = |field: &str, a: f64, b: f64, rel: f64, abs: f64| {
        if !close(a, b, rel, abs) {
            errors.push(format!("{name}: {field} = {a} but OpenCV gives {b}"));
        }
    };
    cmp("area", got.area, f("area"), 0.0, 0.0);
    cmp("perimeter", got.perimeter, f("perimeter"), 1e-12, 0.0);
    cmp("solidity", got.solidity, f("solidity"), 1e-12, 0.0);
    cmp("circularity", got.circularity, f("circularity"), 1e-12, 0.0);
    cmp("center_x", got.center_x as f64, f("cx"), 0.0, 0.0);
    cmp("center_y", got.center_y as f64, f("cy"), 0.0, 0.0);
    // single-precision values in OpenCV; allow one unit in the last place
    cmp("d1", got.d1 as f64, f("d1"), 1.3e-7, 0.0);
    cmp("d2", got.d2 as f64, f("d2"), 1.3e-7, 0.0);
    cmp("angle", got.angle as f64, f("angle"), 1.3e-7, 0.0);
    for (i, h) in want["hu"].as_array().unwrap().iter().enumerate() {
        // Hu moments are differences of large numbers; allow for the last
        // digits of the double-precision sums
        let scale = got.hu[0].abs().powi(if i < 2 { i as i32 + 1 } else { 3 });
        cmp(
            &format!("hu{}", i + 1),
            got.hu[i],
            h.as_f64().unwrap(),
            1e-7,
            1e-9 * scale,
        );
    }
}

#[test]
fn mask_stats_match_opencv() {
    let fx = common::read_json("mask_stats.json");
    let cases = fx["cases"].as_array().unwrap();
    assert!(cases.len() >= 50);
    let mut errors = Vec::new();
    for (i, case) in cases.iter().enumerate() {
        let mask = common::unpack_mask(&case["mask"], 0, 0);
        let got = mask_stats(&mask).unwrap_or_else(|| panic!("case {i}: no stats"));
        check(&format!("case {i}"), &got, &case["stats"], &mut errors);

        // tight bounding box as pycocotools.mask.toBbox
        let bbox: Vec<u64> = case["stats"]["bbox"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        let tb = mask.tight_bbox();
        if bbox != tb.iter().map(|&v| v as u64).collect::<Vec<_>>() {
            errors.push(format!("case {i}: bbox {tb:?} vs {bbox:?}"));
        }

        // the same shape somewhere else in a large image
        let off = case["offset"].as_array().unwrap();
        let shifted = common::unpack_mask(
            &case["mask"],
            off[0].as_u64().unwrap() as u32,
            off[1].as_u64().unwrap() as u32,
        );
        let got = mask_stats(&shifted).unwrap();
        check(&format!("case {i} (shifted)"), &got, &case["stats_offset"], &mut errors);
    }
    assert!(
        errors.is_empty(),
        "{} mismatches:\n{}",
        errors.len(),
        errors[..errors.len().min(40)].join("\n")
    );
}

/// Blocky masks as the network produces them: many parallel edges, which
/// exercises the tie rules of the minimum-area rectangle.
#[test]
fn model_masks_match_opencv() {
    let fx = common::read_json("mask_stats_model.json");
    let cases = fx["cases"].as_array().unwrap();
    assert!(cases.len() >= 200);
    let mut errors = Vec::new();
    for (i, case) in cases.iter().enumerate() {
        let mask = common::unpack_mask(
            &case["mask"],
            case["x"].as_u64().unwrap() as u32,
            case["y"].as_u64().unwrap() as u32,
        );
        let got = mask_stats(&mask).unwrap_or_else(|| panic!("case {i}: no stats"));
        check(&format!("case {i}"), &got, &case["stats"], &mut errors);
    }
    assert!(
        errors.is_empty(),
        "{} mismatches:\n{}",
        errors.len(),
        errors[..errors.len().min(40)].join("\n")
    );
}

#[test]
fn degenerate_masks_have_no_stats() {
    use deepbryo_core::Mask;
    assert!(mask_stats(&Mask::empty()).is_none());
    // a single pixel and a one pixel wide line enclose no area
    assert!(mask_stats(&Mask {
        x0: 5,
        y0: 5,
        w: 1,
        h: 1,
        data: vec![1]
    })
    .is_none());
    assert!(mask_stats(&Mask {
        x0: 0,
        y0: 0,
        w: 6,
        h: 1,
        data: vec![1; 6]
    })
    .is_none());
    assert!(mask_stats(&Mask {
        x0: 0,
        y0: 0,
        w: 4,
        h: 4,
        data: vec![0; 16]
    })
    .is_none());
}
