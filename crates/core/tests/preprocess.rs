//! Histogram equalisation and resizing against OpenCV 4.6
//! (tools/dev/make_cv_fixtures.py).

mod common;

use deepbryo_core::imgproc::{equalize_value, rescale_size, resize_bilinear};
use image::RgbImage;

fn load(name: &str) -> RgbImage {
    image::open(common::fixtures().join(name)).unwrap().to_rgb8()
}

/// (fraction of differing bytes, largest difference), optionally ignoring
/// the last `tail` columns
fn diff(a: &RgbImage, b: &RgbImage, tail: u32) -> (f64, u8) {
    assert_eq!(a.dimensions(), b.dimensions());
    let (mut n, mut total, mut worst) = (0usize, 0usize, 0u8);
    for (pa, pb, x) in a.enumerate_pixels().zip(b.pixels()).map(|((x, _, pa), pb)| (pa, pb, x)) {
        if x + tail >= a.width() && tail > 0 {
            continue;
        }
        for c in 0..3 {
            total += 1;
            let d = pa[c].abs_diff(pb[c]);
            if d != 0 {
                n += 1;
                worst = worst.max(d);
            }
        }
    }
    (n as f64 / total.max(1) as f64, worst)
}

#[test]
fn equalisation_matches_opencv() {
    let fx = common::read_json("preprocess.json");
    let mut report = Vec::new();
    for case in fx["cases"].as_array().unwrap() {
        let i = case["index"].as_u64().unwrap();
        if !case["has_eq"].as_bool().unwrap() {
            continue;
        }
        let src = load(&format!("pre_{i}_src.png"));
        let want = load(&format!("pre_{i}_eq.png"));
        let eq = equalize_value(&src);
        // OpenCV converts the last (width mod SIMD-width) pixels of each row
        // with differently rounded scalar code; see imgproc::hsv2rgb_8u.
        let (all, worst) = diff(&eq, &want, 0);
        let (body, _) = diff(&eq, &want, src.width() % 32);
        if worst > 1 || body > 0.002 || all > 0.2 {
            report.push(format!(
                "case {i}: {:.4} % of bytes differ ({:.4} % outside row tails), max {worst}",
                all * 100.0,
                body * 100.0
            ));
        }
    }
    assert!(report.is_empty(), "{}", report.join("\n"));
}

#[test]
fn resize_matches_opencv() {
    let fx = common::read_json("preprocess.json");
    let mut report = Vec::new();
    for case in fx["cases"].as_array().unwrap() {
        let i = case["index"].as_u64().unwrap();
        let src = load(&format!("pre_{i}_src.png"));
        let (w, h) = rescale_size(src.width(), src.height(), 1333, 800);
        assert_eq!(
            (w as u64, h as u64),
            (case["resized_w"].as_u64().unwrap(), case["resized_h"].as_u64().unwrap())
        );
        if !case["has_resized"].as_bool().unwrap() {
            continue;
        }
        // resize OpenCV's own equalised image where it is stored, so that this
        // test looks at the resampling alone
        let (input, exact) = if case["has_eq"].as_bool().unwrap() {
            (load(&format!("pre_{i}_eq.png")), true)
        } else {
            (equalize_value(&src), false)
        };
        let (frac, worst) = diff(
            &resize_bilinear(&input, w, h),
            &load(&format!("pre_{i}_resized.png")),
            0,
        );
        // with our own equalisation as input, OpenCV's row-tail rounding
        // (see imgproc::hsv2rgb_8u) shows up as a few off-by-one values
        let ok = if exact { frac == 0.0 } else { worst <= 2 && frac < 0.02 };
        if !ok {
            report.push(format!(
                "case {i}: {:.4} % of bytes differ, max {worst} (exact input: {exact})",
                frac * 100.0
            ));
        }
    }
    assert!(report.is_empty(), "{}", report.join("\n"));
}

#[test]
fn rescale_sizes() {
    // mmcv.rescale_size(..., (1333, 800))
    assert_eq!(rescale_size(2000, 1500, 1333, 800), (1067, 800));
    assert_eq!(rescale_size(1500, 2000, 1333, 800), (800, 1067));
    assert_eq!(rescale_size(4000, 1000, 1333, 800), (1333, 333));
    assert_eq!(rescale_size(640, 480, 1333, 800), (1067, 800));
}
