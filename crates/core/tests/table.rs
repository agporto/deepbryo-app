//! The measurement table and its CSV against the original app's
//! `summarize()` + pandas `to_csv()` (tools/dev/make_table_fixture.py).

mod common;

use deepbryo_core::geometry::mask_stats;
use deepbryo_core::pipeline::{summarize, to_csv, Object};

fn objects(fx: &serde_json::Value) -> Vec<Object> {
    let masks = common::read_json("mask_stats.json");
    fx["objects"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(id, o)| {
            let case = &masks["cases"][o["case"].as_u64().unwrap() as usize];
            let mask = common::unpack_mask(
                &case["mask"],
                o["x0"].as_u64().unwrap() as u32,
                o["y0"].as_u64().unwrap() as u32,
            );
            let b: Vec<f32> = o["bbox"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            Object {
                id,
                det: id,
                class_id: o["class_id"].as_u64().unwrap() as usize,
                bbox: [b[0], b[1], b[2], b[3]],
                score: o["score"].as_f64().unwrap() as f32,
                stats: mask_stats(&mask),
            }
        })
        .collect()
}

/// Compare two CSV texts: identical layout and text fields, numbers equal to
/// within the last digits of double precision.
fn assert_csv_eq(ours: &str, theirs: &str, what: &str) {
    if ours == theirs {
        return;
    }
    let (a, b): (Vec<&str>, Vec<&str>) = (ours.lines().collect(), theirs.lines().collect());
    assert_eq!(a.len(), b.len(), "{what}: number of lines");
    for (n, (la, lb)) in a.iter().zip(&b).enumerate() {
        if la == lb {
            continue;
        }
        // the image name contains a quoted comma; split after it
        let split = |l: &str| -> Vec<String> {
            let (head, tail) = l.split_once("\",").unwrap_or(("", l));
            std::iter::once(head.to_string())
                .chain(tail.split(',').map(str::to_string))
                .collect()
        };
        let (fa, fb) = (split(la), split(lb));
        assert_eq!(fa.len(), fb.len(), "{what}: line {n}");
        for (x, y) in fa.iter().zip(&fb) {
            if x == y {
                continue;
            }
            let (vx, vy): (f64, f64) = (x.parse().unwrap_or(f64::NAN), y.parse().unwrap_or(f64::NAN));
            let tol = 1e-9 * vx.abs().max(vy.abs()) + 1e-15;
            assert!(
                (vx - vy).abs() <= tol,
                "{what}: line {n}: '{x}' vs '{y}'\n ours:   {la}\n theirs: {lb}"
            );
        }
    }
}

#[test]
fn csv_matches_pandas() {
    let fx = common::read_json("table.json");
    let classes: Vec<String> = fx["classes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c.as_str().unwrap().to_string())
        .collect();
    let name = fx["image"].as_str().unwrap();
    let objs = objects(&fx);
    assert!(objs.iter().all(|o| o.stats.is_some()));

    let px = to_csv(&summarize(&objs, &classes, name, None, &[]));
    assert_csv_eq(&px, fx["csv_pixels"].as_str().unwrap(), "pixels");
    let exact = px == fx["csv_pixels"].as_str().unwrap();

    let mm = to_csv(&summarize(&objs, &classes, name, Some(2.5), &[]));
    assert_csv_eq(&mm, fx["csv_mm"].as_str().unwrap(), "mm");

    let dropped = to_csv(&summarize(&objs, &classes, name, Some(0.731), &[0, 3, 7]));
    assert_csv_eq(&dropped, fx["csv_mm_dropped"].as_str().unwrap(), "mm with removed ids");

    // A single class: ids restart at 0, as in the app.  The app's selector
    // has "all" at position 0, so its index 3 is the third class (index 2).
    let only3: Vec<Object> = objs
        .iter()
        .filter(|o| o.class_id == 2)
        .cloned()
        .enumerate()
        .map(|(id, mut o)| {
            o.id = id;
            o
        })
        .collect();
    let c3 = to_csv(&summarize(&only3, &classes, name, None, &[]));
    assert_csv_eq(&c3, fx["csv_class3"].as_str().unwrap(), "one class");

    assert!(exact, "the pixel table should be byte-identical to pandas' output");
    assert_eq!(
        mm,
        fx["csv_mm"].as_str().unwrap(),
        "the mm table should be byte-identical to pandas' output"
    );
}
