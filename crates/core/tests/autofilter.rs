//! The embedded tree model against XGBoost 1.5.2's own predictions
//! (tools/convert_autofilter.py --fixtures).

mod common;

use deepbryo_core::AutoFilter;

#[test]
fn predictions_match_xgboost() {
    let fx = common::read_json("autofilter.json");
    let model = AutoFilter::embedded().unwrap();
    assert_eq!(model.num_features(), 15);
    let xs = fx["x"].as_array().unwrap();
    let ps = fx["p0"].as_array().unwrap();
    assert!(xs.len() >= 100);
    let mut worst = 0f32;
    for (x, p) in xs.iter().zip(ps) {
        let x: Vec<f32> = x
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let got = model.predict_p0(&x);
        worst = worst.max((got - p.as_f64().unwrap() as f32).abs());
    }
    assert!(worst < 2e-6, "largest difference from XGBoost: {worst}");
}
