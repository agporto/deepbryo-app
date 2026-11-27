//! The "automated filtering" classifier of the original app: an XGBoost
//! model that predicts, from an object's shape, whether a detection is a
//! clean, unoccluded structure.  The trees are converted from the app's
//! pickle by `tools/convert_autofilter.py` and embedded in the binary.

use std::io::Read;

use anyhow::{bail, Context, Result};
use serde::Deserialize;

use crate::geometry::ShapeStats;

static EMBEDDED: &[u8] = include_bytes!("../assets/autofilter.json.gz");

#[derive(Deserialize)]
struct RawTree {
    left: Vec<i32>,
    right: Vec<i32>,
    feature: Vec<u32>,
    value: Vec<f32>,
    default_left: Vec<u8>,
}

#[derive(Deserialize)]
struct RawModel {
    format: u32,
    objective: String,
    base_score: f64,
    features: Vec<String>,
    trees: Vec<RawTree>,
}

struct Tree {
    left: Vec<i32>,
    right: Vec<i32>,
    feature: Vec<u32>,
    value: Vec<f32>,
    default_left: Vec<bool>,
}

/// Gradient-boosted trees with a logistic objective.
pub struct AutoFilter {
    trees: Vec<Tree>,
    base_margin: f32,
    num_features: usize,
}

/// Number of inputs of the DeepBryo filter model.
pub const NUM_FEATURES: usize = 15;

impl AutoFilter {
    /// The filter shipped with DeepBryo.
    pub fn embedded() -> Result<Self> {
        let mut json = Vec::new();
        flate2::read::GzDecoder::new(EMBEDDED)
            .read_to_end(&mut json)
            .context("embedded auto-filter is corrupt")?;
        Self::from_json(&json)
    }

    pub fn from_json(json: &[u8]) -> Result<Self> {
        let raw: RawModel = serde_json::from_slice(json).context("invalid auto-filter model")?;
        if raw.format != 1 || raw.objective != "binary:logistic" {
            bail!(
                "unsupported auto-filter model (format {}, objective {})",
                raw.format,
                raw.objective
            );
        }
        let num_features = raw.features.len();
        let mut trees = Vec::with_capacity(raw.trees.len());
        for t in raw.trees {
            let n = t.left.len();
            if t.right.len() != n || t.feature.len() != n || t.value.len() != n || t.default_left.len() != n || n == 0 {
                bail!("malformed tree in auto-filter model");
            }
            for i in 0..n {
                let (l, r) = (t.left[i], t.right[i]);
                let leaf = l < 0;
                if !leaf && (l as usize >= n || r < 0 || r as usize >= n || t.feature[i] as usize >= num_features) {
                    bail!("malformed tree in auto-filter model");
                }
            }
            trees.push(Tree {
                left: t.left,
                right: t.right,
                feature: t.feature,
                value: t.value,
                default_left: t.default_left.into_iter().map(|d| d != 0).collect(),
            });
        }
        let p = raw.base_score.clamp(1e-7, 1.0 - 1e-7);
        Ok(AutoFilter {
            trees,
            base_margin: (p / (1.0 - p)).ln() as f32,
            num_features,
        })
    }

    pub fn num_features(&self) -> usize {
        self.num_features
    }

    /// Probability of the positive class (label 1).
    pub fn predict_p1(&self, x: &[f32]) -> f32 {
        assert_eq!(x.len(), self.num_features);
        let mut margin = self.base_margin;
        for t in &self.trees {
            let mut i = 0usize;
            while t.left[i] >= 0 {
                let v = x[t.feature[i] as usize];
                let go_left = if v.is_nan() { t.default_left[i] } else { v < t.value[i] };
                i = if go_left {
                    t.left[i] as usize
                } else {
                    t.right[i] as usize
                };
            }
            margin += t.value[i];
        }
        1.0 / (1.0 + (-margin).exp())
    }

    /// `predict_proba(x)[0][0]` of the original code: the probability of
    /// label 0, which the app compares against the strictness slider.
    pub fn predict_p0(&self, x: &[f32]) -> f32 {
        1.0 - self.predict_p1(x)
    }
}

/// The feature vector `autocondition` builds for one object.
///
/// `class_id` is the 0-based class index, `image_w/h` the size of the image,
/// and `bbox` the tight `[x, y, w, h]` box of the mask.
pub fn features(class_id: usize, s: &ShapeStats, image_w: u32, image_h: u32, bbox: [u32; 4]) -> [f32; NUM_FEATURES] {
    [
        class_id as f32,
        s.area as f32,
        s.perimeter as f32,
        s.solidity as f32,
        s.circularity as f32,
        (s.minor_axis() as f64 / s.major_axis() as f64) as f32,
        image_h as f32,
        image_w as f32,
        s.angle,
        s.center_x as f32,
        s.center_y as f32,
        bbox[0] as f32,
        bbox[1] as f32,
        bbox[2] as f32,
        bbox[3] as f32,
    ]
}
