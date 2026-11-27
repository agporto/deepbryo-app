//! The application logic of `app.py`: filtering detections, the optional
//! automated filter, and the measurement table.

use anyhow::Result;
use image::RgbImage;
use rayon::prelude::*;

use crate::autofilter::{self, AutoFilter};
use crate::detect::BBox;
use crate::engine::{Detections, Engine};
use crate::geometry::{self, ShapeStats};
use crate::imgproc;
use crate::mask::Mask;

/// The sidebar settings that decide which detections are kept.
#[derive(Debug, Clone, PartialEq)]
pub struct FilterSettings {
    /// `None` = all classes, otherwise the 0-based class index.
    pub class: Option<usize>,
    /// Classes (0-based) to leave out; lets several classes be shown at once.
    pub hidden_classes: Vec<usize>,
    /// Minimum confidence.
    pub confidence: f32,
    /// Minimum distance from the image border: left, top, right, bottom (px).
    pub padding: [f32; 4],
    /// Apply the automated (XGBoost) filter.
    pub autofilter: bool,
    /// Strictness of the automated filter, 0..1.
    pub strictness: f32,
}

impl Default for FilterSettings {
    fn default() -> Self {
        FilterSettings {
            class: None,
            hidden_classes: Vec::new(),
            confidence: 0.5,
            padding: [0.0; 4],
            autofilter: false,
            strictness: 0.5,
        }
    }
}

/// `condition()` in app.py: true if the detection must be removed.
#[inline]
fn border_or_confidence_reject(b: &BBox, score: f32, img_w: f32, img_h: f32, pad: &[f32; 4], confidence: f32) -> bool {
    b[0] < pad[0] || b[1] < pad[1] || b[2] > (img_w - pad[2]) || b[3] > (img_h - pad[3]) || score < confidence
}

/// One object that passed the filters.
#[derive(Debug, Clone)]
pub struct Object {
    /// Running number over the kept objects, as drawn by "Add structure ID"
    /// and used as the table index in the original app.
    pub id: usize,
    /// Index into [`Detections::items`].
    pub det: usize,
    pub class_id: usize,
    pub bbox: BBox,
    pub score: f32,
    /// `None` if the outline is degenerate (the Python app raises an error
    /// for such masks); these objects are left out of the table.
    pub stats: Option<ShapeStats>,
}

/// Detections of one image together with cached per-object measurements.
pub struct Analysis {
    pub dets: Detections,
    stats: Vec<Option<Option<ShapeStats>>>,
    p0: Vec<Option<f32>>,
}

impl Analysis {
    /// Equalise the image like the app does and run detection.
    /// Returns the analysis and the equalised image (the one the app shows).
    pub fn run(engine: &Engine, img: &RgbImage) -> Result<(Analysis, RgbImage)> {
        let eq = imgproc::equalize_value(img);
        let dets = engine.detect(&eq)?;
        Ok((Analysis::new(dets), eq))
    }

    pub fn new(dets: Detections) -> Self {
        let n = dets.items.len();
        Analysis {
            dets,
            stats: vec![None; n],
            p0: vec![None; n],
        }
    }

    pub fn mask(&self, det: usize) -> Option<&Mask> {
        self.dets.masks.get(det).and_then(|m| m.as_ref())
    }

    fn ensure_stats(&mut self, indices: &[usize]) {
        let todo: Vec<usize> = indices.iter().copied().filter(|&i| self.stats[i].is_none()).collect();
        let masks = &self.dets.masks;
        let computed: Vec<(usize, Option<ShapeStats>)> = todo
            .par_iter()
            .map(|&i| (i, masks[i].as_ref().and_then(geometry::mask_stats)))
            .collect();
        for (i, s) in computed {
            self.stats[i] = Some(s);
        }
    }

    /// Apply the filters (`filter_border` and `filter_by_occlusion` of the
    /// app) and return the kept objects in the app's order: by class, then
    /// by descending confidence.
    pub fn select(&mut self, engine: &Engine, filter: &FilterSettings, auto: &AutoFilter) -> Result<Vec<Object>> {
        let (w, h) = (self.dets.width as f32, self.dets.height as f32);
        let mut kept: Vec<usize> = self
            .dets
            .items
            .iter()
            .enumerate()
            .filter(|(_, d)| {
                filter.class.is_none_or(|c| c == d.class_id) && !filter.hidden_classes.contains(&d.class_id)
            })
            .filter(|(_, d)| !border_or_confidence_reject(&d.bbox, d.score, w, h, &filter.padding, filter.confidence))
            .map(|(i, _)| i)
            .collect();
        engine.compute_masks(&mut self.dets, &kept)?;
        self.ensure_stats(&kept);

        if filter.autofilter {
            for &i in &kept {
                if self.p0[i].is_none() {
                    if let (Some(Some(s)), Some(m)) = (&self.stats[i], &self.dets.masks[i]) {
                        let d = &self.dets.items[i];
                        let x = autofilter::features(d.class_id, s, self.dets.width, self.dets.height, m.tight_bbox());
                        self.p0[i] = Some(auto.predict_p0(&x));
                    }
                }
            }
            // objects without a measurable outline cannot be assessed; the
            // filter removes them
            // app.py removes an object when `p0 > strictness`
            #[allow(clippy::neg_cmp_op_on_partial_ord)]
            kept.retain(|&i| self.p0[i].is_some_and(|p| !(p > filter.strictness)));
        }

        Ok(kept
            .into_iter()
            .enumerate()
            .map(|(id, i)| {
                let d = &self.dets.items[i];
                Object {
                    id,
                    det: i,
                    class_id: d.class_id,
                    bbox: d.bbox,
                    score: d.score,
                    stats: self.stats[i].flatten(),
                }
            })
            .collect())
    }
}

/// One line of the output table (`summarize()` in app.py).
#[derive(Debug, Clone)]
pub struct Row {
    pub id: usize,
    pub image_id: String,
    pub category: String,
    pub bbox_width: f64,
    pub bbox_height: f64,
    pub area: f64,
    pub perimeter: f64,
    pub solidity: f64,
    pub circularity: f64,
    pub eccentricity: f64,
    pub major_axis: f64,
    pub minor_axis: f64,
    pub angle: f64,
    pub center_x: i64,
    pub center_y: i64,
    pub hu: [f64; 7],
    pub confidence: f32,
    pub unit: &'static str,
}

/// Build the table. `scale` is the number of pixels per micrometre (as set
/// with the two-point scale tool, or `--scale` on the command line); with a
/// scale, lengths are reported in mm and areas in mm², otherwise in pixels.
/// Objects whose id is in `excluded` are left out ("Remove object from
/// output by ID").
pub fn summarize(
    objects: &[Object],
    classes: &[String],
    image_id: &str,
    scale: Option<f64>,
    excluded: &[usize],
) -> Vec<Row> {
    let numerator = match scale {
        Some(s) => s * 1000.0,
        None => 1.0,
    };
    let mut rows = Vec::new();
    for o in objects {
        if excluded.contains(&o.id) {
            continue;
        }
        let Some(s) = &o.stats else { continue };
        let (d1, d2) = (s.d1 as f64, s.d2 as f64);
        rows.push(Row {
            id: o.id,
            image_id: image_id.to_string(),
            category: classes
                .get(o.class_id)
                .cloned()
                .unwrap_or_else(|| format!("class {}", o.class_id)),
            bbox_width: (o.bbox[2] - o.bbox[0]) as f64 / numerator,
            bbox_height: (o.bbox[3] - o.bbox[1]) as f64 / numerator,
            area: s.area / (numerator * numerator),
            perimeter: s.perimeter / numerator,
            solidity: s.solidity,
            circularity: s.circularity,
            eccentricity: d1.min(d2) / d1.max(d2),
            major_axis: d1.max(d2) / numerator,
            minor_axis: d1.min(d2) / numerator,
            angle: s.angle as f64,
            center_x: s.center_x,
            center_y: s.center_y,
            hu: s.hu,
            confidence: o.score,
            unit: if scale.is_some() { "mm" } else { "pixels" },
        });
    }
    rows
}

pub const CSV_HEADER: &str = ",image_id,category,width(bbox),height(bbox),area,perimeter,solidity,circularity,eccentricity,majorAxis,minorAxis,angle,center_x,center_y,hu1,hu2,hu3,hu4,hu5,hu6,hu7,confidence,unit";

/// Format a float the way Python's `repr` (and therefore pandas' `to_csv`)
/// does: shortest digits that round-trip, exponent form outside 1e-4..1e16.
pub fn py_float(v: f64) -> String {
    if let Some(s) = special(v) {
        return s;
    }
    layout_repr(&format!("{:e}", v), &format!("{:.60e}", v))
}

/// Same for a single-precision value (numpy prints `float32` columns with
/// the shortest digits that round-trip as `float32`).
pub fn py_float32(v: f32) -> String {
    if let Some(s) = special(v as f64) {
        return s;
    }
    layout_repr(&format!("{:e}", v), &format!("{:.60e}", v))
}

fn special(v: f64) -> Option<String> {
    if v.is_nan() {
        Some(String::new()) // pandas writes missing values as empty fields
    } else if v.is_infinite() {
        Some(if v > 0.0 { "inf".into() } else { "-inf".into() })
    } else if v == 0.0 {
        Some(if v.is_sign_negative() {
            "-0.0".into()
        } else {
            "0.0".into()
        })
    } else {
        None
    }
}

fn split_sci(sci: &str) -> (bool, String, i32) {
    let (mant, exp) = sci.split_once('e').unwrap();
    (
        mant.starts_with('-'),
        mant.chars().filter(|c| c.is_ascii_digit()).collect(),
        exp.parse().unwrap(),
    )
}

/// Turn Rust's shortest scientific notation (`1.2345e-7`) into Python's
/// layout.  `exact` is the exact decimal expansion of the same value: when
/// the value lies exactly half-way between two shortest candidates, Python
/// picks the one ending in an even digit and Rust the upper one.
fn layout_repr(shortest: &str, exact: &str) -> String {
    let (neg, mut digits, exp) = split_sci(shortest);
    let (_, exact_digits, exact_exp) = split_sci(exact);
    let exact_digits = exact_digits.trim_end_matches('0');
    let n = digits.len();
    if exact_exp == exp && exact_digits.len() == n + 1 && exact_digits.ends_with('5') {
        let lower = &exact_digits[..n];
        let last = lower.as_bytes()[n - 1] - b'0';
        if last.is_multiple_of(2) {
            digits = lower.to_string();
        } else if last < 9 {
            let mut d = lower.as_bytes().to_vec();
            d[n - 1] += 1;
            digits = String::from_utf8(d).unwrap();
        }
    }

    if !(-4..16).contains(&exp) {
        let sign = if exp < 0 { '-' } else { '+' };
        let mant = if digits.len() > 1 {
            format!("{}.{}", &digits[..1], &digits[1..])
        } else {
            digits.clone()
        };
        return format!("{}{mant}e{sign}{:02}", if neg { "-" } else { "" }, exp.abs());
    }
    let mut out = String::new();
    if neg {
        out.push('-');
    }
    if exp < 0 {
        out.push_str("0.");
        for _ in 0..(-exp - 1) {
            out.push('0');
        }
        out.push_str(&digits);
    } else {
        let int_len = exp as usize + 1;
        if digits.len() <= int_len {
            out.push_str(&digits);
            for _ in 0..(int_len - digits.len()) {
                out.push('0');
            }
            out.push_str(".0");
        } else {
            out.push_str(&digits[..int_len]);
            out.push('.');
            out.push_str(&digits[int_len..]);
        }
    }
    out
}

fn csv_field(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

/// The table as CSV, in the layout pandas' `DataFrame.to_csv()` produces for
/// the original app (first column = object id, no header name).
pub fn to_csv(rows: &[Row]) -> String {
    let mut out = String::with_capacity(64 + rows.len() * 320);
    out.push_str(CSV_HEADER);
    out.push('\n');
    for r in rows {
        let mut f: Vec<String> = vec![
            r.id.to_string(),
            csv_field(&r.image_id),
            csv_field(&r.category),
            py_float(r.bbox_width),
            py_float(r.bbox_height),
            py_float(r.area),
            py_float(r.perimeter),
            py_float(r.solidity),
            py_float(r.circularity),
            py_float(r.eccentricity),
            py_float(r.major_axis),
            py_float(r.minor_axis),
            py_float(r.angle),
            r.center_x.to_string(),
            r.center_y.to_string(),
        ];
        f.extend(r.hu.iter().map(|&h| py_float(h)));
        f.push(py_float32(r.confidence));
        f.push(r.unit.to_string());
        out.push_str(&f.join(","));
        out.push('\n');
    }
    out
}

/// Pixels per micrometre from two points clicked on a scale bar of known
/// length (the "Set image scale using two points" tool).
pub fn scale_from_points(a: (f64, f64), b: (f64, f64), length_um: f64) -> Option<f64> {
    let d = ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt();
    if length_um > 0.0 && d > 0.0 {
        Some(d / length_um)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::excessive_precision)] // the literals are exact binary values on purpose
    fn python_float_repr() {
        let cases: &[(f64, &str)] = &[
            (1.0, "1.0"),
            (0.5, "0.5"),
            (123.456, "123.456"),
            (1e-5, "1e-05"),
            (1.5e-7, "1.5e-07"),
            (0.0001, "0.0001"),
            (0.00012345, "0.00012345"),
            (1e16, "1e+16"),
            (1234567890123456.0, "1234567890123456.0"),
            (-2.5e-10, "-2.5e-10"),
            (100.0, "100.0"),
            (0.1 + 0.2, "0.30000000000000004"),
            (0.987654328346252_4, "0.9876543283462524"),
            (1e100, "1e+100"),
            (-0.75, "-0.75"),
            // exactly half-way between two 16-digit candidates: Python rounds to even
            (74.237457275390625, "74.23745727539062"),
            (103.673248291015625, "103.67324829101562"),
            (174.532257080078125, "174.53225708007812"),
        ];
        for (v, e) in cases {
            assert_eq!(&py_float(*v), e, "{v}");
        }
        assert_eq!(py_float32(0.4098074), "0.4098074");
        assert_eq!(py_float32(1.0), "1.0");
        assert_eq!(py_float32(0.05), "0.05");
        assert_eq!(py_float32(3.0e-5), "3e-05");
    }

    #[test]
    fn reject_rule() {
        let b = [10.0, 10.0, 90.0, 90.0];
        let pad0 = [0.0; 4];
        assert!(!border_or_confidence_reject(&b, 0.6, 100.0, 100.0, &pad0, 0.5));
        assert!(border_or_confidence_reject(&b, 0.4, 100.0, 100.0, &pad0, 0.5));
        assert!(border_or_confidence_reject(
            &b,
            0.9,
            100.0,
            100.0,
            &[11.0, 0.0, 0.0, 0.0],
            0.5
        ));
        assert!(border_or_confidence_reject(
            &b,
            0.9,
            100.0,
            100.0,
            &[0.0, 0.0, 11.0, 0.0],
            0.5
        ));
        assert!(!border_or_confidence_reject(
            &b,
            0.9,
            100.0,
            100.0,
            &[10.0, 10.0, 10.0, 10.0],
            0.5
        ));
    }

    #[test]
    fn scale_tool() {
        // 300 px for a 100 um bar = 3 px per um
        assert_eq!(scale_from_points((0.0, 0.0), (180.0, 240.0), 100.0), Some(3.0));
        assert_eq!(scale_from_points((0.0, 0.0), (0.0, 0.0), 100.0), None);
    }
}
