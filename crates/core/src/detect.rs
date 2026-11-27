//! The parts of Mask R-CNN that sit between the neural network graphs:
//! anchors, box decoding, non-maximum suppression, RoIAlign and mask pasting.
//!
//! Each function mirrors the mmdetection 2.11 / mmcv 1.4 code the original
//! DeepBryo runs (file and function names are given in the comments) and uses
//! single precision in the same places, so that results agree with it.

use rayon::prelude::*;

use crate::mask::Mask;

pub type BBox = [f32; 4]; // x1, y1, x2, y2

/// A box with a score.
#[derive(Debug, Clone, Copy)]
pub struct Scored {
    pub bbox: BBox,
    pub score: f32,
}

/// `AnchorGenerator.gen_single_level_base_anchors` for one stride.
pub fn base_anchors(stride: u32, scale: f32, ratios: &[f32]) -> Vec<BBox> {
    let base = stride as f32;
    ratios
        .iter()
        .map(|&r| {
            let h_ratio = r.sqrt();
            let w_ratio = 1.0 / h_ratio;
            let ws = base * w_ratio * scale;
            let hs = base * h_ratio * scale;
            [-0.5 * ws, -0.5 * hs, 0.5 * ws, 0.5 * hs]
        })
        .collect()
}

/// `delta2bbox` (mmdet/core/bbox/coder/delta_xywh_bbox_coder.py) for one box,
/// clipped to `[0, max_w] x [0, max_h]`.
#[inline]
pub fn delta2bbox(roi: BBox, delta: [f32; 4], stds: [f32; 4], max_w: f32, max_h: f32) -> BBox {
    // wh_ratio_clip = 16/1000
    const MAX_RATIO: f32 = 4.135_166_6;
    let dx = delta[0] * stds[0];
    let dy = delta[1] * stds[1];
    let dw = (delta[2] * stds[2]).clamp(-MAX_RATIO, MAX_RATIO);
    let dh = (delta[3] * stds[3]).clamp(-MAX_RATIO, MAX_RATIO);
    let px = (roi[0] + roi[2]) * 0.5;
    let py = (roi[1] + roi[3]) * 0.5;
    let pw = roi[2] - roi[0];
    let ph = roi[3] - roi[1];
    let gw = pw * dw.exp();
    let gh = ph * dh.exp();
    let gx = px + pw * dx;
    let gy = py + ph * dy;
    let clip = |v: f32, max: f32| {
        // torch.where(b < 0, 0, b); torch.where(b > max, max, b)
        let v = if v < 0.0 { 0.0 } else { v };
        if v > max {
            max
        } else {
            v
        }
    };
    [
        clip(gx - gw * 0.5, max_w),
        clip(gy - gh * 0.5, max_h),
        clip(gx + gw * 0.5, max_w),
        clip(gy + gh * 0.5, max_h),
    ]
}

/// Greedy NMS, `mmcv.ops.nms` with `offset=0`.  Returns the indices of the
/// kept boxes in descending score order.
pub fn nms(boxes: &[BBox], scores: &[f32], iou_threshold: f32) -> Vec<usize> {
    let n = boxes.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    let areas: Vec<f32> = boxes.iter().map(|b| (b[2] - b[0]) * (b[3] - b[1])).collect();
    let mut alive = vec![true; n];
    let mut keep = Vec::new();
    for oi in 0..n {
        if !alive[oi] {
            continue;
        }
        let i = order[oi];
        keep.push(i);
        let bi = boxes[i];
        let iarea = areas[i];
        for oj in (oi + 1)..n {
            if !alive[oj] {
                continue;
            }
            let j = order[oj];
            let bj = boxes[j];
            let w = (bi[2].min(bj[2]) - bi[0].max(bj[0])).max(0.0);
            let h = (bi[3].min(bj[3]) - bi[1].max(bj[1])).max(0.0);
            let inter = w * h;
            let ovr = inter / (iarea + areas[j] - inter);
            if ovr > iou_threshold {
                alive[oj] = false;
            }
        }
    }
    keep
}

/// Settings of the region proposal stage (`test_cfg.rpn` and the anchor
/// generator of the model config).
#[derive(Debug, Clone)]
pub struct RpnConfig {
    pub strides: Vec<u32>,
    pub anchor_scale: f32,
    pub anchor_ratios: Vec<f32>,
    pub nms_pre: usize,
    pub max_per_img: usize,
    pub nms_iou: f32,
}

/// `RPNHead._get_bboxes`: turn the RPN outputs into proposals.
///
/// `scores` (sigmoid) and `deltas` hold all levels back to back, in
/// (row, column, anchor) order inside a level. `level_sizes` are the feature
/// map sizes `(h, w)` per level; `img_w/h` the resized image size.
pub fn rpn_proposals(
    scores: &[f32],
    deltas: &[f32],
    level_sizes: &[(usize, usize)],
    cfg: &RpnConfig,
    img_w: f32,
    img_h: f32,
) -> Vec<Scored> {
    let na = cfg.anchor_ratios.len();
    let mut offsets = Vec::with_capacity(level_sizes.len());
    let mut off = 0usize;
    for &(h, w) in level_sizes {
        offsets.push(off);
        off += h * w * na;
    }
    assert_eq!(off, scores.len(), "RPN output size does not match the feature maps");
    assert_eq!(off * 4, deltas.len());

    let per_level: Vec<Vec<Scored>> = (0..level_sizes.len())
        .into_par_iter()
        .map(|lvl| {
            let (h, w) = level_sizes[lvl];
            let n = h * w * na;
            let sc = &scores[offsets[lvl]..offsets[lvl] + n];
            let dl = &deltas[offsets[lvl] * 4..(offsets[lvl] + n) * 4];
            let stride = cfg.strides[lvl];
            let base = base_anchors(stride, cfg.anchor_scale, &cfg.anchor_ratios);

            let mut idx: Vec<u32> = (0..n as u32).collect();
            let by_score = |a: &u32, b: &u32| sc[*b as usize].total_cmp(&sc[*a as usize]).then(a.cmp(b));
            if n > cfg.nms_pre {
                idx.select_nth_unstable_by(cfg.nms_pre, by_score);
                idx.truncate(cfg.nms_pre);
            }
            idx.sort_unstable_by(by_score);

            let mut boxes = Vec::with_capacity(idx.len());
            let mut sel = Vec::with_capacity(idx.len());
            for &i in &idx {
                let i = i as usize;
                let a = i % na;
                let cell = i / na;
                let sx = ((cell % w) as u32 * stride) as f32;
                let sy = ((cell / w) as u32 * stride) as f32;
                let anchor = [base[a][0] + sx, base[a][1] + sy, base[a][2] + sx, base[a][3] + sy];
                let d = [dl[i * 4], dl[i * 4 + 1], dl[i * 4 + 2], dl[i * 4 + 3]];
                boxes.push(delta2bbox(anchor, d, [1.0; 4], img_w, img_h));
                sel.push(sc[i]);
            }
            nms(&boxes, &sel, cfg.nms_iou)
                .into_iter()
                .map(|k| Scored {
                    bbox: boxes[k],
                    score: sel[k],
                })
                .collect()
        })
        .collect();

    let mut all: Vec<Scored> = per_level.into_iter().flatten().collect();
    // stable sort keeps the level order for equal scores
    all.sort_by(|a, b| b.score.total_cmp(&a.score));
    all.truncate(cfg.max_per_img);
    all
}

/// `SingleRoIExtractor.map_roi_levels`.
#[inline]
pub fn roi_level(b: &BBox, finest_scale: f32, num_levels: usize) -> usize {
    let scale = ((b[2] - b[0]) * (b[3] - b[1])).sqrt();
    let lvl = (scale / finest_scale + 1e-6).log2().floor();
    if lvl.is_nan() {
        return 0;
    }
    lvl.clamp(0.0, (num_levels - 1) as f32) as usize
}

/// One feature map in NCHW layout with N = 1.
#[derive(Debug, Clone)]
pub struct FeatureMap {
    pub c: usize,
    pub h: usize,
    pub w: usize,
    pub data: Vec<f32>,
}

/// Interpolation weights of one output bin along one axis.
fn axis_weights(start: f32, bin: f32, grid: i32, pooled: usize, size: usize) -> Vec<Vec<(usize, f32)>> {
    let mut out = Vec::with_capacity(pooled);
    for p in 0..pooled {
        let mut taps: Vec<(usize, f32)> = Vec::with_capacity(2 * grid.max(0) as usize);
        for i in 0..grid {
            let mut v = start + p as f32 * bin + (i as f32 + 0.5) * bin / grid as f32;
            if v < -1.0 || v > size as f32 {
                continue;
            }
            if v <= 0.0 {
                v = 0.0;
            }
            let mut low = v as usize;
            let high;
            if low >= size - 1 {
                low = size - 1;
                high = size - 1;
                v = low as f32;
            } else {
                high = low + 1;
            }
            let l = v - low as f32;
            let hgh = 1.0 - l;
            taps.push((low, hgh));
            taps.push((high, l));
        }
        out.push(taps);
    }
    out
}

/// `mmcv.ops.RoIAlign(output_size, sampling_ratio=0, aligned=True)` average
/// pooling of one RoI.  `dst` receives `c * out * out` values (CHW).
///
/// Bilinear weights are separable, so rows and columns are handled one after
/// the other instead of sample by sample.
pub fn roi_align(feat: &FeatureMap, roi: &BBox, spatial_scale: f32, out: usize, dst: &mut [f32]) {
    debug_assert_eq!(dst.len(), feat.c * out * out);
    let start_w = roi[0] * spatial_scale - 0.5;
    let start_h = roi[1] * spatial_scale - 0.5;
    let end_w = roi[2] * spatial_scale - 0.5;
    let end_h = roi[3] * spatial_scale - 0.5;
    let roi_w = end_w - start_w;
    let roi_h = end_h - start_h;
    let bin_h = roi_h / out as f32;
    let bin_w = roi_w / out as f32;
    let grid_h = (roi_h / out as f32).ceil() as i32;
    let grid_w = (roi_w / out as f32).ceil() as i32;
    if grid_h <= 0 || grid_w <= 0 || !roi_w.is_finite() || !roi_h.is_finite() {
        dst.fill(0.0);
        return;
    }
    let inv_count = 1.0 / (grid_h * grid_w).max(1) as f32;
    let wy = axis_weights(start_h, bin_h, grid_h, out, feat.h);
    let wx = axis_weights(start_w, bin_w, grid_w, out, feat.w);

    // column span touched by any output bin
    let (mut c0, mut c1) = (usize::MAX, 0usize);
    for taps in &wx {
        for &(c, _) in taps {
            c0 = c0.min(c);
            c1 = c1.max(c);
        }
    }
    if c0 == usize::MAX {
        dst.fill(0.0);
        return;
    }
    let span = c1 - c0 + 1;
    let plane = feat.h * feat.w;
    let mut tmp = vec![0f32; span];
    for ch in 0..feat.c {
        let f = &feat.data[ch * plane..(ch + 1) * plane];
        for (ph, ytaps) in wy.iter().enumerate() {
            tmp.fill(0.0);
            for &(r, wgt) in ytaps {
                let row = &f[r * feat.w + c0..r * feat.w + c0 + span];
                for (t, &v) in tmp.iter_mut().zip(row) {
                    *t += wgt * v;
                }
            }
            for (pw, xtaps) in wx.iter().enumerate() {
                let mut acc = 0f32;
                for &(c, wgt) in xtaps {
                    acc += wgt * tmp[c - c0];
                }
                dst[(ch * out + ph) * out + pw] = acc * inv_count;
            }
        }
    }
}

/// RoI features for a list of boxes (`SingleRoIExtractor.forward`), returned
/// as one `n x c x out x out` buffer.
pub fn extract_roi_features(
    feats: &[FeatureMap],
    strides: &[u32],
    finest_scale: f32,
    rois: &[BBox],
    out: usize,
) -> Vec<f32> {
    let c = feats[0].c;
    let per = c * out * out;
    let mut buf = vec![0f32; rois.len() * per];
    buf.par_chunks_mut(per).zip(rois.par_iter()).for_each(|(dst, roi)| {
        let lvl = roi_level(roi, finest_scale, feats.len());
        roi_align(&feats[lvl], roi, 1.0 / strides[lvl] as f32, out, dst);
    });
    buf
}

/// Settings of the box/mask stage (`test_cfg.rcnn` and the RoI head config).
#[derive(Debug, Clone)]
pub struct RcnnConfig {
    pub roi_strides: Vec<u32>,
    pub finest_scale: f32,
    pub bbox_stds: [f32; 4],
    pub score_thr: f32,
    pub nms_iou: f32,
    pub max_per_img: usize,
    pub mask_thr: f32,
}

/// A detection before masks are computed.
#[derive(Debug, Clone, Copy)]
pub struct RawDetection {
    pub class_id: usize,
    /// Box in original image coordinates.
    pub bbox: BBox,
    pub score: f32,
}

/// `BBoxHead.get_bboxes` + `multiclass_nms` + `bbox2result`.
///
/// `scores` is `n x (num_classes + 1)` (softmax, background last) and
/// `deltas` is `n x 4*num_classes`. Returned detections are grouped by class
/// and sorted by descending score inside a class, like mmdet's result lists.
#[allow(clippy::too_many_arguments)]
pub fn bbox_detections(
    rois: &[BBox],
    scores: &[f32],
    deltas: &[f32],
    num_classes: usize,
    cfg: &RcnnConfig,
    img_w: f32,
    img_h: f32,
    scale_w: f32,
    scale_h: f32,
) -> Vec<RawDetection> {
    let n = rois.len();
    assert_eq!(scores.len(), n * (num_classes + 1));
    assert_eq!(deltas.len(), n * num_classes * 4);

    let per_class: Vec<Vec<Scored>> = (0..num_classes)
        .into_par_iter()
        .map(|k| {
            let mut boxes = Vec::new();
            let mut sc = Vec::new();
            for i in 0..n {
                let s = scores[i * (num_classes + 1) + k];
                // mmdet keeps `scores > score_thr`
                #[allow(clippy::neg_cmp_op_on_partial_ord)]
                if !(s > cfg.score_thr) {
                    continue;
                }
                let d = &deltas[(i * num_classes + k) * 4..(i * num_classes + k) * 4 + 4];
                let b = delta2bbox(rois[i], [d[0], d[1], d[2], d[3]], cfg.bbox_stds, img_w, img_h);
                // rescale=True: back to the original image
                boxes.push([b[0] / scale_w, b[1] / scale_h, b[2] / scale_w, b[3] / scale_h]);
                sc.push(s);
            }
            nms(&boxes, &sc, cfg.nms_iou)
                .into_iter()
                .map(|j| Scored {
                    bbox: boxes[j],
                    score: sc[j],
                })
                .collect()
        })
        .collect();

    // keep the best `max_per_img` over all classes
    let mut all: Vec<(usize, Scored)> = per_class
        .into_iter()
        .enumerate()
        .flat_map(|(k, v)| v.into_iter().map(move |s| (k, s)))
        .collect();
    all.sort_by(|a, b| b.1.score.total_cmp(&a.1.score));
    all.truncate(cfg.max_per_img);
    // bbox2result: group by class, keeping the score order
    all.sort_by_key(|(k, _)| *k);
    all.into_iter()
        .map(|(k, s)| RawDetection {
            class_id: k,
            bbox: s.bbox,
            score: s.score,
        })
        .collect()
}

/// `_do_paste_mask` + thresholding (`FCNMaskHead.get_seg_masks`): resample a
/// `size x size` mask probability map into its box in the image.
pub fn paste_mask(prob: &[f32], size: usize, bbox: &BBox, img_w: u32, img_h: u32, thr: f32) -> Mask {
    debug_assert_eq!(prob.len(), size * size);
    let [x0, y0, x1, y1] = *bbox;
    if ![x0, y0, x1, y1].iter().all(|v| v.is_finite()) {
        return Mask::empty();
    }
    let x0i = (x0.floor() - 1.0).max(0.0) as i64;
    let y0i = (y0.floor() - 1.0).max(0.0) as i64;
    let x1i = (x1.ceil() + 1.0).min(img_w as f32) as i64;
    let y1i = (y1.ceil() + 1.0).min(img_h as f32) as i64;
    if x1i <= x0i || y1i <= y0i {
        return Mask::empty();
    }
    let (w, h) = ((x1i - x0i) as usize, (y1i - y0i) as usize);

    // per-axis source index and weights (grid_sample, bilinear, zeros padding,
    // align_corners=False)
    let axis = |i0: i64, n: usize, lo: f32, hi: f32| -> Vec<(i64, f32, f32)> {
        (0..n)
            .map(|k| {
                let mut g = ((i0 + k as i64) as f32 + 0.5 - lo) / (hi - lo) * 2.0 - 1.0;
                if g.is_infinite() {
                    g = 0.0;
                }
                let s = ((g + 1.0) * size as f32 - 1.0) / 2.0;
                if s.is_nan() {
                    return (i64::MIN / 2, 0.0, 0.0);
                }
                let f = s.floor();
                (f as i64, (f + 1.0) - s, s - f)
            })
            .collect()
    };
    let xs = axis(x0i, w, x0, x1);
    let ys = axis(y0i, h, y0, y1);
    let at = |ix: i64, iy: i64| -> f32 {
        if ix < 0 || iy < 0 || ix >= size as i64 || iy >= size as i64 {
            0.0
        } else {
            prob[iy as usize * size + ix as usize]
        }
    };
    let mut data = vec![0u8; w * h];
    for (j, &(iy, wy0, wy1)) in ys.iter().enumerate() {
        for (i, &(ix, wx0, wx1)) in xs.iter().enumerate() {
            let v = at(ix, iy) * wx0 * wy0
                + at(ix + 1, iy) * wx1 * wy0
                + at(ix, iy + 1) * wx0 * wy1
                + at(ix + 1, iy + 1) * wx1 * wy1;
            data[j * w + i] = (v >= thr) as u8;
        }
    }
    Mask {
        x0: x0i as u32,
        y0: y0i as u32,
        w: w as u32,
        h: h as u32,
        data,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anchors_match_mmdet() {
        // AnchorGenerator(strides=[4], ratios=[0.5, 1, 2], scales=[8])
        let a = base_anchors(4, 8.0, &[0.5, 1.0, 2.0]);
        let expect = [
            [-22.627417, -11.313708, 22.627417, 11.313708],
            [-16.0, -16.0, 16.0, 16.0],
            [-11.313708, -22.627417, 11.313708, 22.627417],
        ];
        for (x, e) in a.iter().zip(expect) {
            for k in 0..4 {
                assert!((x[k] - e[k]).abs() < 1e-4, "{x:?} vs {e:?}");
            }
        }
    }

    #[test]
    fn delta2bbox_docstring_example() {
        // example from mmdet's delta2bbox docstring, max_shape=(32, 32)
        let cases = [
            ([0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]),
            (
                [0.0, 0.0, 1.0, 1.0],
                [1.0, 1.0, 1.0, 1.0],
                [0.1409, 0.1409, 2.8591, 2.8591],
            ),
            (
                [0.0, 0.0, 1.0, 1.0],
                [0.0, 0.0, 2.0, -1.0],
                [0.0, 0.3161, 4.1945, 0.6839],
            ),
            ([5.0, 5.0, 5.0, 5.0], [0.7, -1.9, -0.5, 0.3], [5.0, 5.0, 5.0, 5.0]),
        ];
        for (roi, d, e) in cases {
            let b = delta2bbox(roi, d, [1.0; 4], 32.0, 32.0);
            for k in 0..4 {
                assert!((b[k] - e[k]).abs() < 1e-3, "{b:?} vs {e:?}");
            }
        }
    }

    #[test]
    fn nms_suppresses_overlaps() {
        let boxes = [[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0], [20.0, 20.0, 30.0, 30.0]];
        let scores = [0.8, 0.9, 0.7];
        assert_eq!(nms(&boxes, &scores, 0.5), vec![1, 2]);
        assert_eq!(nms(&boxes, &scores, 0.9), vec![1, 0, 2]);
    }

    #[test]
    fn roi_levels() {
        let l = |s: f32| roi_level(&[0.0, 0.0, s, s], 56.0, 4);
        assert_eq!(l(10.0), 0);
        assert_eq!(l(111.0), 0);
        assert_eq!(l(113.0), 1);
        assert_eq!(l(225.0), 2);
        assert_eq!(l(449.0), 3);
        assert_eq!(l(2000.0), 3);
        assert_eq!(l(0.0), 0);
    }

    #[test]
    fn roi_align_constant_map() {
        let feat = FeatureMap {
            c: 2,
            h: 10,
            w: 12,
            data: [vec![3.0; 120], vec![-1.5; 120]].concat(),
        };
        let mut dst = vec![0.0; 2 * 49];
        roi_align(&feat, &[8.0, 8.0, 30.0, 28.0], 0.25, 7, &mut dst);
        assert!(dst[..49].iter().all(|v| (v - 3.0).abs() < 1e-5));
        assert!(dst[49..].iter().all(|v| (v + 1.5).abs() < 1e-5));
    }

    #[test]
    fn paste_full_mask_covers_box() {
        let prob = vec![1.0f32; 28 * 28];
        let m = paste_mask(&prob, 28, &[10.0, 20.0, 50.0, 40.0], 100, 100, 0.5);
        assert_eq!(m.tight_bbox(), [10, 20, 40, 20]);
        assert_eq!(m.area(), 800);
    }
}
