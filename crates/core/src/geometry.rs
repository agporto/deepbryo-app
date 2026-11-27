//! Shape measurements on binary masks.
//!
//! These are ports of the OpenCV routines the original DeepBryo app calls in
//! `mask_stats` (`findContours`, `contourArea`, `arcLength`, `moments`,
//! `convexHull`, `minAreaRect`, `HuMoments`).  They follow OpenCV 4.6's
//! arithmetic (including where it works in single precision) so that the
//! numbers written to the CSV, and the features fed to the auto-filter, match
//! the Python app.  `tests/geometry.rs` checks them against OpenCV output.

use crate::mask::Mask;

pub type Point = (i32, i32);

/// 8-neighbourhood in OpenCV's chain-code order (0 = east, counter-clockwise
/// on screen: NE, N, NW, W, SW, S, SE).
const DELTAS: [(i32, i32); 8] = [(1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1)];

/// Outer contours of the top-level 8-connected components, as `findContours`
/// with `CHAIN_APPROX_SIMPLE` returns them.  Hole contours and components
/// nested inside a hole are skipped: the app only keeps the contour with the
/// largest area, which is always a top-level outer contour.
/// Coordinates are in full-image pixels.
pub fn outer_contours(mask: &Mask) -> Vec<Vec<Point>> {
    let (w, h) = (mask.w as usize, mask.h as usize);
    if w == 0 || h == 0 {
        return Vec::new();
    }
    // Work image with a one pixel zero border, like OpenCV. 0 = background,
    // 1 = unvisited foreground, other values = visited border pixel.
    let (pw, ph) = (w + 2, h + 2);
    let mut img = vec![0i8; pw * ph];
    for y in 0..h {
        let row = &mask.data[y * w..(y + 1) * w];
        for (x, &v) in row.iter().enumerate() {
            if v != 0 {
                img[(y + 1) * pw + x + 1] = 1;
            }
        }
    }
    // Background reachable from outside (4-connected, the dual of the
    // 8-connected foreground).  Everything else that is 0 is a hole.
    let mut exterior = vec![false; pw * ph];
    let mut stack = vec![0usize];
    exterior[0] = true;
    while let Some(i) = stack.pop() {
        let (x, y) = (i % pw, i / pw);
        let mut visit = |j: usize| {
            if img[j] == 0 && !exterior[j] {
                exterior[j] = true;
                stack.push(j);
            }
        };
        if x > 0 {
            visit(i - 1);
        }
        if x + 1 < pw {
            visit(i + 1);
        }
        if y > 0 {
            visit(i - pw);
        }
        if y + 1 < ph {
            visit(i + pw);
        }
    }

    let step = pw as isize;
    let offs: [isize; 8] = [1, -step + 1, -step, -step - 1, -1, step - 1, step, step + 1];
    let mut contours = Vec::new();
    for y in 1..=h {
        for x in 1..=w {
            let idx = y * pw + x;
            // An untouched foreground pixel with outside background on its
            // left starts the outer border of a new component.
            if img[idx] == 1 && exterior[idx - 1] {
                let pt = (x as i32 - 1 + mask.x0 as i32, y as i32 - 1 + mask.y0 as i32);
                contours.push(trace(&mut img, idx, &offs, pt));
            }
        }
    }
    contours
}

/// Border following, a port of OpenCV's `icvFetchContour` for an outer
/// border with `CHAIN_APPROX_SIMPLE`.
fn trace(img: &mut [i8], i0: usize, offs: &[isize; 8], start: Point) -> Vec<Point> {
    const NBD: i8 = 2;
    let at = |i: usize, s: usize| (i as isize + offs[s & 7]) as usize;
    let mut out = Vec::new();
    let mut pt = start;

    let s_end = 4usize;
    let mut s = 4usize;
    let mut i1;
    loop {
        s = (s + 7) & 7;
        i1 = at(i0, s);
        if img[i1] != 0 || s == s_end {
            break;
        }
    }
    if s == s_end {
        // single pixel
        img[i0] = NBD | -128;
        out.push(pt);
        return out;
    }

    let mut i3 = i0;
    let mut prev_s = s ^ 4;
    loop {
        let s_end = s;
        let mut i4;
        loop {
            s += 1;
            i4 = at(i3, s);
            if img[i4] != 0 {
                break;
            }
        }
        s &= 7;
        // "right" bound check
        if (s.wrapping_sub(1) as u32) < s_end as u32 {
            img[i3] = NBD | -128;
        } else if img[i3] == 1 {
            img[i3] = NBD;
        }
        if s != prev_s {
            out.push(pt);
            prev_s = s;
        }
        pt.0 += DELTAS[s].0;
        pt.1 += DELTAS[s].1;
        if i4 == i0 && i3 == i1 {
            break;
        }
        i3 = i4;
        s = (s + 4) & 7;
    }
    out
}

/// `cv2.contourArea` (unsigned).
pub fn contour_area(c: &[Point]) -> f64 {
    if c.is_empty() {
        return 0.0;
    }
    let mut a = 0.0f64;
    let mut prev = c[c.len() - 1];
    for &p in c {
        let (px, py) = (prev.0 as f32, prev.1 as f32);
        let (x, y) = (p.0 as f32, p.1 as f32);
        a += px as f64 * y as f64 - py as f64 * x as f64;
        prev = p;
    }
    (a * 0.5).abs()
}

fn contour_area_f(c: &[(f32, f32)]) -> f64 {
    if c.is_empty() {
        return 0.0;
    }
    let mut a = 0.0f64;
    let mut prev = c[c.len() - 1];
    for &p in c {
        a += prev.0 as f64 * p.1 as f64 - prev.1 as f64 * p.0 as f64;
        prev = p;
    }
    (a * 0.5).abs()
}

/// `cv2.arcLength(c, True)`: segment lengths are single precision, the sum is
/// double precision.
pub fn arc_length_closed(c: &[Point]) -> f64 {
    if c.len() < 2 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    let mut prev = c[c.len() - 1];
    for &p in c {
        let dx = (p.0 - prev.0) as f32;
        let dy = (p.1 - prev.1) as f32;
        sum += (dx * dx + dy * dy).sqrt() as f64;
        prev = p;
    }
    sum
}

/// Spatial, central and normalised central moments of a polygon
/// (`cv2.moments` on a contour).
#[derive(Debug, Clone, Copy, Default)]
pub struct Moments {
    pub m00: f64,
    pub m10: f64,
    pub m01: f64,
    pub m20: f64,
    pub m11: f64,
    pub m02: f64,
    pub m30: f64,
    pub m21: f64,
    pub m12: f64,
    pub m03: f64,
    pub mu20: f64,
    pub mu11: f64,
    pub mu02: f64,
    pub mu30: f64,
    pub mu21: f64,
    pub mu12: f64,
    pub mu03: f64,
    pub nu20: f64,
    pub nu11: f64,
    pub nu02: f64,
    pub nu30: f64,
    pub nu21: f64,
    pub nu12: f64,
    pub nu03: f64,
}

pub fn contour_moments(c: &[Point]) -> Moments {
    let mut m = Moments::default();
    if c.is_empty() {
        return m;
    }
    let (mut a00, mut a10, mut a01, mut a20, mut a11, mut a02, mut a30, mut a21, mut a12, mut a03) =
        (0f64, 0f64, 0f64, 0f64, 0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
    let last = c[c.len() - 1];
    let (mut xi_1, mut yi_1) = (last.0 as f64, last.1 as f64);
    let (mut xi_12, mut yi_12) = (xi_1 * xi_1, yi_1 * yi_1);
    for &p in c {
        let (xi, yi) = (p.0 as f64, p.1 as f64);
        let (xi2, yi2) = (xi * xi, yi * yi);
        let dxy = xi_1 * yi - xi * yi_1;
        let xii_1 = xi_1 + xi;
        let yii_1 = yi_1 + yi;
        a00 += dxy;
        a10 += dxy * xii_1;
        a01 += dxy * yii_1;
        a20 += dxy * (xi_1 * xii_1 + xi2);
        a11 += dxy * (xi_1 * (yii_1 + yi_1) + xi * (yii_1 + yi));
        a02 += dxy * (yi_1 * yii_1 + yi2);
        a30 += dxy * xii_1 * (xi_12 + xi2);
        a03 += dxy * yii_1 * (yi_12 + yi2);
        a21 += dxy * (xi_12 * (3.0 * yi_1 + yi) + 2.0 * xi * xi_1 * yii_1 + xi2 * (yi_1 + 3.0 * yi));
        a12 += dxy * (yi_12 * (3.0 * xi_1 + xi) + 2.0 * yi * yi_1 * xii_1 + yi2 * (xi_1 + 3.0 * xi));
        xi_1 = xi;
        yi_1 = yi;
        xi_12 = xi2;
        yi_12 = yi2;
    }
    if a00.abs() > f32::EPSILON as f64 {
        let sign = if a00 > 0.0 { 1.0 } else { -1.0 };
        m.m00 = a00 * sign * 0.5;
        m.m10 = a10 * sign * 0.166_666_666_666_666_66;
        m.m01 = a01 * sign * 0.166_666_666_666_666_66;
        m.m20 = a20 * sign * 0.083_333_333_333_333_33;
        m.m11 = a11 * sign * 0.041_666_666_666_666_664;
        m.m02 = a02 * sign * 0.083_333_333_333_333_33;
        m.m30 = a30 * sign * 0.05;
        m.m21 = a21 * sign * 0.016_666_666_666_666_666;
        m.m12 = a12 * sign * 0.016_666_666_666_666_666;
        m.m03 = a03 * sign * 0.05;
        complete_moments(&mut m);
    }
    m
}

fn complete_moments(m: &mut Moments) {
    let (mut cx, mut cy, mut inv_m00) = (0.0, 0.0, 0.0);
    if m.m00.abs() > f64::EPSILON {
        inv_m00 = 1.0 / m.m00;
        cx = m.m10 * inv_m00;
        cy = m.m01 * inv_m00;
    }
    let mu20 = m.m20 - m.m10 * cx;
    let mut mu11 = m.m11 - m.m10 * cy;
    let mu02 = m.m02 - m.m01 * cy;
    m.mu20 = mu20;
    m.mu11 = mu11;
    m.mu02 = mu02;
    m.mu30 = m.m30 - cx * (3.0 * mu20 + cx * m.m10);
    mu11 += mu11;
    m.mu21 = m.m21 - cx * (mu11 + cx * m.m01) - cy * mu20;
    m.mu12 = m.m12 - cy * (mu11 + cy * m.m10) - cx * mu02;
    m.mu03 = m.m03 - cy * (3.0 * mu02 + cy * m.m01);

    let inv_sqrt_m00 = inv_m00.abs().sqrt();
    let s2 = inv_m00 * inv_m00;
    let s3 = s2 * inv_sqrt_m00;
    m.nu20 = m.mu20 * s2;
    m.nu11 = m.mu11 * s2;
    m.nu02 = m.mu02 * s2;
    m.nu30 = m.mu30 * s3;
    m.nu21 = m.mu21 * s3;
    m.nu12 = m.mu12 * s3;
    m.nu03 = m.mu03 * s3;
}

/// `cv2.HuMoments`.
pub fn hu_moments(m: &Moments) -> [f64; 7] {
    let mut hu = [0.0; 7];
    let mut t0 = m.nu30 + m.nu12;
    let mut t1 = m.nu21 + m.nu03;
    let (mut q0, mut q1) = (t0 * t0, t1 * t1);
    let n4 = 4.0 * m.nu11;
    let s = m.nu20 + m.nu02;
    let d = m.nu20 - m.nu02;
    hu[0] = s;
    hu[1] = d * d + n4 * m.nu11;
    hu[3] = q0 + q1;
    hu[5] = d * (q0 - q1) + n4 * t0 * t1;
    t0 *= q0 - 3.0 * q1;
    t1 *= 3.0 * q0 - q1;
    q0 = m.nu30 - 3.0 * m.nu12;
    q1 = 3.0 * m.nu21 - m.nu03;
    hu[2] = q0 * q0 + q1 * q1;
    hu[4] = q0 * t0 + q1 * t1;
    hu[6] = q1 * t0 - q0 * t1;
    hu
}

fn sign<T: PartialOrd + Default>(v: T) -> i32 {
    let zero = T::default();
    if v > zero {
        1
    } else if v < zero {
        -1
    } else {
        0
    }
}

/// OpenCV's `Sklansky_` on points sorted by x. Returns the stack of indices
/// into `pts`.
fn sklansky(pts: &[Point], start: usize, end: usize, nsign: i32, sign2: i32) -> Vec<usize> {
    let incr: isize = if end > start { 1 } else { -1 };
    if start == end || pts[start] == pts[end] {
        return vec![start];
    }
    let mut pprev = start as isize;
    let mut pcur = pprev + incr;
    let mut pnext = pcur + incr;
    // the stack may temporarily hold the one-past-the-end index
    let mut stack: Vec<isize> = vec![pprev, pcur, pnext];
    let end = end as isize + incr;
    let p = |i: isize| pts[i as usize];

    while pnext != end {
        let cury = p(pcur).1;
        let nexty = p(pnext).1;
        let by = nexty - cury;
        if sign(by) != nsign {
            let ax = p(pcur).0 - p(pprev).0;
            let bx = p(pnext).0 - p(pcur).0;
            let ay = cury - p(pprev).1;
            let convexity = ay as i64 * bx as i64 - ax as i64 * by as i64;
            if sign(convexity) == sign2 && (ax != 0 || ay != 0) {
                pprev = pcur;
                pcur = pnext;
                pnext += incr;
                stack.push(pnext);
            } else if pprev == start as isize {
                pcur = pnext;
                stack[1] = pcur;
                pnext += incr;
                stack[2] = pnext;
            } else {
                let n = stack.len();
                stack[n - 2] = pnext;
                pcur = pprev;
                pprev = stack[n - 4];
                stack.pop();
            }
        } else {
            pnext += incr;
            let n = stack.len();
            stack[n - 1] = pnext;
        }
    }
    stack.pop();
    stack.into_iter().map(|i| i as usize).collect()
}

/// `cv2.convexHull(points, clockwise=...)`, returning hull points in OpenCV's
/// output order.
pub fn convex_hull(points: &[Point], clockwise: bool) -> Vec<Point> {
    let total = points.len();
    if total == 0 {
        return Vec::new();
    }
    // sort indices by (x, y, original position)
    let mut order: Vec<usize> = (0..total).collect();
    order.sort_by(|&a, &b| points[a].cmp(&points[b]).then(a.cmp(&b)));
    let sorted: Vec<Point> = order.iter().map(|&i| points[i]).collect();
    let (mut miny, mut maxy) = (0usize, 0usize);
    for i in 1..total {
        let y = sorted[i].1;
        if sorted[miny].1 > y {
            miny = i;
        }
        if sorted[maxy].1 < y {
            maxy = i;
        }
    }

    let mut hull: Vec<usize> = Vec::new(); // indices into `points`
    if sorted[0] == sorted[total - 1] {
        hull.push(order[0]);
    } else {
        // upper half
        let mut tl = sklansky(&sorted, 0, maxy, -1, 1);
        let mut tr = sklansky(&sorted, total - 1, maxy, -1, -1);
        if !clockwise {
            std::mem::swap(&mut tl, &mut tr);
        }
        for i in 0..tl.len().saturating_sub(1) {
            hull.push(order[tl[i]]);
        }
        for i in (1..tr.len()).rev() {
            hull.push(order[tr[i]]);
        }
        let stop_idx: isize = if tr.len() > 2 {
            tr[1] as isize
        } else if tl.len() > 2 {
            tl[tl.len() - 2] as isize
        } else {
            -1
        };

        // lower half
        let mut bl = sklansky(&sorted, 0, miny, 1, -1);
        let mut br = sklansky(&sorted, total - 1, miny, 1, 1);
        if clockwise {
            std::mem::swap(&mut bl, &mut br);
        }
        let (mut bl_count, mut br_count) = (bl.len(), br.len());
        if stop_idx >= 0 {
            let check_idx: isize = if bl_count > 2 {
                bl[1] as isize
            } else if bl_count + br_count > 2 {
                br[2 - bl_count] as isize
            } else {
                -1
            };
            if check_idx == stop_idx || (check_idx >= 0 && sorted[check_idx as usize] == sorted[stop_idx as usize]) {
                // all points on one line
                bl_count = bl_count.min(2);
                br_count = br_count.min(2);
            }
        }
        for i in 0..bl_count.saturating_sub(1) {
            hull.push(order[bl[i]]);
        }
        for i in (1..br_count).rev() {
            hull.push(order[br[i]]);
        }

        // OpenCV rotates the result so that the indices are monotonic
        let nout = hull.len();
        if nout >= 3 {
            let (mut min_idx, mut max_idx, mut lt) = (0usize, 0usize, 0usize);
            for i in 1..nout {
                let idx = hull[i];
                lt += (hull[i - 1] < idx) as usize;
                if lt > 1 && lt + 2 <= i {
                    break;
                }
                if idx < hull[min_idx] {
                    min_idx = i;
                }
                if idx > hull[max_idx] {
                    max_idx = i;
                }
            }
            let mmdist = (max_idx as isize - min_idx as isize).unsigned_abs();
            if (mmdist == 1 || mmdist == nout - 1) && (lt <= 1 || lt + 2 >= nout) {
                let ascending = (max_idx + 1) % nout == min_idx;
                let i0 = if ascending { min_idx } else { max_idx };
                if i0 > 0 {
                    let mut rotated = Vec::with_capacity(nout);
                    let mut j = i0;
                    let mut ok = true;
                    for i in 0..nout {
                        let curr = hull[j];
                        rotated.push(curr);
                        let next_j = if j + 1 < nout { j + 1 } else { 0 };
                        let next = hull[next_j];
                        if i < nout - 1 && (ascending != (curr < next)) {
                            ok = false;
                            break;
                        }
                        j = next_j;
                    }
                    if ok {
                        hull = rotated;
                    }
                }
            }
        }
    }
    hull.into_iter().map(|i| points[i]).collect()
}

/// `cv2.minAreaRect`: centre, (width, height) and angle in degrees.
#[derive(Debug, Clone, Copy, Default)]
pub struct RotatedRect {
    pub cx: f32,
    pub cy: f32,
    pub width: f32,
    pub height: f32,
    pub angle: f32,
}

pub fn min_area_rect(points: &[Point]) -> RotatedRect {
    let hull: Vec<(f32, f32)> = convex_hull(points, false)
        .iter()
        .map(|p| (p.0 as f32, p.1 as f32))
        .collect();
    let n = hull.len();
    let mut r = RotatedRect::default();
    if n > 2 {
        let out = rotating_calipers(&hull);
        r.cx = out[0].0 + (out[1].0 + out[2].0) * 0.5;
        r.cy = out[0].1 + (out[1].1 + out[2].1) * 0.5;
        r.width = ((out[1].0 as f64).powi(2) + (out[1].1 as f64).powi(2)).sqrt() as f32;
        r.height = ((out[2].0 as f64).powi(2) + (out[2].1 as f64).powi(2)).sqrt() as f32;
        r.angle = (out[1].1 as f64).atan2(out[1].0 as f64) as f32;
    } else if n == 2 {
        r.cx = (hull[0].0 + hull[1].0) * 0.5;
        r.cy = (hull[0].1 + hull[1].1) * 0.5;
        let dx = (hull[1].0 - hull[0].0) as f64;
        let dy = (hull[1].1 - hull[0].1) as f64;
        r.width = (dx * dx + dy * dy).sqrt() as f32;
        r.height = 0.0;
        r.angle = dy.atan2(dx) as f32;
    } else if n == 1 {
        r.cx = hull[0].0;
        r.cy = hull[0].1;
    }
    // C++: `box.angle*180/CV_PI` multiplies in single precision first
    r.angle = ((r.angle * 180.0f32) as f64 / std::f64::consts::PI) as f32;
    r
}

/// OpenCV's `rotatingCalipers(..., CALIPERS_MINAREARECT)`: returns the corner
/// and the two side vectors of the minimum-area rectangle.
fn rotating_calipers(points: &[(f32, f32)]) -> [(f32, f32); 3] {
    let n = points.len();
    let mut minarea = f32::MAX;
    let mut vect = vec![(0f32, 0f32); n];
    let mut inv_len = vec![0f32; n];
    let (mut left, mut bottom, mut right, mut top) = (0usize, 0usize, 0usize, 0usize);

    let mut pt0 = points[0];
    let (mut left_x, mut right_x, mut top_y, mut bottom_y) = (pt0.0, pt0.0, pt0.1, pt0.1);
    for i in 0..n {
        if pt0.0 < left_x {
            left_x = pt0.0;
            left = i;
        }
        if pt0.0 > right_x {
            right_x = pt0.0;
            right = i;
        }
        if pt0.1 > top_y {
            top_y = pt0.1;
            top = i;
        }
        if pt0.1 < bottom_y {
            bottom_y = pt0.1;
            bottom = i;
        }
        let pt = points[if i + 1 < n { i + 1 } else { 0 }];
        let dx = pt.0 as f64 - pt0.0 as f64;
        let dy = pt.1 as f64 - pt0.1 as f64;
        vect[i] = (dx as f32, dy as f32);
        inv_len[i] = (1.0 / (dx * dx + dy * dy).sqrt()) as f32;
        pt0 = pt;
    }

    // hull orientation
    let mut orientation = 0f32;
    {
        let (mut ax, mut ay) = (vect[n - 1].0 as f64, vect[n - 1].1 as f64);
        for v in vect.iter() {
            let (bx, by) = (v.0 as f64, v.1 as f64);
            let convexity = ax * by - ay * bx;
            if convexity != 0.0 {
                orientation = if convexity > 0.0 { 1.0 } else { -1.0 };
                break;
            }
            ax = bx;
            ay = by;
        }
    }
    if orientation == 0.0 {
        // degenerate (all points collinear); cannot happen for n > 2 hulls
        return [points[0], (0.0, 0.0), (0.0, 0.0)];
    }
    let mut seq = [bottom, right, top, left];

    // best rectangle so far
    let (mut b_left, mut b_bottom) = (0usize, 0usize);
    let (mut b_a, mut b_b, mut b_w, mut b_h) = (0f32, 0f32, 0f32, 0f32);

    for _ in 0..n {
        // Choose the caliper side that makes the smallest angle with its
        // polygon edge.  OpenCV >= 4.5.2 compares the edges, rotated into the
        // frame of side 0, by the sign of their cross product; unlike the
        // older cosine test this is exact, so ties (parallel edges) always
        // resolve the same way.
        let rot = [
            vect[seq[0]],
            (vect[seq[1]].1, -vect[seq[1]].0),
            (-vect[seq[2]].0, -vect[seq[2]].1),
            (-vect[seq[3]].1, vect[seq[3]].0),
        ];
        let first_is_right = |v1: (f32, f32), v2: (f32, f32)| v1.1 * v2.0 + (-v1.0) * v2.1 < 0.0;
        let mut main_element = 0usize;
        for i in 1..4 {
            if first_is_right(rot[i], rot[main_element]) {
                main_element = i;
            }
        }
        // rotate calipers: the new base direction (a, b) follows that edge
        let (base_a, base_b) = {
            let pindex = seq[main_element];
            let lead_x = vect[pindex].0 * inv_len[pindex];
            let lead_y = vect[pindex].1 * inv_len[pindex];
            match main_element {
                0 => (lead_x, lead_y),
                1 => (lead_y, -lead_x),
                2 => (-lead_x, -lead_y),
                _ => (-lead_y, lead_x),
            }
        };
        seq[main_element] += 1;
        if seq[main_element] == n {
            seq[main_element] = 0;
        }

        let dx = points[seq[1]].0 - points[seq[3]].0;
        let dy = points[seq[1]].1 - points[seq[3]].1;
        let width = dx * base_a + dy * base_b;
        let dx = points[seq[2]].0 - points[seq[0]].0;
        let dy = points[seq[2]].1 - points[seq[0]].1;
        let height = -dx * base_b + dy * base_a;
        let area = width * height;
        if area <= minarea {
            minarea = area;
            b_left = seq[3];
            b_a = base_a;
            b_w = width;
            b_b = base_b;
            b_h = height;
            b_bottom = seq[0];
        }
    }

    let (a1, b1) = (b_a, b_b);
    let (a2, b2) = (-b_b, b_a);
    let c1 = a1 * points[b_left].0 + points[b_left].1 * b1;
    let c2 = a2 * points[b_bottom].0 + points[b_bottom].1 * b2;
    let idet = 1.0 / (a1 * b2 - a2 * b1);
    let px = (c1 * b2 - c2 * b1) * idet;
    let py = (a1 * c2 - a2 * c1) * idet;
    [(px, py), (a1 * b_w, b1 * b_w), (a2 * b_h, b2 * b_h)]
}

/// Everything `mask_stats` in the original app computes for one object.
#[derive(Debug, Clone, Copy)]
pub struct ShapeStats {
    pub area: f64,
    pub perimeter: f64,
    pub solidity: f64,
    pub circularity: f64,
    /// Truncated centroid of the outline, in image pixels.
    pub center_x: i64,
    pub center_y: i64,
    /// Side lengths of the minimum-area bounding rectangle.
    pub d1: f32,
    pub d2: f32,
    pub angle: f32,
    pub hu: [f64; 7],
}

impl ShapeStats {
    pub fn minor_axis(&self) -> f32 {
        self.d1.min(self.d2)
    }
    pub fn major_axis(&self) -> f32 {
        self.d1.max(self.d2)
    }
    /// The app's "eccentricity": short side / long side of the rectangle.
    pub fn eccentricity(&self) -> f32 {
        self.minor_axis() / self.major_axis()
    }
}

/// Port of `mask_stats`. Returns `None` where the Python code would raise
/// (empty mask, or an outline with zero area such as a single pixel or a
/// one-pixel-wide line).
pub fn mask_stats(mask: &Mask) -> Option<ShapeStats> {
    let contours = outer_contours(mask);
    let mut best: Option<(&Vec<Point>, f64)> = None;
    for c in &contours {
        let a = contour_area(c);
        // OpenCV lists contours in reverse order of discovery and Python's
        // `max` keeps the first maximum, so among equal areas the contour
        // found last wins.
        if best.is_none_or(|(_, ba)| a >= ba) {
            best = Some((c, a));
        }
    }
    let (cnt, area) = best?;
    let m = contour_moments(cnt);
    if m.m00 == 0.0 {
        return None;
    }
    let center_x = (m.m10 / m.m00) as i64;
    let center_y = (m.m01 / m.m00) as i64;
    let perimeter = arc_length_closed(cnt);
    let hull: Vec<(f32, f32)> = convex_hull(cnt, false)
        .iter()
        .map(|p| (p.0 as f32, p.1 as f32))
        .collect();
    let hull_area = contour_area_f(&hull);
    if hull_area == 0.0 || perimeter == 0.0 {
        return None;
    }
    let solidity = area / hull_area;
    let rect = min_area_rect(cnt);
    let circularity = 4.0 * std::f64::consts::PI * area / (perimeter * perimeter);
    Some(ShapeStats {
        area,
        perimeter,
        solidity,
        circularity,
        center_x,
        center_y,
        d1: rect.width,
        d2: rect.height,
        angle: rect.angle,
        hu: hu_moments(&m),
    })
}
