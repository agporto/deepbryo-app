//! Image loading and the pre-processing the original app applies before
//! inference, written to reproduce OpenCV's 8-bit arithmetic:
//!
//! * `equalize_value`: `cvtColor(RGB2HSV)` -> `equalizeHist` on V ->
//!   `cvtColor(HSV2RGB)` exactly as `app.py` does (including the fact that it
//!   runs those conversions on a BGR image),
//! * `resize_bilinear`: `cv2.resize(..., INTER_LINEAR)` as used by
//!   `mmcv.imrescale`,
//! * `to_tensor`: mmdet's `Normalize` + `Pad(size_divisor=32)`.

use std::path::Path;

use anyhow::{Context, Result};
use image::{DynamicImage, ImageDecoder, ImageReader, RgbImage};

/// File extensions the original uploader accepts (plus their long forms).
pub const IMAGE_EXTENSIONS: &[&str] = &["jpg", "jpeg", "png", "tif", "tiff", "bmp"];

pub fn is_supported_image(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| IMAGE_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

/// Decode an image file to 8-bit RGB, honouring the EXIF orientation like
/// `cv2.imdecode(..., IMREAD_COLOR)` does.
pub fn load_rgb(path: &Path) -> Result<RgbImage> {
    let reader = ImageReader::open(path)
        .with_context(|| format!("cannot open {}", path.display()))?
        .with_guessed_format()?;
    let mut decoder = reader
        .into_decoder()
        .with_context(|| format!("cannot decode {}", path.display()))?;
    let orientation = decoder.orientation().ok();
    let mut img = DynamicImage::from_decoder(decoder).with_context(|| format!("cannot decode {}", path.display()))?;
    if let Some(o) = orientation {
        img.apply_orientation(o);
    }
    Ok(img.to_rgb8())
}

#[inline]
fn cv_round_f32(v: f32) -> i32 {
    // OpenCV's cvRound: round half to even
    v.round_ties_even() as i32
}

#[inline]
fn cv_round_f64(v: f64) -> i32 {
    v.round_ties_even() as i32
}

const HSV_SHIFT: i32 = 12;

struct HsvTables {
    sdiv: [i32; 256],
    hdiv: [i32; 256],
}

fn hsv_tables() -> &'static HsvTables {
    use std::sync::OnceLock;
    static T: OnceLock<HsvTables> = OnceLock::new();
    T.get_or_init(|| {
        let mut t = HsvTables {
            sdiv: [0; 256],
            hdiv: [0; 256],
        };
        for i in 1..256 {
            t.sdiv[i] = cv_round_f64((255 << HSV_SHIFT) as f64 / (1.0 * i as f64));
            t.hdiv[i] = cv_round_f64((180 << HSV_SHIFT) as f64 / (6.0 * i as f64));
        }
        t
    })
}

/// OpenCV `RGB2HSV_b` for 8-bit input with a hue range of 180.
#[inline]
fn rgb2hsv_8u(r: u8, g: u8, b: u8, t: &HsvTables) -> (u8, u8, u8) {
    let (r, g, b) = (r as i32, g as i32, b as i32);
    let v = r.max(g).max(b);
    let vmin = r.min(g).min(b);
    let diff = v - vmin;
    let vr = if v == r { -1 } else { 0 };
    let vg = if v == g { -1 } else { 0 };
    let s = (diff * t.sdiv[v as usize] + (1 << (HSV_SHIFT - 1))) >> HSV_SHIFT;
    let mut h = (vr & (g - b)) + (!vr & ((vg & (b - r + 2 * diff)) + (!vg & (r - g + 4 * diff))));
    h = (h * t.hdiv[diff as usize] + (1 << (HSV_SHIFT - 1))) >> HSV_SHIFT;
    if h < 0 {
        h += 180;
    }
    (h as u8, s as u8, v as u8)
}

/// OpenCV `HSV2RGB_b` for 8-bit data.
///
/// OpenCV computes this in single precision and its vectorised code
/// truncates the result where the scalar code (used only for the last few
/// pixels of each row, how many depends on the CPU) rounds it.  Truncation is
/// what nearly every pixel gets on x86, so that is what is done here; against
/// OpenCV 4.6 the output is identical for more than 99.9 % of all colours and
/// off by one level in a single channel for the rest.
#[inline]
fn hsv2rgb_8u(h: u8, s: u8, v: u8) -> (u8, u8, u8) {
    const SECTOR: [[usize; 3]; 6] = [[1, 3, 0], [1, 0, 2], [3, 0, 1], [0, 2, 1], [0, 1, 3], [2, 1, 0]];
    let sf = s as f32 * (1.0 / 255.0);
    let vf = v as f32 * (1.0 / 255.0);
    let mut hh = h as f32 * (6.0f32 / 180.0);
    let mut sector = hh.floor() as i32;
    hh -= sector as f32;
    sector = sector.rem_euclid(6);
    let tab = [vf, vf * (1.0 - sf), vf * (1.0 - sf * hh), vf * (1.0 - sf + sf * hh)];
    let sd = SECTOR[sector as usize];
    let c = |x: f32| (x * 255.0) as i32;
    (
        c(tab[sd[2]]).clamp(0, 255) as u8,
        c(tab[sd[1]]).clamp(0, 255) as u8,
        c(tab[sd[0]]).clamp(0, 255) as u8,
    )
}

/// `cv2.equalizeHist` lookup table for a histogram of 8-bit values.
fn equalize_lut(hist: &[u32; 256], total: u64) -> [u8; 256] {
    let mut lut = [0u8; 256];
    let mut i = 0usize;
    while i < 256 && hist[i] == 0 {
        i += 1;
    }
    if i == 256 {
        return lut;
    }
    if hist[i] as u64 == total {
        // constant image: OpenCV leaves it unchanged
        for (k, v) in lut.iter_mut().enumerate() {
            *v = k as u8;
        }
        return lut;
    }
    let scale = 255.0f32 / (total - hist[i] as u64) as f32;
    let mut sum: i32 = 0;
    lut[i] = 0;
    for k in (i + 1)..256 {
        sum += hist[k] as i32;
        lut[k] = cv_round_f32(sum as f32 * scale).clamp(0, 255) as u8;
    }
    lut
}

/// The app's histogram normalisation: equalise the HSV value channel.
///
/// The Python code calls `cvtColor(img, COLOR_RGB2HSV)` on an image that is
/// actually in BGR order, so OpenCV sees red and blue swapped.  Value and
/// saturation do not depend on the channel order, but the 8-bit rounding of
/// the round trip does, so the swap is reproduced here.
pub fn equalize_value(img: &RgbImage) -> RgbImage {
    let t = hsv_tables();
    let n = (img.width() as usize) * (img.height() as usize);
    let src = img.as_raw();
    let mut hsv = vec![0u8; n * 3];
    let mut hist = [0u32; 256];
    for i in 0..n {
        // what OpenCV calls R is our B
        let (h, s, v) = rgb2hsv_8u(src[i * 3 + 2], src[i * 3 + 1], src[i * 3], t);
        hsv[i * 3] = h;
        hsv[i * 3 + 1] = s;
        hsv[i * 3 + 2] = v;
        hist[v as usize] += 1;
    }
    let lut = equalize_lut(&hist, n as u64);
    let mut out = vec![0u8; n * 3];
    for i in 0..n {
        let (r, g, b) = hsv2rgb_8u(hsv[i * 3], hsv[i * 3 + 1], lut[hsv[i * 3 + 2] as usize]);
        out[i * 3 + 2] = r;
        out[i * 3 + 1] = g;
        out[i * 3] = b;
    }
    RgbImage::from_raw(img.width(), img.height(), out).expect("buffer size")
}

/// `mmcv.rescale_size`: the size an image is resized to so that it fits in
/// `max_long x max_short` while keeping its aspect ratio.
pub fn rescale_size(w: u32, h: u32, max_long: u32, max_short: u32) -> (u32, u32) {
    let long = w.max(h) as f64;
    let short = w.min(h) as f64;
    let f = (max_long as f64 / long).min(max_short as f64 / short);
    ((w as f64 * f + 0.5) as u32, (h as f64 * f + 0.5) as u32)
}

/// `cv2.resize(src, (dw, dh), interpolation=cv2.INTER_LINEAR)` for 8-bit
/// 3-channel images (OpenCV's fixed-point implementation).
pub fn resize_bilinear(src: &RgbImage, dw: u32, dh: u32) -> RgbImage {
    let (sw, sh) = (src.width() as usize, src.height() as usize);
    let (dw, dh) = (dw as usize, dh as usize);
    if sw == dw && sh == dh {
        return src.clone();
    }
    let s = src.as_raw();
    const CN: usize = 3;

    // OpenCV switches to area averaging for an exact 2x reduction
    if sw == dw * 2 && sh == dh * 2 {
        let mut out = vec![0u8; dw * dh * CN];
        for y in 0..dh {
            for x in 0..dw {
                for c in 0..CN {
                    let a = s[(2 * y * sw + 2 * x) * CN + c] as u32;
                    let b = s[(2 * y * sw + 2 * x + 1) * CN + c] as u32;
                    let d = s[((2 * y + 1) * sw + 2 * x) * CN + c] as u32;
                    let e = s[((2 * y + 1) * sw + 2 * x + 1) * CN + c] as u32;
                    out[(y * dw + x) * CN + c] = ((a + b + d + e + 2) >> 2) as u8;
                }
            }
        }
        return RgbImage::from_raw(dw as u32, dh as u32, out).expect("buffer size");
    }

    const COEF_BITS: i32 = 11;
    const ONE: f32 = (1 << COEF_BITS) as f32;
    // Source position and fixed-point weights of every output column/row.
    // OpenCV snaps columns outside the image to the border pixel (weight 1),
    // but for rows it keeps the fractional weights and only clamps the row
    // index, which rounds slightly differently; both are reproduced.
    let coeffs = |ssize: usize, dsize: usize, snap: bool| -> (Vec<i64>, Vec<[i32; 2]>) {
        let scale = ssize as f64 / dsize as f64;
        let mut ofs = Vec::with_capacity(dsize);
        let mut alpha = Vec::with_capacity(dsize);
        for d in 0..dsize {
            let mut f = ((d as f64 + 0.5) * scale - 0.5) as f32;
            let mut si = f.floor() as i64;
            f -= si as f32;
            if snap {
                if si < 0 {
                    f = 0.0;
                    si = 0;
                }
                if si >= ssize as i64 - 1 {
                    f = 0.0;
                    si = ssize as i64 - 1;
                }
            }
            let a0 = cv_round_f32((1.0 - f) * ONE).clamp(i16::MIN as i32, i16::MAX as i32);
            let a1 = cv_round_f32(f * ONE).clamp(i16::MIN as i32, i16::MAX as i32);
            ofs.push(si);
            alpha.push([a0, a1]);
        }
        (ofs, alpha)
    };
    let (xofs, xalpha) = coeffs(sw, dw, true);
    let (yofs, yalpha) = coeffs(sh, dh, false);
    let xofs: Vec<usize> = xofs.into_iter().map(|v| v as usize).collect();
    let clamp_row = |v: i64| v.clamp(0, sh as i64 - 1) as usize;

    // horizontal pass of one source row into 32-bit fixed point
    let hrow = |sy: usize, buf: &mut [i32]| {
        let row = &s[sy * sw * CN..(sy + 1) * sw * CN];
        for dx in 0..dw {
            let sx = xofs[dx];
            let sx1 = (sx + 1).min(sw - 1);
            let [a0, a1] = xalpha[dx];
            for c in 0..CN {
                buf[dx * CN + c] = row[sx * CN + c] as i32 * a0 + row[sx1 * CN + c] as i32 * a1;
            }
        }
    };

    let mut out = vec![0u8; dw * dh * CN];
    let mut rows = [vec![0i32; dw * CN], vec![0i32; dw * CN]];
    let mut cached: [isize; 2] = [-1, -1];
    for dy in 0..dh {
        let sy0 = clamp_row(yofs[dy]);
        let sy1 = clamp_row(yofs[dy] + 1);
        // reuse rows computed for the previous output line
        if cached[1] == sy0 as isize {
            rows.swap(0, 1);
            cached.swap(0, 1);
        }
        if cached[0] != sy0 as isize {
            hrow(sy0, &mut rows[0]);
            cached[0] = sy0 as isize;
        }
        if cached[1] != sy1 as isize {
            if sy1 == sy0 {
                let (a, b) = rows.split_at_mut(1);
                b[0].copy_from_slice(&a[0]);
            } else {
                hrow(sy1, &mut rows[1]);
            }
            cached[1] = sy1 as isize;
        }
        let [b0, b1] = yalpha[dy];
        let (r0, r1) = (&rows[0], &rows[1]);
        let dst = &mut out[dy * dw * CN..(dy + 1) * dw * CN];
        for i in 0..dw * CN {
            let v = (((b0 * (r0[i] >> 4)) >> 16) + ((b1 * (r1[i] >> 4)) >> 16) + 2) >> 2;
            dst[i] = v.clamp(0, 255) as u8;
        }
    }
    RgbImage::from_raw(dw as u32, dh as u32, out).expect("buffer size")
}

/// Network input for one image.
pub struct InputTensor {
    /// NCHW, RGB, normalised, zero padded on the right/bottom.
    pub data: Vec<f32>,
    pub pad_w: usize,
    pub pad_h: usize,
    /// Size of the resized image inside the padded tensor (mmdet `img_shape`).
    pub img_w: usize,
    pub img_h: usize,
    /// mmdet `scale_factor` = (w_scale, h_scale).
    pub scale_w: f32,
    pub scale_h: f32,
}

/// mmdet test pipeline: Resize(keep_ratio) -> Normalize -> Pad(divisor).
pub fn to_tensor(
    img: &RgbImage,
    max_long: u32,
    max_short: u32,
    divisor: u32,
    mean: [f32; 3],
    std: [f32; 3],
) -> InputTensor {
    let (w, h) = (img.width(), img.height());
    let (nw, nh) = rescale_size(w, h, max_long, max_short);
    let resized = resize_bilinear(img, nw.max(1), nh.max(1));
    let (nw, nh) = (resized.width() as usize, resized.height() as usize);
    let d = divisor as usize;
    let pad_w = nw.div_ceil(d) * d;
    let pad_h = nh.div_ceil(d) * d;
    let mut data = vec![0f32; 3 * pad_w * pad_h];
    let raw = resized.as_raw();
    let stdinv = [
        (1.0 / std[0] as f64) as f32,
        (1.0 / std[1] as f64) as f32,
        (1.0 / std[2] as f64) as f32,
    ];
    let plane = pad_w * pad_h;
    for y in 0..nh {
        for x in 0..nw {
            let p = (y * nw + x) * 3;
            let o = y * pad_w + x;
            for c in 0..3 {
                data[c * plane + o] = (raw[p + c] as f32 - mean[c]) * stdinv[c];
            }
        }
    }
    InputTensor {
        data,
        pad_w,
        pad_h,
        img_w: nw,
        img_h: nh,
        scale_w: (nw as f64 / w as f64) as f32,
        scale_h: (nh as f64 / h as f64) as f32,
    }
}
