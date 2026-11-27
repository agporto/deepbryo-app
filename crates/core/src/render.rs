//! Drawing detected masks over the image.

use image::RgbImage;

use crate::mask::Mask;
use crate::pipeline::{Analysis, Object};

/// Colours per class (Okabe-Ito palette, distinguishable with the common
/// forms of colour blindness), repeated if a model has more classes.
pub const PALETTE: [[u8; 3]; 10] = [
    [230, 159, 0],
    [86, 180, 233],
    [0, 158, 115],
    [240, 228, 66],
    [204, 121, 167],
    [213, 94, 0],
    [0, 114, 178],
    [148, 103, 189],
    [140, 86, 75],
    [127, 127, 127],
];

pub fn class_color(class_id: usize) -> [u8; 3] {
    PALETTE[class_id % PALETTE.len()]
}

const EXCLUDED: [u8; 3] = [110, 110, 110];

/// How masks are drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OverlayStyle {
    /// Tint the inside of each mask (50 %, like mmdet's `show_result`).
    pub fill: bool,
    /// Draw each mask's outline in its class colour.
    pub outline: bool,
}

impl Default for OverlayStyle {
    fn default() -> Self {
        OverlayStyle {
            fill: true,
            outline: true,
        }
    }
}

fn blend_mask(img: &mut RgbImage, mask: &Mask, color: [u8; 3], style: OverlayStyle) {
    let (iw, ih) = (img.width(), img.height());
    let (w, h) = (mask.w as usize, mask.h as usize);
    let stride = iw as usize * 3;
    let buf: &mut [u8] = img.as_mut();
    let on = |x: isize, y: isize| -> bool {
        x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h && mask.data[y as usize * w + x as usize] != 0
    };
    for y in 0..h {
        let gy = mask.y0 as usize + y;
        if gy >= ih as usize {
            break;
        }
        for x in 0..w {
            if mask.data[y * w + x] == 0 {
                continue;
            }
            let gx = mask.x0 as usize + x;
            if gx >= iw as usize {
                continue;
            }
            let p = gy * stride + gx * 3;
            let (xi, yi) = (x as isize, y as isize);
            let edge = style.outline && !(on(xi - 1, yi) && on(xi + 1, yi) && on(xi, yi - 1) && on(xi, yi + 1));
            if edge {
                buf[p..p + 3].copy_from_slice(&color);
            } else if style.fill {
                for c in 0..3 {
                    // the original: img[mask] = img[mask] * 0.5 + color * 0.5
                    buf[p + c] = ((buf[p + c] as u16 + color[c] as u16) / 2) as u8;
                }
            }
        }
    }
}

/// Nearest-neighbour resampling of a mask to display coordinates
/// (`scale` = display pixels per image pixel, at most 1).
fn scale_mask(mask: &Mask, scale: f32) -> Mask {
    let x0 = (mask.x0 as f32 * scale).floor() as u32;
    let y0 = (mask.y0 as f32 * scale).floor() as u32;
    let x1 = (((mask.x0 + mask.w) as f32) * scale).ceil() as u32;
    let y1 = (((mask.y0 + mask.h) as f32) * scale).ceil() as u32;
    let (w, h) = (x1.saturating_sub(x0), y1.saturating_sub(y0));
    let mut data = vec![0u8; (w * h) as usize];
    for y in 0..h {
        let sy = ((y0 + y) as f32 + 0.5) / scale;
        for x in 0..w {
            let sx = ((x0 + x) as f32 + 0.5) / scale;
            data[(y * w + x) as usize] = mask.get(sx as u32, sy as u32) as u8;
        }
    }
    Mask { x0, y0, w, h, data }
}

/// The image shown on screen: the full image, or a reduced copy if its
/// longer side exceeds `max_side`.  Returns the image and its scale
/// (display pixels per image pixel).
pub fn display_base(img: &RgbImage, max_side: u32) -> (RgbImage, f32) {
    let long = img.width().max(img.height());
    if long <= max_side || max_side == 0 {
        return (img.clone(), 1.0);
    }
    let scale = max_side as f32 / long as f32;
    let w = ((img.width() as f32 * scale).round() as u32).max(1);
    let h = ((img.height() as f32 * scale).round() as u32).max(1);
    (image::imageops::thumbnail(img, w, h), w as f32 / img.width() as f32)
}

/// The image with every kept object's mask drawn in its class colour.
/// Objects whose id is in `excluded` are drawn in grey.  `base` may be a
/// reduced copy of the image made by [`display_base`]; pass its scale.
pub fn render_overlay(
    base: &RgbImage,
    scale: f32,
    analysis: &Analysis,
    objects: &[Object],
    excluded: &[usize],
    style: OverlayStyle,
) -> RgbImage {
    let mut img = base.clone();
    for o in objects {
        if let Some(mask) = analysis.mask(o.det) {
            let color = if excluded.contains(&o.id) {
                EXCLUDED
            } else {
                class_color(o.class_id)
            };
            if scale == 1.0 {
                blend_mask(&mut img, mask, color, style);
            } else {
                blend_mask(&mut img, &scale_mask(mask, scale), color, style);
            }
        }
    }
    img
}
