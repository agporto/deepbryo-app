//! Binary instance masks, stored cropped to the region they can occupy.

/// A binary mask covering the rectangle `[x0, x0+w) x [y0, y0+h)` of the
/// image.  `data` is row-major, one byte per pixel (0 or 1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mask {
    pub x0: u32,
    pub y0: u32,
    pub w: u32,
    pub h: u32,
    pub data: Vec<u8>,
}

impl Mask {
    pub fn empty() -> Self {
        Mask {
            x0: 0,
            y0: 0,
            w: 0,
            h: 0,
            data: Vec::new(),
        }
    }

    pub fn from_full(w: u32, h: u32, data: Vec<u8>) -> Self {
        assert_eq!(data.len(), (w * h) as usize);
        Mask {
            x0: 0,
            y0: 0,
            w,
            h,
            data,
        }
    }

    #[inline]
    pub fn get(&self, x: u32, y: u32) -> bool {
        if x < self.x0 || y < self.y0 || x >= self.x0 + self.w || y >= self.y0 + self.h {
            return false;
        }
        self.data[((y - self.y0) * self.w + (x - self.x0)) as usize] != 0
    }

    /// Number of foreground pixels.
    pub fn area(&self) -> u64 {
        self.data.iter().map(|&v| (v != 0) as u64).sum()
    }

    /// Tight bounding box `[x, y, w, h]` of the foreground, like
    /// `pycocotools.mask.toBbox` (all zeros for an empty mask).
    pub fn tight_bbox(&self) -> [u32; 4] {
        let (w, h) = (self.w as usize, self.h as usize);
        let (mut xmin, mut xmax, mut ymin, mut ymax) = (usize::MAX, 0usize, usize::MAX, 0usize);
        for y in 0..h {
            let row = &self.data[y * w..(y + 1) * w];
            if let Some(first) = row.iter().position(|&v| v != 0) {
                let last = row.iter().rposition(|&v| v != 0).unwrap();
                xmin = xmin.min(first);
                xmax = xmax.max(last);
                ymin = ymin.min(y);
                ymax = y;
            }
        }
        if xmin == usize::MAX {
            return [0, 0, 0, 0];
        }
        [
            self.x0 + xmin as u32,
            self.y0 + ymin as u32,
            (xmax - xmin + 1) as u32,
            (ymax - ymin + 1) as u32,
        ]
    }
}
