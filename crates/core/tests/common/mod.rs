#![allow(dead_code)]
use std::path::PathBuf;

use deepbryo_core::Mask;

pub fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests").join("fixtures")
}

pub fn read_json(name: &str) -> serde_json::Value {
    let path = fixtures().join(name);
    serde_json::from_slice(&std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))).unwrap()
}

/// Decode `{w, h, bits}` (numpy.packbits of a row-major mask, as hex).
pub fn unpack_mask(v: &serde_json::Value, x0: u32, y0: u32) -> Mask {
    let w = v["w"].as_u64().unwrap() as usize;
    let h = v["h"].as_u64().unwrap() as usize;
    let hex = v["bits"].as_str().unwrap().as_bytes();
    let mut data = vec![0u8; w * h];
    let nib = |c: u8| -> u8 {
        match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            _ => panic!("bad hex"),
        }
    };
    for i in 0..w * h {
        let byte = (nib(hex[(i / 8) * 2]) << 4) | nib(hex[(i / 8) * 2 + 1]);
        data[i] = (byte >> (7 - (i % 8))) & 1;
    }
    Mask {
        x0,
        y0,
        w: w as u32,
        h: h as u32,
        data,
    }
}
