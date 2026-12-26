//! Reads the small binary files written by `python/common.py`: a header, one block's weights, an input and the output
//! PyTorch computed for it.

use crate::reference::{BlockWeights, Norm};
use std::io;

pub struct Case {
    pub weights: BlockWeights,
    pub h: usize,
    pub w: usize,
    pub x: Vec<f32>,
    pub y: Vec<f32>,
}

pub fn read(path: impl AsRef<std::path::Path>) -> io::Result<Case> {
    let bytes = std::fs::read(path)?;
    let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
    if bytes.len() < 24 || &bytes[..4] != b"SPE1" {
        return Err(bad("not a SparseEdge case file"));
    }
    let word = |i: usize| <[u8; 4]>::try_from(&bytes[i * 4..i * 4 + 4]).unwrap();
    let [c, h, w, kind] = [1, 2, 3, 4].map(|i| u32::from_le_bytes(word(i)) as usize);
    let clamp = f32::from_le_bytes(word(5));
    let norm = match kind {
        0 => Norm::Layer { clamp },
        1 => Norm::AffineClamp { clamp },
        _ => return Err(bad("unknown norm type")),
    };
    let f: Vec<f32> = bytes[24..].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    let (nw, n) = (BlockWeights::len(c), c * h * w);
    if f.len() != nw + 2 * n {
        return Err(bad("file has the wrong length"));
    }
    Ok(Case {
        weights: BlockWeights::from_flat(c, norm, &f[..nw]),
        h,
        w,
        x: f[nw..nw + n].to_vec(),
        y: f[nw + n..].to_vec(),
    })
}
