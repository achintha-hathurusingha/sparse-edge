//! Reads the small binary files written by `python/common.py`: a header, the weights, an input, and the output PyTorch
//! computed for it.

use crate::network::{NetworkShape, NetworkWeights};
use crate::reference::{BlockWeights, Norm};
use std::io;

pub enum Model {
    Block(BlockWeights),
    Network(NetworkWeights),
}

pub struct Case {
    pub model: Model,
    pub h: usize,
    pub w: usize,
    pub x: Vec<f32>,
    pub y: Vec<f32>,
}

pub fn read(path: impl AsRef<std::path::Path>) -> io::Result<Case> {
    parse(&std::fs::read(path)?).map_err(|m| io::Error::new(io::ErrorKind::InvalidData, m))
}

fn parse(bytes: &[u8]) -> Result<Case, String> {
    let (magic, rest) = bytes.split_first_chunk::<4>().ok_or("empty file")?;
    let mut words = rest.as_chunks::<4>().0.iter();
    let mut int = || words.next().map(|b| u32::from_le_bytes(*b) as usize).ok_or("the header is cut short");
    let norm = |kind: usize, clamp: usize| match kind {
        0 => Ok(Norm::Layer { clamp: f32::from_bits(clamp as u32) }),
        1 => Ok(Norm::AffineClamp { clamp: f32::from_bits(clamp as u32) }),
        _ => Err("unknown norm type"),
    };
    match magic {
        b"SPE1" => {
            let (c, h, w) = (int()?, int()?, int()?);
            let norm = norm(int()?, int()?)?;
            let f: Vec<f32> = words.map(|b| f32::from_le_bytes(*b)).collect();
            let (weights, x, y) = split(&f, c * h * w)?;
            if weights.len() != BlockWeights::len(c) {
                return Err("wrong number of weights".into());
            }
            Ok(Case { model: Model::Block(BlockWeights::from_flat(c, norm, weights)), h, w, x, y })
        }
        b"SPN1" => {
            let (h, w, width, middle, levels) = (int()?, int()?, int()?, int()?, int()?);
            let full_size_norm = norm(int()?, int()?)?;
            let norm = norm(int()?, int()?)?;
            let down = (0..levels).map(|_| int()).collect::<Result<_, _>>()?;
            let up = (0..levels).map(|_| int()).collect::<Result<_, _>>()?;
            let shape = NetworkShape { width, down, middle, up, full_size_norm, norm };
            let f: Vec<f32> = words.map(|b| f32::from_le_bytes(*b)).collect();
            let (weights, x, y) = split(&f, 3 * h * w)?;
            Ok(Case { model: Model::Network(NetworkWeights::from_flat(shape, weights)?), h, w, x, y })
        }
        _ => Err("not a SparseEdge case file".into()),
    }
}

/// The weights, the input, and the expected output.
type Parts<'a> = (&'a [f32], Vec<f32>, Vec<f32>);

/// The last `2 * n` floats are the input and the expected output.
fn split(f: &[f32], n: usize) -> Result<Parts<'_>, String> {
    let (weights, io) = f.split_at(f.len().checked_sub(2 * n).ok_or("the file is cut short")?);
    Ok((weights, io[..n].to_vec(), io[n..].to_vec()))
}
