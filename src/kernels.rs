//! The fast inner loops. Each works on one image row stored as `channels` runs of pixels, `stride` floats apart.
//!
//! Rows are processed `PANEL` pixels at a time. Buffers are padded to a whole number of panels, so a kernel may write a
//! little past the row's true width; those extra values are never read as pixels.

use crate::buf::Buf;
use crate::reference::{Norm, LN_EPS};
use crate::simd::Simd;

pub const PANEL: usize = 16;
const MR: usize = 6; // output channels computed together

/// Weights of a 1x1 convolution, regrouped so the inner loop reads them in order.
pub struct Pointwise {
    pub inputs: usize,
    pub outputs: usize,
    weights: Buf,
    bias: Vec<f32>,
}

impl Pointwise {
    /// `scale` multiplies each output channel (the block's residual scale), folded into the weights for free.
    pub fn new(p: &(Vec<f32>, Vec<f32>), scale: Option<&[f32]>) -> Self {
        let outputs = p.1.len();
        let inputs = p.0.len() / outputs;
        let s = |o: usize| scale.map_or(1.0, |s| s[o]);
        let mut weights = Buf::new(p.0.len());
        let dst = weights.as_mut_slice();
        let mut at = 0;
        for first in (0..outputs).step_by(MR) {
            let rows = MR.min(outputs - first);
            for c in 0..inputs {
                for o in first..first + rows {
                    dst[at] = p.0[o * inputs + c] * s(o);
                    at += 1;
                }
            }
        }
        Pointwise { inputs, outputs, weights, bias: (0..outputs).map(|o| p.1[o] * s(o)).collect() }
    }

    /// y = W x + bias (+ y's old value when `ADD`), for one row of `width` pixels.
    #[inline(always)]
    pub unsafe fn row<S: Simd, const ADD: bool>(&self, x: *const f32, xs: usize, y: *mut f32, ys: usize, width: usize) {
        let w = self.weights.as_slice().as_ptr();
        for px in (0..width).step_by(PANEL) {
            for first in (0..self.outputs).step_by(MR) {
                let (w, b) = (w.add(first * self.inputs), self.bias.as_ptr().add(first));
                let (x, y) = (x.add(px), y.add(first * ys + px));
                match self.outputs - first {
                    1 => micro::<S, 1, ADD>(self.inputs, w, b, x, xs, y, ys),
                    2 => micro::<S, 2, ADD>(self.inputs, w, b, x, xs, y, ys),
                    3 => micro::<S, 3, ADD>(self.inputs, w, b, x, xs, y, ys),
                    4 => micro::<S, 4, ADD>(self.inputs, w, b, x, xs, y, ys),
                    5 => micro::<S, 5, ADD>(self.inputs, w, b, x, xs, y, ys),
                    _ => micro::<S, MR, ADD>(self.inputs, w, b, x, xs, y, ys),
                }
            }
        }
    }
}

/// Computes `R` output channels for one panel of pixels, keeping all running sums in registers.
#[inline(always)]
unsafe fn micro<S: Simd, const R: usize, const ADD: bool>(
    inputs: usize,
    w: *const f32,
    bias: *const f32,
    x: *const f32,
    xs: usize,
    y: *mut f32,
    ys: usize,
) {
    const HALF: usize = PANEL / 2;
    // AVX2 needs 2 vectors per panel. Back ends with shorter vectors take the panel in two halves of up to 2 vectors.
    let (parts, span) = if S::LANES >= HALF { (1, PANEL) } else { (PANEL / (2 * S::LANES), 2 * S::LANES) };
    for part in 0..parts {
        let (x, y) = (x.add(part * span), y.add(part * span));
        let mut acc = [[S::splat(0.0); 2]; R];
        for r in 0..R {
            let b = S::splat(*bias.add(r));
            for v in 0..2 {
                acc[r][v] = if ADD { S::add(b, S::load(y.add(r * ys + v * S::LANES))) } else { b };
            }
        }
        let (mut w, mut x) = (w, x);
        for _ in 0..inputs {
            let (x0, x1) = (S::load(x), S::load(x.add(S::LANES)));
            for r in 0..R {
                let k = S::splat(*w.add(r));
                acc[r][0] = S::fma(k, x0, acc[r][0]);
                acc[r][1] = S::fma(k, x1, acc[r][1]);
            }
            w = w.add(R);
            x = x.add(xs);
        }
        for r in 0..R {
            S::store(y.add(r * ys), acc[r][0]);
            S::store(y.add(r * ys + S::LANES), acc[r][1]);
        }
    }
}

/// Normalises one row. `x` and `y` share the same stride.
#[inline(always)]
pub unsafe fn norm_row<S: Simd>(
    kind: Norm,
    scale: &[f32],
    shift: &[f32],
    x: *const f32,
    y: *mut f32,
    stride: usize,
    width: usize,
) {
    let c = scale.len();
    for px in (0..width).step_by(S::LANES) {
        let (x, y) = (x.add(px), y.add(px));
        let (mean, inv, clamp) = match kind {
            Norm::AffineClamp { clamp } => (S::splat(0.0), S::splat(1.0), clamp),
            Norm::Layer { clamp } => {
                let n = S::splat(1.0 / c as f32);
                let mut m = S::splat(0.0);
                for k in 0..c {
                    m = S::add(m, S::load(x.add(k * stride)));
                }
                let m = S::mul(m, n);
                let mut v = S::splat(0.0);
                for k in 0..c {
                    let d = S::sub(S::load(x.add(k * stride)), m);
                    v = S::fma(d, d, v);
                }
                let sd = S::sqrt(S::fma(v, n, S::splat(LN_EPS)));
                (m, S::div(S::splat(1.0), sd), clamp)
            }
        };
        let (lo, hi) = (S::splat(-clamp), S::splat(clamp));
        for k in 0..c {
            let d = S::sub(S::load(x.add(k * stride)), mean);
            let v = S::fma(d, S::mul(inv, S::splat(scale[k])), S::splat(shift[k]));
            S::store(y.add(k * stride), S::max(lo, S::min(hi, v)));
        }
    }
}

/// 3x3 depthwise convolution of 2c channels followed by the gate (first half times second half), one output row.
/// `rows` are the rows above, at, and below; pixel -1 and pixel `width` must be readable and zero at the image edge.
/// Adds each output channel's sum over the row to `sums`.
#[inline(always)]
pub unsafe fn depthwise_gate_row<S: Simd>(
    w: &[f32],
    bias: &[f32],
    rows: [*const f32; 3],
    xs: usize,
    y: *mut f32,
    ys: usize,
    width: usize,
    sums: &mut [f32],
) {
    let c = bias.len() / 2;
    for k in 0..c {
        let half = |j: usize| (w.as_ptr().add(j * 9), *bias.as_ptr().add(j), j * xs);
        let halves = [half(k), half(k + c)];
        let y = y.add(k * ys);
        let mut sum = S::splat(0.0);
        for px in (0..width).step_by(S::LANES) {
            let mut v = [S::splat(0.0); 2];
            for h in 0..2 {
                let (w, b, off) = halves[h];
                v[h] = S::splat(b);
                for r in 0..3 {
                    let p = rows[r].add(off + px);
                    v[h] = S::fma(S::splat(*w.add(r * 3)), S::load(p.sub(1)), v[h]);
                    v[h] = S::fma(S::splat(*w.add(r * 3 + 1)), S::load(p), v[h]);
                    v[h] = S::fma(S::splat(*w.add(r * 3 + 2)), S::load(p.add(1)), v[h]);
                }
            }
            let g = S::mul(v[0], v[1]);
            S::store(y.add(px), g);
            if px + S::LANES <= width {
                sum = S::add(sum, g);
            }
        }
        let mut lanes = [0.0f32; 16];
        S::store(lanes.as_mut_ptr(), sum);
        let tail = (width / S::LANES * S::LANES..width).map(|px| *y.add(px)).sum::<f32>();
        sums[k] += lanes[..S::LANES].iter().sum::<f32>() + tail;
    }
}

/// a[k] *= s[k] for each channel run.
#[inline(always)]
pub unsafe fn scale_row<S: Simd>(a: *mut f32, stride: usize, s: &[f32], width: usize) {
    for (k, &s) in s.iter().enumerate() {
        let (p, s) = (a.add(k * stride), S::splat(s));
        for px in (0..width).step_by(S::LANES) {
            S::store(p.add(px), S::mul(S::load(p.add(px)), s));
        }
    }
}

/// The gate on its own: channel k times channel k + c, written over channel k.
#[inline(always)]
pub unsafe fn gate_row<S: Simd>(a: *mut f32, stride: usize, c: usize, width: usize) {
    for k in 0..c {
        let (p, q) = (a.add(k * stride), a.add((k + c) * stride));
        for px in (0..width).step_by(S::LANES) {
            S::store(p.add(px), S::mul(S::load(p.add(px)), S::load(q.add(px))));
        }
    }
}
