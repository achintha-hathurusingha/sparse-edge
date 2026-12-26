//! The block written in the plainest way possible. It is slow on purpose: the fast code is tested against it.

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Norm {
    /// Normalise each pixel over its channels, then scale and shift. `clamp` limits the result (use infinity for none).
    Layer { clamp: f32 },
    /// Only scale, shift and clamp. No statistics, so much cheaper.
    AffineClamp { clamp: f32 },
}

pub const LN_EPS: f32 = 1e-6;

/// Weights of one block with `c` channels, in PyTorch's order.
#[derive(Clone, Debug)]
pub struct BlockWeights {
    pub c: usize,
    pub norm: Norm,
    pub norm1: (Vec<f32>, Vec<f32>),
    pub conv1: (Vec<f32>, Vec<f32>), // 1x1, c -> 2c
    pub conv2: (Vec<f32>, Vec<f32>), // 3x3 depthwise, 2c
    pub sca: (Vec<f32>, Vec<f32>),   // 1x1 on the global average, c -> c
    pub conv3: (Vec<f32>, Vec<f32>), // 1x1, c -> c
    pub norm2: (Vec<f32>, Vec<f32>),
    pub conv4: (Vec<f32>, Vec<f32>), // 1x1, c -> 2c
    pub conv5: (Vec<f32>, Vec<f32>), // 1x1, c -> c
    pub beta: Vec<f32>,
    pub gamma: Vec<f32>,
}

impl BlockWeights {
    /// How many floats a block with `c` channels has.
    pub fn len(c: usize) -> usize {
        7 * c * c + 2 * c * 9 + 15 * c
    }

    /// Reads the weights from one flat list, in the order of the struct fields.
    pub fn from_flat(c: usize, norm: Norm, flat: &[f32]) -> Self {
        assert_eq!(flat.len(), Self::len(c), "wrong number of weights for c = {c}");
        let mut at = 0;
        let mut take = |n: usize| {
            at += n;
            flat[at - n..at].to_vec()
        };
        let mut pair = |a: usize, b: usize| (take(a), take(b));
        BlockWeights {
            c,
            norm,
            norm1: pair(c, c),
            conv1: pair(2 * c * c, 2 * c),
            conv2: pair(2 * c * 9, 2 * c),
            sca: pair(c * c, c),
            conv3: pair(c * c, c),
            norm2: pair(c, c),
            conv4: pair(2 * c * c, 2 * c),
            conv5: pair(c * c, c),
            beta: pair(c, 0).0,
            gamma: pair(c, 0).0,
        }
    }
}

fn norm(kind: Norm, p: &(Vec<f32>, Vec<f32>), x: &[f32], hw: usize) -> Vec<f32> {
    let c = p.0.len();
    let mut y = vec![0.0; x.len()];
    for i in 0..hw {
        let (mean, scale, clamp) = match kind {
            Norm::AffineClamp { clamp } => (0.0, 1.0, clamp),
            Norm::Layer { clamp } => {
                let mean = (0..c).map(|k| x[k * hw + i]).sum::<f32>() / c as f32;
                let var = (0..c).map(|k| (x[k * hw + i] - mean).powi(2)).sum::<f32>() / c as f32;
                (mean, 1.0 / (var + LN_EPS).sqrt(), clamp)
            }
        };
        for k in 0..c {
            y[k * hw + i] = ((x[k * hw + i] - mean) * scale * p.0[k] + p.1[k]).clamp(-clamp, clamp);
        }
    }
    y
}

fn conv1x1(p: &(Vec<f32>, Vec<f32>), x: &[f32], hw: usize) -> Vec<f32> {
    let (o, c) = (p.1.len(), x.len() / hw);
    let mut y = vec![0.0; o * hw];
    for j in 0..o {
        for i in 0..hw {
            y[j * hw + i] = p.1[j] + (0..c).map(|k| p.0[j * c + k] * x[k * hw + i]).sum::<f32>();
        }
    }
    y
}

fn depthwise3x3(p: &(Vec<f32>, Vec<f32>), x: &[f32], h: usize, w: usize) -> Vec<f32> {
    let mut y = vec![0.0; x.len()];
    for k in 0..p.1.len() {
        for r in 0..h {
            for q in 0..w {
                let mut s = p.1[k];
                for (dr, dq) in (0..9).map(|t| (t / 3, t % 3)) {
                    let (rr, qq) = (r + dr, q + dq); // shifted by one so they stay unsigned
                    if (1..=h).contains(&rr) && (1..=w).contains(&qq) {
                        s += p.0[k * 9 + dr * 3 + dq] * x[(k * h + rr - 1) * w + qq - 1];
                    }
                }
                y[(k * h + r) * w + q] = s;
            }
        }
    }
    y
}

fn gate(x: &[f32]) -> Vec<f32> {
    let (a, b) = x.split_at(x.len() / 2);
    a.iter().zip(b).map(|(a, b)| a * b).collect()
}

fn residual(x: &[f32], y: &[f32], scale: &[f32], hw: usize) -> Vec<f32> {
    x.iter().zip(y).enumerate().map(|(i, (x, y))| x + y * scale[i / hw]).collect()
}

/// Runs one block on an image stored channel by channel (`c * h * w` floats).
pub fn forward(b: &BlockWeights, x: &[f32], h: usize, w: usize) -> Vec<f32> {
    let hw = h * w;
    let mut a = gate(&depthwise3x3(&b.conv2, &conv1x1(&b.conv1, &norm(b.norm, &b.norm1, x, hw), hw), h, w));
    let avg: Vec<f32> = a.chunks(hw).map(|p| (p.iter().map(|&v| v as f64).sum::<f64>() / hw as f64) as f32).collect();
    let att = conv1x1(&b.sca, &avg, 1);
    a.iter_mut().enumerate().for_each(|(i, v)| *v *= att[i / hw]);
    let y = residual(x, &conv1x1(&b.conv3, &a, hw), &b.beta, hw);
    let f = conv1x1(&b.conv5, &gate(&conv1x1(&b.conv4, &norm(b.norm, &b.norm2, &y, hw), hw)), hw);
    residual(&y, &f, &b.gamma, hw)
}
