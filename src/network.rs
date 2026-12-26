//! A whole NAFNet-style network: a U-shape of restoration blocks.
//!
//! ```text
//! image -> 3x3 conv -> [blocks, halve size] x levels -> middle blocks
//!                          |  skip connections  |
//! image <- 3x3 conv <- [double size, add skip, blocks] x levels      (the input image is added at the end)
//! ```
//! Each level keeps one image buffer. Blocks work in place, and the way up adds into the buffer the way down left behind.

use crate::block::{edge_stride, stride, Block, Workspace};
use crate::buf::Buf;
use crate::kernels::{Pointwise, PANEL};
use crate::parallel::{dispatch, span, split_rows, Task};
use crate::pool::Pool;
use crate::reference::{BlockWeights, Norm};
use crate::simd::Simd;

/// Weights, then bias.
pub type Conv = (Vec<f32>, Vec<f32>);
/// The blocks of one level and the convolution that halves the size after them.
pub type DownLevel = (Vec<BlockWeights>, Conv);
const RGB: usize = 3;

/// The layout of a network. `down` and `up` give the number of blocks at each level.
#[derive(Clone, Debug, PartialEq)]
pub struct NetworkShape {
    pub width: usize,
    pub down: Vec<usize>, // largest image first
    pub middle: usize,
    pub up: Vec<usize>, // smallest image first
    /// Norm used in the blocks at full image size.
    pub full_size_norm: Norm,
    /// Norm used everywhere else.
    pub norm: Norm,
}

#[derive(Clone, Debug)]
pub struct NetworkWeights {
    pub shape: NetworkShape,
    pub first: Conv,          // 3x3
    pub down: Vec<DownLevel>, // blocks, then 2x2 convolution with step 2
    pub middle: Vec<BlockWeights>,
    pub up: Vec<(Vec<f32>, Vec<BlockWeights>)>, // 1x1 without bias before the pixel shuffle, then blocks
    pub last: Conv,                             // 3x3
}

/// Takes weights off the front of a flat list.
struct Reader<'a>(&'a [f32]);

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<Vec<f32>, String> {
        let (a, rest) = self.0.split_at_checked(n).ok_or("the weight list is too short")?;
        self.0 = rest;
        Ok(a.to_vec())
    }
    fn conv(&mut self, weights: usize, bias: usize) -> Result<Conv, String> {
        Ok((self.take(weights)?, self.take(bias)?))
    }
    fn blocks(&mut self, n: usize, c: usize, norm: Norm) -> Result<Vec<BlockWeights>, String> {
        (0..n).map(|_| Ok(BlockWeights::from_flat(c, norm, &self.take(BlockWeights::len(c))?))).collect()
    }
}

impl NetworkWeights {
    /// Reads all weights from one flat list, in the order of the struct fields. Fails if the length is wrong.
    pub fn from_flat(shape: NetworkShape, flat: &[f32]) -> Result<Self, String> {
        let w = shape.width;
        if shape.down.is_empty() || shape.down.len() != shape.up.len() || w == 0 {
            return Err(
                "a network needs at least one channel, and the same number of levels (one or more) down and up".into(),
            );
        }
        let norm = |c: usize| if c == w { shape.full_size_norm } else { shape.norm };
        let mut r = Reader(flat);
        let first = r.conv(w * RGB * 9, w)?;
        let (mut down, mut up, mut c) = (vec![], vec![], w);
        for &n in &shape.down {
            down.push((r.blocks(n, c, norm(c))?, r.conv(2 * c * c * 4, 2 * c)?));
            c *= 2;
        }
        let middle = r.blocks(shape.middle, c, norm(c))?;
        for &n in &shape.up {
            let grow = r.take(2 * c * c)?;
            c /= 2;
            up.push((grow, r.blocks(n, c, norm(c))?));
        }
        let last = r.conv(RGB * w * 9, RGB)?;
        if !r.0.is_empty() {
            return Err("the weight list is too long".into());
        }
        Ok(NetworkWeights { shape, first, down, middle, up, last })
    }
}

/// Memory for the network itself; the blocks have their own.
#[derive(Default)]
pub(crate) struct Buffers {
    levels: Vec<Buf>,
    image: Buf,          // the input, padded to a size every level can halve
    rows: Vec<[Buf; 2]>, // per thread: input rows, output rows
}

pub struct Network {
    width: usize,
    first: Conv3x3,
    down: Vec<(Vec<Block>, Pointwise)>,
    middle: Vec<Block>,
    up: Vec<(Pointwise, Vec<Block>)>,
    last: Conv3x3,
}

impl Network {
    pub fn new(n: &NetworkWeights) -> Self {
        let blocks = |b: &[BlockWeights]| b.iter().map(Block::new).collect::<Vec<_>>();
        // A 2x2 step-2 convolution is a 1x1 convolution on groups of 4 pixels, in the same weight order.
        Network {
            width: n.shape.width,
            first: Conv3x3::new(&n.first),
            down: n.down.iter().map(|(b, d)| (blocks(b), Pointwise::new(d, None))).collect(),
            middle: blocks(&n.middle),
            up: (n.up.iter().enumerate())
                .map(|(i, (g, b))| {
                    let outputs = 2 * (n.shape.width << (n.up.len() - i));
                    (Pointwise::new(&(g.clone(), vec![0.0; outputs]), None), blocks(b))
                })
                .collect(),
            last: Conv3x3::new(&n.last),
        }
    }

    /// Restores one RGB image. `x` and `out` hold `3 * h * w` floats, channel by channel. Any size works: the image is
    /// padded with zeros on the right and bottom, as the original NAFNet does, and the padding is cut off again.
    pub fn forward(&self, x: &[f32], out: &mut [f32], h: usize, w: usize, ws: &mut Workspace) {
        assert!(h > 0 && w > 0, "empty image");
        assert_eq!(x.len(), RGB * h * w, "input size does not match 3 * h * w");
        assert_eq!(out.len(), RGB * h * w, "output size does not match 3 * h * w");
        let depth = self.down.len();
        let (ph, pw) = (h.next_multiple_of(1 << depth), w.next_multiple_of(1 << depth));
        let size = |l: usize| (self.width << l, ph >> l, pw >> l);

        let mut mem = std::mem::take(&mut ws.net);
        mem.rows.resize_with(ws.pool.threads(), Default::default);
        mem.levels.resize_with(depth + 1, Buf::default);
        for (l, b) in mem.levels.iter_mut().enumerate() {
            let (c, h, w) = size(l);
            b.grow(c * h * w);
        }
        let image = if (ph, pw) == (h, w) {
            x
        } else {
            mem.image.grow(RGB * ph * pw);
            let p = &mut mem.image.as_mut_slice()[..RGB * ph * pw];
            p.fill(0.0);
            for (dst, src) in p.chunks_mut(ph * pw).zip(x.chunks(h * w)) {
                dst.chunks_mut(pw).zip(src.chunks(w)).for_each(|(d, s)| d[..w].copy_from_slice(s));
            }
            p
        };
        let levels = &mut mem.levels;
        let rows = &mut mem.rows;

        self.first.forward(
            image,
            None,
            levels[0].first_mut(self.width * ph * pw),
            (ph, pw),
            (ph, pw),
            &mut ws.pool,
            rows,
        );
        for (l, (blocks, shrink)) in self.down.iter().enumerate() {
            let (c, h, w) = size(l);
            let (big, small) = levels.split_at_mut(l + 1);
            let big = big[l].first_mut(c * h * w);
            blocks.iter().for_each(|b| b.forward_in_place(big, h, w, ws));
            halve(shrink, big, small[0].first_mut(c * h * w / 2), h, w, &mut ws.pool, rows);
        }
        let (c, mh, mw) = size(depth);
        self.middle.iter().for_each(|b| b.forward_in_place(levels[depth].first_mut(c * mh * mw), mh, mw, ws));
        for (i, (grow, blocks)) in self.up.iter().enumerate() {
            let l = depth - 1 - i;
            let (c, h, w) = size(l);
            let (big, small) = levels.split_at_mut(l + 1);
            let big = big[l].first_mut(c * h * w);
            double_and_add(grow, small[0].first_mut(c * h * w / 2), big, h / 2, w / 2, &mut ws.pool, rows);
            blocks.iter().for_each(|b| b.forward_in_place(big, h, w, ws));
        }
        self.last.forward(
            levels[0].first_mut(self.width * ph * pw),
            Some(x),
            out,
            (ph, pw),
            (h, w),
            &mut ws.pool,
            rows,
        );
        ws.net = mem;
    }
}

/// A 3x3 convolution, done as nine 1x1 convolutions on shifted rows whose results add up.
struct Conv3x3 {
    taps: Vec<Pointwise>,
}

impl Conv3x3 {
    fn new(p: &Conv) -> Self {
        let tap = |t: usize| {
            let w = p.0.iter().skip(t).step_by(9).copied().collect();
            Pointwise::new(&(w, if t == 0 { p.1.clone() } else { vec![0.0; p.1.len()] }), None)
        };
        Conv3x3 { taps: (0..9).map(tap).collect() }
    }

    /// `size` is the input's height and width; only the top-left `keep` part of the result is written. `add` is an
    /// image of size `keep` added to the result.
    fn forward(
        &self,
        x: &[f32],
        add: Option<&[f32]>,
        out: &mut [f32],
        size: (usize, usize),
        keep: (usize, usize),
        pool: &mut Pool,
        rows: &mut [[Buf; 2]],
    ) {
        let n = pool.threads().min(keep.0);
        let jobs = rows.iter_mut().zip(split_rows(out, keep.0, keep.1, n));
        pool.run_with(jobs, |t, (buf, out)| dispatch(Conv3x3Rows { conv: self, x, add, size, keep, t, n, buf, out }));
    }
}

struct Conv3x3Rows<'a> {
    conv: &'a Conv3x3,
    x: &'a [f32],
    add: Option<&'a [f32]>,
    size: (usize, usize),
    keep: (usize, usize),
    t: usize,
    n: usize,
    buf: &'a mut [Buf; 2],
    out: Vec<&'a mut [f32]>,
}

impl Task for Conv3x3Rows<'_> {
    #[inline(always)]
    unsafe fn run<S: Simd>(mut self) {
        let ((h, w), (kh, kw)) = (self.size, self.keep);
        let (ci, co) = (self.conv.taps[0].inputs, self.conv.taps[0].outputs);
        let (es, st) = (edge_stride(w), stride(w));
        let [a, b] = self.buf;
        a.grow(3 * ci * es);
        b.grow(co * st);
        let (a, b) = (a.as_mut_slice(), b.as_mut_slice().as_mut_ptr());
        // Slot r % 3 holds image row r, with a zero pixel on each side. Rows outside the image are all zero.
        let mut load = |r: isize| {
            let slot = &mut a[(r.rem_euclid(3) as usize) * ci * es..][..ci * es];
            slot.fill(0.0);
            if (0..h as isize).contains(&r) {
                for (dst, src) in slot.chunks_mut(es).zip(self.x.chunks(h * w)) {
                    dst[PANEL..PANEL + w].copy_from_slice(&src[r as usize * w..][..w]);
                }
            }
            slot.as_ptr()
        };
        let mine = span(self.t, self.n, kh);
        let first = mine.start as isize;
        let mut rows = [std::ptr::null(), load(first - 1), load(first)];
        for (i, r) in mine.enumerate() {
            rows = [rows[1], rows[2], load(r as isize + 1)];
            for (t, tap) in self.conv.taps.iter().enumerate() {
                let x = rows[t / 3].add(PANEL + t % 3 - 1);
                match t {
                    0 => tap.row::<S, false>(x, es, b, st, kw),
                    _ => tap.row::<S, true>(x, es, b, st, kw),
                }
            }
            for (k, o) in self.out.iter_mut().enumerate() {
                let (o, y) = (&mut o[i * kw..][..kw], std::slice::from_raw_parts(b.add(k * st), kw));
                match self.add {
                    Some(x) => {
                        let x = &x[(k * kh + r) * kw..][..kw];
                        o.iter_mut().zip(x).zip(y).for_each(|((o, x), y)| *o = x + y);
                    }
                    None => o.copy_from_slice(y),
                }
            }
        }
    }
}

/// 2x2 convolution with step 2: `x` is `c * h * w`, `out` is `2c * h/2 * w/2`.
fn halve(p: &Pointwise, x: &[f32], out: &mut [f32], h: usize, w: usize, pool: &mut Pool, rows: &mut [[Buf; 2]]) {
    let n = pool.threads().min(h / 2);
    let jobs = rows.iter_mut().zip(split_rows(out, h / 2, w / 2, n));
    pool.run_with(jobs, |t, (buf, out)| dispatch(Halve { p, x, h, w, first: span(t, n, h / 2).start, buf, out }));
}

struct Halve<'a> {
    p: &'a Pointwise,
    x: &'a [f32],
    h: usize,
    w: usize,
    first: usize,
    buf: &'a mut [Buf; 2],
    out: Vec<&'a mut [f32]>,
}

impl Task for Halve<'_> {
    #[inline(always)]
    unsafe fn run<S: Simd>(mut self) {
        let (w, half) = (self.w, self.w / 2);
        let st = stride(half);
        let [a, b] = self.buf;
        a.grow(self.p.inputs * st);
        b.grow(self.p.outputs * st);
        for i in 0..self.out[0].len() / half {
            // Pixels of each 2x2 group become 4 separate channels.
            for (tap, dst) in a.as_mut_slice().chunks_mut(st).take(self.p.inputs).enumerate() {
                let (c, dr, dq) = (tap / 4, tap / 2 % 2, tap % 2);
                let src = &self.x[(c * self.h + 2 * (self.first + i) + dr) * w..][..w];
                dst.iter_mut().zip(src.as_chunks::<2>().0).for_each(|(d, s)| *d = s[dq]);
            }
            self.p.row::<S, false>(a.as_slice().as_ptr(), st, b.as_mut_slice().as_mut_ptr(), st, half);
            for (o, y) in self.out.iter_mut().zip(b.as_slice().chunks(st)) {
                o[i * half..][..half].copy_from_slice(&y[..half]);
            }
        }
    }
}

/// 1x1 convolution, then pixel shuffle to twice the size, added to what `out` already holds (the skip connection).
/// `x` is `2c * h * w`, `out` is `c * 2h * 2w`.
fn double_and_add(
    p: &Pointwise,
    x: &[f32],
    out: &mut [f32],
    h: usize,
    w: usize,
    pool: &mut Pool,
    rows: &mut [[Buf; 2]],
) {
    let n = pool.threads().min(h);
    let jobs = rows.iter_mut().zip(split_rows(out, h, 4 * w, n)); // two output rows per input row
    pool.run_with(jobs, |t, (buf, out)| dispatch(Double { p, x, h, w, first: span(t, n, h).start, buf, out }));
}

struct Double<'a> {
    p: &'a Pointwise,
    x: &'a [f32],
    h: usize,
    w: usize,
    first: usize,
    buf: &'a mut [Buf; 2],
    out: Vec<&'a mut [f32]>,
}

impl Task for Double<'_> {
    #[inline(always)]
    unsafe fn run<S: Simd>(mut self) {
        let (h, w) = (self.h, self.w);
        let st = stride(w);
        let [a, b] = self.buf;
        a.grow(self.p.inputs * st);
        b.grow(self.p.outputs * st);
        for i in 0..self.out[0].len() / (4 * w) {
            for (dst, src) in a.as_mut_slice().chunks_mut(st).zip(self.x.chunks(h * w)) {
                dst[..w].copy_from_slice(&src[(self.first + i) * w..][..w]);
            }
            self.p.row::<S, false>(a.as_slice().as_ptr(), st, b.as_mut_slice().as_mut_ptr(), st, w);
            for (o, y) in self.out.iter_mut().zip(b.as_slice().chunks(4 * st)) {
                for (r, row) in o[i * 4 * w..][..4 * w].chunks_mut(2 * w).enumerate() {
                    let (left, right) = (&y[2 * r * st..][..w], &y[(2 * r + 1) * st..][..w]);
                    for ((d, l), r) in row.as_chunks_mut::<2>().0.iter_mut().zip(left).zip(right) {
                        d[0] += l;
                        d[1] += r;
                    }
                }
            }
        }
    }
}
