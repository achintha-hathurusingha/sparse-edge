//! One restoration block, fused into two passes and split across CPU cores.
//!
//! Every thread owns a horizontal strip of the image.
//!   Pass A  norm -> 1x1 -> 3x3 depthwise -> gate. The depthwise step needs one row from each neighbour strip, so
//!           threads first compute and publish their edge rows (a "halo exchange"), then work on their own.
//!   Sync    the global average needs the whole image, so all threads meet here.
//!   Pass B  attention -> 1x1 -> add -> norm -> 1x1 -> gate -> 1x1 -> add. Each pixel is independent.

use std::sync::{Mutex, RwLock};

use crate::buf::Buf;
use crate::kernels::{depthwise_gate_row, gate_row, norm_row, scale_row, Pointwise, PANEL};
use crate::pool::{Barrier, Pool};
use crate::reference::{BlockWeights, Norm};
use crate::simd::{Scalar, Simd};

pub struct Block {
    c: usize,
    norm: Norm,
    norm1: (Vec<f32>, Vec<f32>),
    conv1: Pointwise,
    conv2: (Vec<f32>, Vec<f32>),
    sca: (Vec<f32>, Vec<f32>),
    conv3: Pointwise,
    norm2: (Vec<f32>, Vec<f32>),
    conv4: Pointwise,
    conv5: Pointwise,
}

/// Memory one thread needs. Kept between calls so nothing is allocated while running.
#[derive(Default)]
struct Scratch {
    strip: Buf,     // result of pass A for this thread's rows
    ring: [Buf; 3], // rolling 1x1 outputs, one row each
    x: Buf,
    n: Buf,
    g: Buf,
    sums: Vec<f32>, // per row, per channel
}

/// Reusable memory and worker threads. Make one and use it for every block of the same network.
pub struct Workspace {
    pool: Pool,
    shape: (usize, usize, usize),
    scratch: Vec<Scratch>,
    halo: Vec<RwLock<Buf>>, // each thread's first and last 1x1 output row
    zero: Buf,
}

impl Workspace {
    pub fn new(threads: usize) -> Self {
        Self::with_pool(Pool::new(threads))
    }

    pub fn with_pool(pool: Pool) -> Self {
        Workspace { pool, shape: (0, 0, 0), scratch: vec![], halo: vec![], zero: Buf::default() }
    }

    fn prepare(&mut self, c: usize, h: usize, w: usize) {
        if self.shape == (c, h, w) {
            return;
        }
        let n = self.pool.threads().min(h);
        let (s, e) = (stride(w), edge_stride(w));
        self.scratch = (0..n)
            .map(|t| {
                let rows = (t + 1) * h / n - t * h / n;
                Scratch {
                    strip: Buf::new(rows * c * s),
                    ring: std::array::from_fn(|_| Buf::new(2 * c * e)),
                    x: Buf::new(c * s),
                    n: Buf::new(c * s),
                    g: Buf::new(2 * c * s),
                    sums: vec![0.0; rows * c],
                }
            })
            .collect();
        self.halo = (0..n).map(|_| RwLock::new(Buf::new(4 * c * e))).collect();
        self.zero = Buf::new(2 * c * e);
        self.shape = (c, h, w);
    }
}

/// Floats between channels in a row buffer. The extra panel avoids power-of-two strides, which fight over cache slots.
fn stride(w: usize) -> usize {
    let r = w.next_multiple_of(PANEL);
    if r == PANEL {
        r
    } else {
        r + PANEL
    }
}

/// Same, with one empty panel on each side so the 3x3 step can read pixel -1 and pixel w.
fn edge_stride(w: usize) -> usize {
    w.next_multiple_of(PANEL) + 2 * PANEL
}

/// What the threads share during one call.
struct Shared<'a> {
    x: &'a [f32],
    h: usize,
    w: usize,
    halo: &'a [RwLock<Buf>],
    zero: &'a Buf,
    barrier: Barrier,
    sums: Vec<Mutex<Vec<f32>>>,
    attention: RwLock<Vec<f32>>,
}

impl Block {
    pub fn new(b: &BlockWeights) -> Self {
        Block {
            c: b.c,
            norm: b.norm,
            norm1: b.norm1.clone(),
            conv1: Pointwise::new(&b.conv1, None),
            conv2: b.conv2.clone(),
            sca: b.sca.clone(),
            conv3: Pointwise::new(&b.conv3, Some(&b.beta)),
            norm2: b.norm2.clone(),
            conv4: Pointwise::new(&b.conv4, None),
            conv5: Pointwise::new(&b.conv5, Some(&b.gamma)),
        }
    }

    /// Runs the block. `x` and `out` hold `c * h * w` floats, channel by channel (PyTorch's NCHW with N = 1).
    pub fn forward(&self, x: &[f32], out: &mut [f32], h: usize, w: usize, ws: &mut Workspace) {
        let c = self.c;
        assert!(h > 0 && w > 0, "empty image");
        assert_eq!(x.len(), c * h * w, "input size does not match c * h * w");
        assert_eq!(out.len(), c * h * w, "output size does not match c * h * w");
        ws.prepare(c, h, w);
        let n = ws.scratch.len();

        // Give every thread its own rows of every output channel, so no two threads can touch the same memory.
        let mut outs: Vec<Vec<&mut [f32]>> = (0..n).map(|_| Vec::with_capacity(c)).collect();
        for mut plane in out.chunks_mut(h * w) {
            for (t, o) in outs.iter_mut().enumerate() {
                let (mine, rest) = plane.split_at_mut(((t + 1) * h / n - t * h / n) * w);
                o.push(mine);
                plane = rest;
            }
        }
        let shared = Shared {
            x,
            h,
            w,
            halo: &ws.halo,
            zero: &ws.zero,
            barrier: Barrier::new(n),
            sums: (0..n).map(|_| Mutex::new(vec![])).collect(),
            attention: RwLock::new(vec![]),
        };
        // Each thread takes its own scratch memory and output rows; the locks are never contended.
        let jobs: Vec<_> = ws.scratch.iter_mut().zip(outs).map(|j| Mutex::new(Some(j))).collect();
        ws.pool.run(&|t| {
            if let Some((scratch, o)) = jobs.get(t).and_then(|j| j.lock().unwrap().take()) {
                self.run(t, &shared, scratch, o);
            }
        });
    }

    /// Picks the fastest code this CPU can run.
    fn run(&self, t: usize, sh: &Shared, s: &mut Scratch, out: Vec<&mut [f32]>) {
        #[cfg(target_arch = "x86_64")]
        {
            #[target_feature(enable = "avx2,fma")]
            unsafe fn go(b: &Block, t: usize, sh: &Shared, s: &mut Scratch, out: Vec<&mut [f32]>) {
                b.strip::<crate::simd::Avx2>(t, sh, s, out)
            }
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                // SAFETY: the CPU features were just checked.
                return unsafe { go(self, t, sh, s, out) };
            }
        }
        #[cfg(target_arch = "aarch64")]
        // SAFETY: every 64-bit ARM CPU has NEON.
        return unsafe { self.strip::<crate::simd::Neon>(t, sh, s, out) };
        // SAFETY: scalar code runs anywhere.
        #[allow(unreachable_code)]
        unsafe {
            self.strip::<Scalar>(t, sh, s, out)
        }
    }

    /// Everything one thread does. Pointer offsets stay inside buffers sized by `Workspace::prepare`.
    #[inline(always)]
    unsafe fn strip<S: Simd>(&self, t: usize, sh: &Shared, s: &mut Scratch, mut out: Vec<&mut [f32]>) {
        let (c, h, w, n) = (self.c, sh.h, sh.w, sh.halo.len());
        let (r0, r1) = (t * h / n, (t + 1) * h / n);
        let (st, es) = (stride(w), edge_stride(w));
        let Scratch { strip, ring, x: xb, n: nb, g: gb, sums } = s;
        let strip = strip.as_mut_slice().as_mut_ptr();
        let ring = ring.each_mut().map(|b| b.as_mut_slice().as_mut_ptr());
        let (xb, nb, gb) =
            (xb.as_mut_slice().as_mut_ptr(), nb.as_mut_slice().as_mut_ptr(), gb.as_mut_slice().as_mut_ptr());

        let load_row = |r: usize, dst: *mut f32| {
            for k in 0..c {
                let src = &sh.x[(k * h + r) * w..][..w];
                std::ptr::copy_nonoverlapping(src.as_ptr(), dst.add(k * st), w);
            }
        };
        // norm + 1x1 for image row r, written to an edge-padded row buffer.
        macro_rules! expand {
            ($r:expr, $dst:expr) => {{
                let dst: *mut f32 = $dst;
                load_row($r, xb);
                norm_row::<S>(self.norm, &self.norm1.0, &self.norm1.1, xb, nb, st, w);
                self.conv1.row::<S, false>(nb, st, dst.add(PANEL), es, w);
                if w % PANEL != 0 {
                    for k in 0..2 * c {
                        *dst.add(k * es + PANEL + w) = 0.0; // the kernel wrote past the edge here
                    }
                }
            }};
        }

        // Pass A. Publish this strip's first and last rows, wait for the neighbours to do the same.
        {
            let mut mine = sh.halo[t].write().unwrap();
            let p = mine.as_mut_slice().as_mut_ptr();
            expand!(r0, p);
            if r1 - r0 > 1 {
                expand!(r1 - 1, p.add(2 * c * es));
            } else {
                std::ptr::copy_nonoverlapping(p, p.add(2 * c * es), 2 * c * es);
            }
        }
        sh.barrier.wait();
        sums.fill(0.0);
        {
            let guard = |i: usize| sh.halo[i].read().unwrap();
            let (up, own, down) = ((t > 0).then(|| guard(t - 1)), guard(t), (t + 1 < n).then(|| guard(t + 1)));
            let last = 2 * c * es;
            let row_at = |r: isize| -> *const f32 {
                if r < 0 || r >= h as isize {
                    return sh.zero.as_slice().as_ptr();
                }
                let r = r as usize;
                if r + 1 == r0 {
                    up.as_ref().unwrap().as_slice().as_ptr().add(last)
                } else if r == r1 {
                    down.as_ref().unwrap().as_slice().as_ptr()
                } else if r == r0 {
                    own.as_slice().as_ptr()
                } else if r == r1 - 1 {
                    own.as_slice().as_ptr().add(last)
                } else {
                    ring[r % 3]
                }
            };
            for r in r0..r1 {
                if r + 2 < r1 {
                    expand!(r + 1, ring[(r + 1) % 3]);
                }
                let r_ = r as isize;
                let rows = [row_at(r_ - 1).add(PANEL), row_at(r_).add(PANEL), row_at(r_ + 1).add(PANEL)];
                let i = r - r0;
                depthwise_gate_row::<S>(
                    &self.conv2.0,
                    &self.conv2.1,
                    rows,
                    es,
                    strip.add(i * c * st),
                    st,
                    w,
                    &mut sums[i * c..][..c],
                );
            }
        }

        // Sync. One thread turns everyone's row sums into the attention values, always adding rows in image order, so
        // the answer does not depend on how many threads ran.
        *sh.sums[t].lock().unwrap() = std::mem::take(sums);
        if sh.barrier.wait() {
            *sh.attention.write().unwrap() = self.attention(sh);
        }
        sh.barrier.wait();
        *sums = std::mem::take(&mut *sh.sums[t].lock().unwrap());
        let att = sh.attention.read().unwrap();

        // Pass B.
        for r in r0..r1 {
            let i = r - r0;
            let a = strip.add(i * c * st);
            scale_row::<S>(a, st, &att, w);
            load_row(r, xb);
            self.conv3.row::<S, true>(a, st, xb, st, w);
            norm_row::<S>(self.norm, &self.norm2.0, &self.norm2.1, xb, nb, st, w);
            self.conv4.row::<S, false>(nb, st, gb, st, w);
            gate_row::<S>(gb, st, c, w);
            self.conv5.row::<S, true>(gb, st, xb, st, w);
            for (k, o) in out.iter_mut().enumerate() {
                std::ptr::copy_nonoverlapping(xb.add(k * st), o[i * w..][..w].as_mut_ptr(), w);
            }
        }
    }

    fn attention(&self, sh: &Shared) -> Vec<f32> {
        let c = self.c;
        let mut total = vec![0.0f64; c];
        for part in &sh.sums {
            for row in part.lock().unwrap().chunks(c) {
                total.iter_mut().zip(row).for_each(|(t, &v)| *t += v as f64);
            }
        }
        let n = (sh.h * sh.w) as f64;
        let avg: Vec<f32> = total.iter().map(|t| (t / n) as f32).collect();
        (0..c).map(|o| self.sca.1[o] + avg.iter().zip(&self.sca.0[o * c..]).map(|(a, w)| a * w).sum::<f32>()).collect()
    }
}
