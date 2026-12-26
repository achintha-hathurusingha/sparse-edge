//! Shared helpers: splitting an image between threads, and picking the fastest code for this CPU.

use crate::simd::{Scalar, Simd};
use std::ops::Range;

/// The rows thread `t` of `n` works on, out of `h`.
pub fn span(t: usize, n: usize, h: usize) -> Range<usize> {
    t * h / n..(t + 1) * h / n
}

/// Gives each of `n` threads its own rows of every channel, so no two threads can touch the same memory.
/// `row` is the number of floats per row. Returns `parts[thread][channel]`.
pub fn split_rows(data: &mut [f32], h: usize, row: usize, n: usize) -> Vec<Vec<&mut [f32]>> {
    let mut parts: Vec<Vec<&mut [f32]>> = (0..n).map(|_| Vec::with_capacity(data.len() / (h * row))).collect();
    for mut plane in data.chunks_mut(h * row) {
        for (t, part) in parts.iter_mut().enumerate() {
            let (mine, rest) = plane.split_at_mut(span(t, n, h).len() * row);
            part.push(mine);
            plane = rest;
        }
    }
    parts
}

/// Work that can run on any vector back end.
pub trait Task {
    /// # Safety
    /// The CPU must support `S`.
    unsafe fn run<S: Simd>(self);
}

/// Runs `task` with the fastest back end this CPU has.
pub fn dispatch<T: Task>(task: T) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn go<T: Task>(task: T) {
            task.run::<crate::simd::Avx2>()
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: the CPU features were just checked.
            return unsafe { go(task) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: every 64-bit ARM CPU has NEON.
    return unsafe { task.run::<crate::simd::Neon>() };
    // SAFETY: scalar code runs anywhere.
    #[allow(unreachable_code)]
    unsafe {
        task.run::<Scalar>()
    }
}
