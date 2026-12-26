//! One small vector interface, three back ends: AVX2 (PC), NEON (ARM phones and boards), and plain scalar code.

/// Vector operations the kernels need.
///
/// # Safety
/// Callers must make sure the CPU supports the back end, and that pointers are valid for `LANES` floats.
pub trait Simd: Copy {
    type V: Copy;
    const LANES: usize;
    unsafe fn load(p: *const f32) -> Self::V;
    unsafe fn store(p: *mut f32, v: Self::V);
    unsafe fn splat(x: f32) -> Self::V;
    unsafe fn add(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn sub(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn mul(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn div(a: Self::V, b: Self::V) -> Self::V;
    /// a * b + c
    unsafe fn fma(a: Self::V, b: Self::V, c: Self::V) -> Self::V;
    unsafe fn sqrt(a: Self::V) -> Self::V;
    unsafe fn min(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn max(a: Self::V, b: Self::V) -> Self::V;
}

macro_rules! backend {
    ($name:ident, $v:ty, $lanes:expr, |$p:ident| $load:expr, |$sp:ident, $sv:ident| $store:expr, |$x:ident| $splat:expr,
     $add:path, $sub:path, $mul:path, $div:path, |$a:ident, $b:ident, $c:ident| $fma:expr, $sqrt:path, $min:path, $max:path) => {
        #[derive(Clone, Copy)]
        pub struct $name;
        impl Simd for $name {
            type V = $v;
            const LANES: usize = $lanes;
            #[inline(always)]
            unsafe fn load($p: *const f32) -> $v {
                $load
            }
            #[inline(always)]
            unsafe fn store($sp: *mut f32, $sv: $v) {
                $store
            }
            #[inline(always)]
            unsafe fn splat($x: f32) -> $v {
                $splat
            }
            #[inline(always)]
            unsafe fn add(a: $v, b: $v) -> $v {
                $add(a, b)
            }
            #[inline(always)]
            unsafe fn sub(a: $v, b: $v) -> $v {
                $sub(a, b)
            }
            #[inline(always)]
            unsafe fn mul(a: $v, b: $v) -> $v {
                $mul(a, b)
            }
            #[inline(always)]
            unsafe fn div(a: $v, b: $v) -> $v {
                $div(a, b)
            }
            #[inline(always)]
            unsafe fn fma($a: $v, $b: $v, $c: $v) -> $v {
                $fma
            }
            #[inline(always)]
            unsafe fn sqrt(a: $v) -> $v {
                $sqrt(a)
            }
            #[inline(always)]
            unsafe fn min(a: $v, b: $v) -> $v {
                $min(a, b)
            }
            #[inline(always)]
            unsafe fn max(a: $v, b: $v) -> $v {
                $max(a, b)
            }
        }
    };
}

use std::ops::{Add, Div, Mul, Sub};
backend!(
    Scalar,
    f32,
    1,
    |p| *p,
    |p, v| *p = v,
    |x| x,
    f32::add,
    f32::sub,
    f32::mul,
    f32::div,
    |a, b, c| a * b + c,
    f32::sqrt,
    f32::min,
    f32::max
);

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
#[cfg(target_arch = "x86_64")]
backend!(
    Avx2,
    __m256,
    8,
    |p| _mm256_loadu_ps(p),
    |p, v| _mm256_storeu_ps(p, v),
    |x| _mm256_set1_ps(x),
    _mm256_add_ps,
    _mm256_sub_ps,
    _mm256_mul_ps,
    _mm256_div_ps,
    |a, b, c| _mm256_fmadd_ps(a, b, c),
    _mm256_sqrt_ps,
    _mm256_min_ps,
    _mm256_max_ps
);

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "aarch64")]
backend!(
    Neon,
    float32x4_t,
    4,
    |p| vld1q_f32(p),
    |p, v| vst1q_f32(p, v),
    |x| vdupq_n_f32(x),
    vaddq_f32,
    vsubq_f32,
    vmulq_f32,
    vdivq_f32,
    |a, b, c| vfmaq_f32(c, a, b),
    vsqrtq_f32,
    vminq_f32,
    vmaxq_f32
);
