//! Float buffers aligned to a 64-byte cache line.

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([f32; 16]);

#[derive(Clone, Default)]
pub struct Buf(Vec<Line>);

impl Buf {
    /// A zero-filled buffer with room for at least `n` floats.
    pub fn new(n: usize) -> Self {
        Buf(vec![Line([0.0; 16]); n.div_ceil(16)])
    }
    pub fn as_slice(&self) -> &[f32] {
        // SAFETY: Line is repr(C) and holds exactly 16 floats with no padding.
        unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast(), self.0.len() * 16) }
    }
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        // SAFETY: as above, and `&mut self` makes the access exclusive.
        unsafe { std::slice::from_raw_parts_mut(self.0.as_mut_ptr().cast(), self.0.len() * 16) }
    }
    /// Makes room for at least `n` floats. Old contents are only kept if there was room already.
    pub fn grow(&mut self, n: usize) {
        if self.0.len() * 16 < n {
            *self = Buf::new(n);
        }
    }
    pub fn first_mut(&mut self, n: usize) -> &mut [f32] {
        &mut self.as_mut_slice()[..n]
    }
}
