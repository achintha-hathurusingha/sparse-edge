//! SparseEdge: fused, multi-core CPU inference for NAFNet-style image-restoration blocks.
//!
//! A normal framework runs one block as about twelve separate passes over the whole image. Here a block is two passes:
//! everything before the global average, then everything after it. Each row stays in cache while all its steps run.

pub mod block;
pub mod buf;
pub mod kernels;
pub mod model_file;
pub mod pool;
pub mod reference;
pub mod simd;

pub use block::{Block, Workspace};
pub use reference::{BlockWeights, Norm};
