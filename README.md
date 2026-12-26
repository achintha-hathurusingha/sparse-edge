# SparseEdge

Runs an image-restoration network fast on an ordinary CPU. Written in Rust, with no outside libraries.

**Status:** early. It runs a whole NAFNet-style network, image in to image out, in 32-bit floats, and matches PyTorch.
All tests and timings so far use **random weights**. It cannot load a trained model yet, and sparse weights are planned
but not built.

## The idea

A normal framework runs a block as about twelve steps, and each step walks through the whole image. The image does not
fit in the CPU's fast memory (cache), so the same data is fetched from slow memory again and again.

SparseEdge walks through the image only twice:

1. **Pass A:** normalise, 1x1 convolution, 3x3 depthwise convolution, gate. One row at a time, keeping only 3 rows.
2. All threads meet to work out the average over the whole image, which the attention step needs.
3. **Pass B:** everything else, one row at a time.

Each thread owns a horizontal strip of the image. Threads swap one edge row with their neighbours instead of computing it
twice. The result is identical, bit for bit, for any number of threads.

A whole network is these blocks in a U shape. Blocks work in place, so each image size needs only one buffer.

These techniques are known (Halide, oneDNN and others use them). The goal here is a small, tested, readable engine.

## Speed

26 December 2026. Milliseconds: middle value over separate runs, with the lowest and highest in brackets. Random
weights, same input for all engines, every thread fixed to its own core.

PyTorch is timed three ways: as is, with the channels-last memory layout, and with that layout plus `torch.compile`. The
tables compare against the fastest. **Correction:** the first version of this page timed PyTorch only as is, which made
SparseEdge look better than it is (2.73x instead of 1.69x for the blocks on qbits, 4 cores). ONNX Runtime uses its default
settings. OpenVINO, TVM and other engines have not been compared yet.

- **qbits:** AMD Threadripper 2950X, PyTorch 2.13, ONNX Runtime 1.31
- **devon:** Intel Core i9-14900K, PyTorch 2.5, ONNX Runtime 1.20. Other people's jobs were running on other
  cores, so these times vary more.

### Whole network

36 blocks, 24 channels at full size, one 256x256 image, 4 cores. Five fresh runs of each engine, taking turns.

| Machine | PyTorch, as is | PyTorch, fastest way | ONNX Runtime | SparseEdge | vs best other |
|---|---|---|---|---|---|
| devon, 4 cores | 167 (163-173) | 109 (97-126), compiled | 109 (108-122) | 74 (57-75) | 1.47x |
| qbits, 4 cores | 350 (328-359) | 206 (204-209), compiled | 257 (251-264) | 107 (107-108) | 1.92x |

### Single blocks

`c24_256` means 24 channels at 256x256. The last row adds up 36 blocks; it is **not** a timing of a whole network.

**devon, 1 core(s)**, ms per block

| Block (channels_size) | PyTorch, fastest way | ONNX Runtime | SparseEdge | vs best other |
|---|---|---|---|---|
| c24_256 | 20.44 (18.01-22.59), default | 18.01 (17.83-18.07) | 7.43 (7.42-7.84) | 2.42x |
| c48_128 | 8.89 (8.85-8.96), compiled | 15.48 (15.43-15.57) | 6.68 (6.50-6.71) | 1.33x |
| c96_64 | 6.80 (6.76-7.37), compiled | 9.81 (9.77-9.83) | 5.54 (5.53-5.70) | 1.23x |
| c192_32 | 5.82 (5.74-5.86), compiled | 6.89 (6.88-6.93) | 5.08 (5.07-5.20) | 1.15x |
| c384_16 | 5.24 (5.22-5.32), compiled | 5.71 (5.67-5.77) | 5.00 (4.99-5.18) | 1.05x |
| all 36 blocks, added up | 279 | 330 | 200 | 1.39x |

**devon, 4 core(s)**, ms per block

| Block (channels_size) | PyTorch, fastest way | ONNX Runtime | SparseEdge | vs best other |
|---|---|---|---|---|
| c24_256 | 5.93 (5.78-12.85), channels last | 6.29 (6.28-6.35) | 2.62 (2.57-2.62) | 2.26x |
| c48_128 | 3.80 (3.70-3.83), channels last | 4.74 (4.62-4.78) | 2.25 (2.25-2.27) | 1.69x |
| c96_64 | 2.63 (2.59-2.72), channels last | 3.22 (3.19-3.22) | 1.87 (1.86-1.89) | 1.40x |
| c192_32 | 2.30 (2.28-2.31), channels last | 2.35 (2.08-2.37) | 1.71 (1.68-1.74) | 1.35x |
| c384_16 | 2.08 (2.06-2.09), compiled | 1.88 (1.76-1.89) | 1.75 (1.70-1.78) | 1.07x |
| all 36 blocks, added up | 103 | 110 | 69 | 1.49x |

**qbits, 1 core(s)**, ms per block

| Block (channels_size) | PyTorch, fastest way | ONNX Runtime | SparseEdge | vs best other |
|---|---|---|---|---|
| c24_256 | 52.83 (41.38-52.95), compiled | 32.24 (31.93-32.26) | 14.06 (13.96-14.11) | 2.29x |
| c48_128 | 16.57 (16.56-16.60), compiled | 26.99 (25.69-31.08) | 10.28 (10.16-10.44) | 1.61x |
| c96_64 | 11.46 (11.39-11.88), compiled | 18.43 (18.11-25.28) | 8.27 (8.22-8.30) | 1.38x |
| c192_32 | 9.13 (9.05-9.15), compiled | 12.98 (12.58-13.01) | 7.66 (7.58-7.69) | 1.19x |
| c384_16 | 8.83 (8.83-8.97), compiled | 8.38 (8.03-8.51) | 7.40 (7.38-7.44) | 1.13x |
| all 36 blocks, added up | 544 | 578 | 312 | 1.74x |

**qbits, 4 core(s)**, ms per block

| Block (channels_size) | PyTorch, fastest way | ONNX Runtime | SparseEdge | vs best other |
|---|---|---|---|---|
| c24_256 | 12.65 (12.60-12.68), compiled | 20.62 (20.58-20.66) | 4.59 (4.58-4.61) | 2.76x |
| c48_128 | 6.25 (6.23-6.25), compiled | 12.47 (10.69-12.77) | 3.18 (3.17-3.20) | 1.96x |
| c96_64 | 3.75 (3.57-3.98), compiled | 5.54 (5.51-6.71) | 2.56 (2.53-2.63) | 1.46x |
| c192_32 | 3.10 (3.02-3.13), compiled | 3.63 (3.61-3.65) | 2.34 (2.33-2.38) | 1.33x |
| c384_16 | 3.01 (3.01-3.17), compiled | 2.39 (2.37-2.41) | 2.34 (2.34-2.34) | 1.02x |
| all 36 blocks, added up | 165 | 231 | 98 | 1.69x |

The gain is largest on big images with few channels, where memory is the limit. On the smallest shape (`c384_16`) the
data already fits in cache, and SparseEdge is only 1.02-1.13x faster.

## Try it

```bash
cargo test --release
python python/bench_baselines.py /tmp/cases 1,4          # needs torch, onnx, onnxruntime; also writes the case files
python python/bench_baselines.py /tmp/cases 4 net_256    # the whole network
cargo run --release --bin bench 1,4 /tmp/cases/*.bin
python python/summarise.py                               # tables from results/
```

For a 64-bit ARM phone or board, on a computer with `adb`:

```bash
rustup target add aarch64-unknown-linux-musl
cargo build --release --target aarch64-unknown-linux-musl
adb push target/aarch64-unknown-linux-musl/release/bench /tmp/cases/*.bin /data/local/tmp/
adb shell "cd /data/local/tmp && chmod +x bench && taskset f0 ./bench 1,2,4 *.bin"
```

`taskset f0` picks CPUs 4 to 7. On many phones those are the fast cores, but check your model.

The `max_error` column compares the phone's answer with PyTorch's, so the same run also checks correctness. The tests
pass on GitHub's 64-bit ARM machines, but **speed on a phone has not been measured yet**.

## Tests

- Regression tests against outputs saved from PyTorch, and against a plain, slow version of the same block.
- Whole networks, from input image to output image, against PyTorch: four levels, sizes that need padding, a tiny image.
- Odd image sizes, down to 1x1, with more threads than rows.
- 1 to 8 threads must give exactly the same bits.
- The thread pool: every thread runs every job once, and each meeting point has one leader.

## Files

| File | What it does |
|---|---|
| `src/reference.rs` | The block in plain code. Start reading here. |
| `src/kernels.rs` | The fast inner loops |
| `src/block.rs` | The two passes and the split across threads |
| `src/network.rs` | The whole network: the U shape around the blocks |
| `src/pool.rs` | Worker threads and the meeting point |
| `src/simd.rs` | One interface for AVX2 (PC) and NEON (ARM) |

Built with the help of AI coding tools.
