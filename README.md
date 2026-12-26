# SparseEdge

Runs image-restoration network blocks fast on an ordinary CPU. Written in Rust, with no outside libraries.

**Status:** early. It runs one kind of block (NAFNet style) in 32-bit floats. It does not run a whole network yet, and
sparse weights are planned but not built.

## The idea

A normal framework runs a block as about twelve steps, and each step walks through the whole image. The image does not
fit in the CPU's fast memory (cache), so the same data is fetched from slow memory again and again.

SparseEdge walks through the image only twice:

1. **Pass A:** normalise, 1x1 convolution, 3x3 depthwise convolution, gate. One row at a time, keeping only 3 rows.
2. All threads meet to work out the average over the whole image, which the attention step needs.
3. **Pass B:** everything else, one row at a time.

Each thread owns a horizontal strip of the image. Threads swap one edge row with their neighbours instead of computing it
twice. The result is identical, bit for bit, for any number of threads.

These techniques are known (Halide, oneDNN and others use them). The goal here is a small, tested, readable engine.

## Speed

26 December 2026. Time for one block in milliseconds: middle value over separate runs, with the lowest and highest in
brackets. Random weights, same input for all engines, every thread fixed to its own core. `c24_256` means 24 channels at
256x256. The last row adds up the 36 blocks of a 24-channel network; it is **not** a timing of a whole network.

- **qbits:** AMD Threadripper 2950X, PyTorch 2.13, ONNX Runtime 1.31
- **devon:** Intel Core i9-14900K, PyTorch 2.5, ONNX Runtime 1.20. Other people's jobs were running on other cores.

**devon, 1 core(s)**, ms per block

| Block (channels_size) | PyTorch | ONNX Runtime | SparseEdge | vs best other |
|---|---|---|---|---|
| c24_256 | 30.18 (23.02-30.75) | 17.82 (17.67-17.82) | 8.96 (7.44-10.48) | 1.99x |
| c48_128 | 12.22 (11.70-15.04) | 15.40 (15.32-15.52) | 6.46 (6.46-6.47) | 1.89x |
| c96_64 | 8.11 (8.10-8.20) | 9.79 (9.78-10.06) | 5.63 (5.56-5.70) | 1.44x |
| c192_32 | 6.25 (6.21-6.29) | 6.89 (6.87-6.92) | 6.03 (5.10-6.96) | 1.04x |
| c384_16 | 5.62 (5.61-5.69) | 5.66 (5.65-5.70) | 4.98 (4.98-4.99) | 1.13x |
| all 36 blocks, added up | 348 | 328 | 216 | 1.52x |

**devon, 4 core(s)**, ms per block

| Block (channels_size) | PyTorch | ONNX Runtime | SparseEdge | vs best other |
|---|---|---|---|---|
| c24_256 | 13.95 (13.33-16.00) | 5.99 (5.90-6.04) | 2.65 (2.60-2.69) | 2.26x |
| c48_128 | 4.06 (4.05-4.54) | 4.23 (4.18-4.70) | 2.27 (2.26-2.28) | 1.79x |
| c96_64 | 2.79 (2.76-2.85) | 3.19 (3.16-3.23) | 1.91 (1.90-1.91) | 1.46x |
| c192_32 | 2.35 (2.33-2.38) | 2.33 (2.09-2.34) | 1.76 (1.76-1.76) | 1.32x |
| c384_16 | 2.32 (2.31-2.33) | 1.91 (1.89-1.91) | 1.79 (1.78-1.79) | 1.07x |
| all 36 blocks, added up | 140 | 106 | 70 | 1.51x |

**qbits, 1 core(s)**, ms per block

| Block (channels_size) | PyTorch | ONNX Runtime | SparseEdge | vs best other |
|---|---|---|---|---|
| c24_256 | 55.27 (53.95-60.20) | 32.29 (32.22-32.57) | 14.01 (14.01-14.02) | 2.30x |
| c48_128 | 25.14 (24.95-27.90) | 61.00 (51.93-96.75) | 10.39 (10.32-10.46) | 2.42x |
| c96_64 | 15.10 (15.04-15.44) | 17.10 (16.25-31.56) | 8.34 (8.28-8.40) | 1.81x |
| c192_32 | 10.49 (10.49-11.00) | 12.58 (12.56-31.11) | 7.80 (7.57-8.03) | 1.35x |
| c384_16 | 9.07 (8.93-9.11) | 8.15 (8.10-8.20) | 7.47 (7.42-7.52) | 1.09x |
| all 36 blocks, added up | 626 | 699 | 315 | 1.99x |

**qbits, 4 core(s)**, ms per block

| Block (channels_size) | PyTorch | ONNX Runtime | SparseEdge | vs best other |
|---|---|---|---|---|
| c24_256 | 32.41 (26.83-35.65) | 20.70 (20.58-20.77) | 4.59 (4.58-4.59) | 4.51x |
| c48_128 | 13.44 (13.05-13.76) | 20.15 (14.14-20.27) | 3.30 (3.29-3.30) | 4.08x |
| c96_64 | 6.11 (5.83-6.81) | 6.73 (5.37-8.14) | 2.54 (2.54-2.55) | 2.41x |
| c192_32 | 4.23 (4.03-4.27) | 3.62 (3.62-7.08) | 2.35 (2.35-2.36) | 1.54x |
| c384_16 | 3.54 (3.50-3.62) | 2.52 (2.46-2.60) | 2.38 (2.36-2.40) | 1.06x |
| all 36 blocks, added up | 305 | 270 | 99 | 2.73x |

The gain is largest on big images with few channels, where memory is the limit. On the smallest shape (`c384_16`) the
data already fits in cache, and SparseEdge is only 1.06-1.13x faster.

## Try it

```bash
cargo test --release
python python/bench_baselines.py /tmp/cases 1,4   # needs torch, onnx, onnxruntime; also writes the case files
cargo run --release --bin bench 1,4 /tmp/cases/*.bin
python python/summarise.py                        # tables from results/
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
- Odd image sizes, down to 1x1, with more threads than rows.
- 1 to 8 threads must give exactly the same bits.
- The thread pool: every thread runs every job once, and each meeting point has one leader.

## Files

| File | What it does |
|---|---|
| `src/reference.rs` | The block in plain code. Start reading here. |
| `src/kernels.rs` | The fast inner loops |
| `src/block.rs` | The two passes and the split across threads |
| `src/pool.rs` | Worker threads and the meeting point |
| `src/simd.rs` | One interface for AVX2 (PC) and NEON (ARM) |

Built with the help of AI coding tools.
