//! The fast block must match PyTorch, match the plain reference code, and not change with the thread count.
use sparse_edge::{
    model_file::{self, Model},
    reference, Block, BlockWeights, Norm, Workspace,
};

/// Small repeatable random numbers in [-1, 1).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * scale).collect()
    }
}

fn run(b: &BlockWeights, x: &[f32], h: usize, w: usize, threads: usize) -> Vec<f32> {
    let mut out = vec![f32::NAN; x.len()]; // NaN shows up if any pixel is left unwritten
    Block::new(b).forward(x, &mut out, h, w, &mut Workspace::new(threads));
    out
}

fn assert_close(got: &[f32], want: &[f32], what: &str) {
    let size = want.iter().fold(1.0f32, |m, v| m.max(v.abs()));
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= 2e-5 * size, "{what}: value {i} is {g}, expected {w}");
    }
}

#[test]
fn regression_matches_pytorch() {
    let mut n = 0;
    for f in std::fs::read_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden")).unwrap() {
        let path = f.unwrap().path();
        let c = model_file::read(&path).unwrap();
        let Model::Block(weights) = &c.model else { continue };
        assert_close(&reference::forward(weights, &c.x, c.h, c.w), &c.y, &format!("reference {path:?}"));
        for t in [1, 3, 4] {
            assert_close(&run(weights, &c.x, c.h, c.w, t), &c.y, &format!("fast, {t} threads {path:?}"));
        }
        n += 1;
    }
    assert!(n >= 5, "golden files are missing");
}

#[test]
fn matches_reference_on_awkward_shapes() {
    let mut rng = Rng(42);
    let inf = f32::INFINITY;
    for (c, norm) in
        [(1, Norm::Layer { clamp: inf }), (7, Norm::AffineClamp { clamp: 0.5 }), (11, Norm::Layer { clamp: 1.0 })]
    {
        let b = BlockWeights::from_flat(c, norm, &rng.vec(BlockWeights::len(c), 0.7));
        for (h, w) in [(1, 1), (1, 40), (2, 15), (3, 16), (5, 17), (8, 31), (9, 33)] {
            let x = rng.vec(c * h * w, 1.0);
            let want = reference::forward(&b, &x, h, w);
            for t in [1, 2, 4, 16] {
                assert_close(&run(&b, &x, h, w, t), &want, &format!("c={c} {h}x{w} threads={t}"));
            }
        }
    }
}

#[test]
fn thread_count_does_not_change_a_single_bit() {
    let mut rng = Rng(7);
    let b = BlockWeights::from_flat(24, Norm::Layer { clamp: 32.0 }, &rng.vec(BlockWeights::len(24), 0.3));
    let x = rng.vec(24 * 37 * 50, 1.0);
    let one = run(&b, &x, 37, 50, 1);
    for t in 2..=8 {
        let many = run(&b, &x, 37, 50, t);
        assert!(one.iter().zip(&many).all(|(a, b)| a.to_bits() == b.to_bits()), "{t} threads differ from 1");
    }
}

#[test]
fn workspace_can_be_reused_for_another_size() {
    let mut rng = Rng(9);
    let b = BlockWeights::from_flat(6, Norm::Layer { clamp: 32.0 }, &rng.vec(BlockWeights::len(6), 0.5));
    let (block, mut ws) = (Block::new(&b), Workspace::new(3));
    for (h, w) in [(9, 33), (4, 5), (20, 18), (9, 33)] {
        let x = rng.vec(6 * h * w, 1.0);
        let mut out = vec![0.0; x.len()];
        block.forward(&x, &mut out, h, w, &mut ws);
        assert_close(&out, &reference::forward(&b, &x, h, w), &format!("{h}x{w}"));
    }
}

#[test]
#[should_panic(expected = "input size")]
fn wrong_input_size_is_refused() {
    let b = BlockWeights::from_flat(2, Norm::Layer { clamp: 1.0 }, &vec![0.1; BlockWeights::len(2)]);
    run(&b, &[0.0; 10], 4, 4, 2);
}
