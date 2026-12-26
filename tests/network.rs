//! A whole network must match PyTorch from input image to output image.
use sparse_edge::{
    model_file::{self, Model},
    Network, Workspace,
};

fn cases() -> Vec<(String, model_file::Case)> {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden");
    let all = std::fs::read_dir(dir).unwrap().map(|f| f.unwrap().path());
    let all = all.map(|p| (p.display().to_string(), model_file::read(&p).unwrap()));
    all.filter(|(_, c)| matches!(c.model, Model::Network(_))).collect()
}

fn network(c: &model_file::Case) -> Network {
    match &c.model {
        Model::Network(n) => Network::new(n),
        Model::Block(_) => unreachable!(),
    }
}

fn run(c: &model_file::Case, ws: &mut Workspace) -> Vec<f32> {
    let mut out = vec![f32::NAN; c.x.len()]; // NaN shows up if any pixel is left unwritten
    network(c).forward(&c.x, &mut out, c.h, c.w, ws);
    out
}

#[test]
fn whole_network_matches_pytorch() {
    let cases = cases();
    assert!(cases.len() >= 3, "golden network files are missing");
    for (name, c) in &cases {
        let size = c.y.iter().fold(1.0f32, |m, v| m.max(v.abs()));
        for threads in [1, 3, 4] {
            for (i, (g, w)) in run(c, &mut Workspace::new(threads)).iter().zip(&c.y).enumerate() {
                assert!((g - w).abs() <= 5e-5 * size, "{name}, {threads} threads: value {i} is {g}, expected {w}");
            }
        }
    }
}

#[test]
fn network_gives_the_same_bits_for_any_thread_count() {
    for (name, c) in &cases() {
        let one = run(c, &mut Workspace::new(1));
        for threads in 2..=8 {
            let many = run(c, &mut Workspace::new(threads));
            assert!(one.iter().zip(&many).all(|(a, b)| a.to_bits() == b.to_bits()), "{name}: {threads} threads differ");
        }
    }
}

#[test]
fn one_workspace_serves_different_networks_and_repeats_exactly() {
    let (cases, mut ws) = (cases(), Workspace::new(4));
    let first: Vec<_> = cases.iter().map(|(_, c)| run(c, &mut ws)).collect();
    for ((name, c), want) in cases.iter().zip(&first).rev() {
        assert_eq!(&run(c, &mut ws), want, "{name}: old values leaked into a later run");
    }
}

#[test]
fn a_weight_list_of_the_wrong_length_is_refused() {
    use sparse_edge::{NetworkShape, NetworkWeights, Norm};
    let norm = Norm::Layer { clamp: f32::INFINITY };
    let shape = NetworkShape { width: 1, down: vec![0], middle: 0, up: vec![0], full_size_norm: norm, norm };
    let right = (27 + 1) + (8 + 2) + 8 + (27 + 3); // first, shrink, grow, last
    assert!(NetworkWeights::from_flat(shape.clone(), &vec![0.0; right]).is_ok());
    for wrong in [0, right - 1, right + 1] {
        assert!(NetworkWeights::from_flat(shape.clone(), &vec![0.0; wrong]).is_err());
    }
}
