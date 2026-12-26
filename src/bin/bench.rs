//! Times blocks and networks from case files: `bench <threads,comma,separated> <case.bin>...`. Prints CSV.
use sparse_edge::{
    model_file::{self, Model},
    pool::Pool,
    Block, Network, Workspace,
};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("usage: bench 1,2,4 case.bin...");
        std::process::exit(2);
    }
    println!("engine,case,threads,median_ms,p90_ms,max_error");
    for path in &args[1..] {
        let case = model_file::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let mut out = vec![0.0; case.x.len()];
        type Forward = Box<dyn Fn(&[f32], &mut [f32], usize, usize, &mut Workspace)>;
        let forward: Forward = match &case.model {
            Model::Block(b) => {
                let b = Block::new(b);
                Box::new(move |x, y, h, w, ws| b.forward(x, y, h, w, ws))
            }
            Model::Network(n) => {
                let n = Network::new(n);
                Box::new(move |x, y, h, w, ws| n.forward(x, y, h, w, ws))
            }
        };
        let name = std::path::Path::new(path).file_stem().unwrap().to_string_lossy().into_owned();
        for t in args[0].split(',').map(|t| t.parse::<usize>().expect("thread count")) {
            let mut ws = Workspace::with_pool(Pool::pinned(t));
            let mut run = || {
                let t0 = Instant::now();
                forward(&case.x, &mut out, case.h, case.w, &mut ws);
                t0.elapsed().as_secs_f64() * 1e3
            };
            (0..5).for_each(|_| {
                run();
            });
            let mut ms: Vec<f64> = (0..20).map(|_| run()).collect();
            ms.sort_by(f64::total_cmp);
            let err = out.iter().zip(&case.y).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            println!("sparse-edge,{name},{t},{:.3},{:.3},{err:.1e}", (ms[9] + ms[10]) / 2.0, ms[17]);
        }
    }
}
