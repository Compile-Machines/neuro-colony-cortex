// TEMPORARY diagnostic (deleted after tuning).
use std::time::Instant;
use cortex_engine::brain::Brain;
use cortex_engine::evolve::{EvolveConfig, Evolution, run_generation, validate};
use cortex_engine::rng::{Rng, derive_seed};
use cortex_engine::supervised::{PretrainConfig, Pretrainer};

fn main() {
    let mut p = Pretrainer::new(PretrainConfig::default(), Brain::random(&mut Rng::new(derive_seed(1, &[3]))));
    while !p.step() {}
    let pre = p.brain.genome().to_vec();
    let cfg = EvolveConfig { population: 16, worlds_per_eval: 2, ticks: 1200, ant_count: 100, ..Default::default() };
    for (name, base) in [("from random", None), ("from pretrained", Some(pre.clone()))] {
        let mut evo = Evolution::new(cfg.clone(), base);
        let t0 = Instant::now();
        for _ in 0..12 {
            let r = run_generation(&mut evo);
            println!("{name} gen {:>2}: best {:>7.1} mean {:>7.1} mut {:.3}", r.generation, r.best, r.mean, r.mutation);
        }
        let secs = t0.elapsed().as_secs_f64() / 12.0;
        println!("{name}: {:.2}s per generation (16 x 2 evals, single thread)", secs);
        let v_best = validate(&cfg, &evo.best, 4);
        let v_first = validate(&cfg, &evo.history.first().map(|_| evo.population[0].clone()).unwrap(), 0);
        let _ = v_first;
        println!("{name}: unseen-world score of best = {v_best:.1}");
    }
    println!("unseen-world score pretrained (no evolution) = {:.1}", validate(&cfg, &pre, 4));
    println!("unseen-world score untrained = {:.1}", validate(&cfg, Brain::random(&mut Rng::new(derive_seed(1, &[3]))).genome(), 4));
}
