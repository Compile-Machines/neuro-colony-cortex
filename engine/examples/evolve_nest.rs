//! Evolve colonies whose queen and larvae live only on what ants bring them. Starts from brains
//! that learned to forage by imitation; caring for the young is not shown to them, only selected
//! for. Writes the best brain so far after every check on worlds never trained on.
//! Args: out.json generations population worlds ticks ants seed [start.json]
use cortex_engine::brain::network::Brain;
use cortex_engine::learning::evolve::{EvalResult, EvolveConfig, Evolution, evaluate, validation_seed};
use cortex_engine::common::rng::{Rng, derive_seed};
use cortex_engine::environment::worldgen::WorldConfig;
use cortex_engine::learning::supervised::{PretrainConfig, Pretrainer};
use std::sync::atomic::{AtomicUsize, Ordering};

const THREADS: usize = 10;
const CHECK_WORLDS: u32 = 12;

fn parallel<T: Send + Clone + Default>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let mut out = vec![T::default(); n];
    let parts: Vec<Vec<(usize, T)>> = std::thread::scope(|s| {
        let jobs: Vec<_> = (0..THREADS)
            .map(|_| {
                s.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            return mine;
                        }
                        mine.push((i, f(i)));
                    }
                })
            })
            .collect();
        jobs.into_iter().map(|j| j.join().unwrap()).collect()
    });
    for (i, v) in parts.into_iter().flatten() {
        out[i] = v;
    }
    out
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let n = |i: usize| args[i].parse::<u32>().expect("number");
    let base = match args.get(7) {
        Some(f) => serde_json::from_str(&std::fs::read_to_string(f).expect("start file")).expect("genes"),
        None => {
            let mut p = Pretrainer::new(PretrainConfig::default(), Brain::random(&mut Rng::new(derive_seed(1, &[3]))));
            while !p.step() {}
            p.brain.genome().to_vec()
        }
    };
    let cfg = EvolveConfig { seed: n(6), population: n(2) as usize, worlds_per_eval: n(3), ticks: n(4), ant_count: n(5) as usize, nest_room: 40, elite: 4, worlds: vec![WorldConfig::foraging(), WorldConfig::walled(), WorldConfig::river(), WorldConfig::scarce()], ..EvolveConfig::default() };
    let mut evo = Evolution::new(cfg.clone(), Some(base));
    let mut best = f64::NEG_INFINITY;
    let mut first: Vec<f64> = Vec::new();
    let start = std::time::Instant::now();
    for g in 0..=n(1) {
        if g % 10 == 0 {
            // population[0] is the last generation's best (elitism); judge it on fixed unseen worlds.
            let r = parallel(CHECK_WORLDS as usize, |k| evaluate(&cfg, &evo.population[0], cfg.world_seed(validation_seed(cfg.seed, k as u32), k as u32)));
            let m = |f: fn(&EvalResult) -> f64| r.iter().map(f).sum::<f64>() / f64::from(CHECK_WORLDS);
            // Each kind of world counts equally, against what the starting brain managed there.
            let kinds = cfg.worlds.len();
            let by: Vec<f64> = (0..kinds).map(|w| r.iter().skip(w).step_by(kinds).map(|r| r.fitness).sum::<f64>() / (r.len() / kinds) as f64).collect();
            if g == 0 {
                first = by.iter().map(|v| v.abs().max(100.0)).collect();
            }
            let score = by.iter().zip(&first).map(|(v, f)| v / f).sum::<f64>() / kinds as f64;
            println!("gen {g}: unseen worlds score {score:.2} (per kind {:.0?}), born {:.1}, starved {:.1}, food {:.0}, step {:.3}, {:.0} s", by, m(|r| r.workers_born.into()), m(|r| r.workers_starved.into()), m(|r| r.food_delivered.into()), evo.mutation, start.elapsed().as_secs_f32());
            if score > best {
                best = score;
                std::fs::write(&args[0], serde_json::to_string(&evo.population[0]).unwrap()).expect("write");
            }
        }
        let tasks = evo.tasks();
        let results = parallel(tasks.len(), |k| evaluate(&cfg, &evo.population[tasks[k].0], tasks[k].1));
        evo.advance(&results);
    }
}
