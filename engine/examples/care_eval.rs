//! Can colonies keep themselves alive, and did they learn it? Runs brains on worlds never trained
//! on, of every kind. Args: worlds ticks ants first-seed room brain.json [brain.json ...]
//! (each file a JSON list of genes; untrained and foraging-only brains are always included).
use cortex_engine::brain::network::{Brain, PAIRS, gene, upgrade};
use cortex_engine::common::rng::{Rng, derive_seed};
use cortex_engine::sim::{ControllerKind, SimSetup, Simulation};
use cortex_engine::learning::supervised::{PretrainConfig, Pretrainer};
use cortex_engine::environment::worldgen::presets;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let n: Vec<u32> = args[..5].iter().map(|v| v.parse().expect("number")).collect();
    let [worlds, ticks, ants, first, room] = n[..] else { panic!("args: worlds ticks ants first-seed room brain.json ...") };
    let mut p = Pretrainer::new(PretrainConfig::default(), Brain::random(&mut Rng::new(derive_seed(1, &[3]))));
    while !p.step() {}
    let mut arms: Vec<(String, Option<Vec<f32>>)> = vec![("untrained".into(), None), ("foraging only".into(), Some(p.brain.genome().to_vec()))];
    for f in &args[5..] {
        let g = upgrade(serde_json::from_str(&std::fs::read_to_string(f).expect("brain file")).expect("genes"));
        arms.push((f.clone(), Some(g)));
    }
    // The last brain again without its second hidden layer: shows whether it came to rely on it.
    if let Some(mut g) = arms.last().and_then(|a| a.1.clone()).filter(|_| args.len() > 5) {
        g[gene::A_GATE..gene::A_GATE + PAIRS].fill(-1.0);
        arms.push(("last brain, association layer cut off".into(), Some(g)));
    }
    for preset in presets().into_iter().filter(|p| ["foraging", "walled", "river", "scarce"].contains(&p.id)) {
        println!("== {}", preset.label);
        for (name, genome) in &arms {
            let runs: Vec<[f64; 6]> = std::thread::scope(|s| {
                let jobs: Vec<_> = (0..worlds)
                    .map(|w| {
                        let (genome, world) = (genome.clone(), preset.config.clone());
                        s.spawn(move || {
                            let seed = first + w;
                            let setup = SimSetup { world, ant_count: ants as usize, seed, pheromones_enabled: true, controller: ControllerKind::Neural, genome, brain_label: None };
                            let mut sim = Simulation::new(&setup);
                            sim.set_underground(seed, room as usize);
                            sim.set_care(true);
                            sim.run(ticks);
                            let (q, l) = (sim.queen.as_ref().unwrap().stats, sim.life.as_ref().unwrap().stats);
                            let alive = sim.ants.alive.iter().filter(|&&v| v != 0).count();
                            [alive as u64, q.workers_born, l.died_hungry, l.died_old, u64::from(sim.metrics.food_delivered), q.larvae_starved].map(|v| v as f64)
                        })
                    })
                    .collect();
                jobs.into_iter().map(|j| j.join().unwrap()).collect()
            });
            let mean = |i: usize| runs.iter().map(|r| r[i]).sum::<f64>() / f64::from(worlds);
            println!("{name}: alive at the end {:.0}, born {:.1}, starved {:.1}, died old {:.1}, food {:.0}, larvae starved {:.1}; alive per world {:?}", mean(0), mean(1), mean(2), mean(3), mean(4), mean(5), runs.iter().map(|r| r[0] as u32).collect::<Vec<_>>());
        }
    }
}
