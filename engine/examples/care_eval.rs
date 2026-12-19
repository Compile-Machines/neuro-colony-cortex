//! Do ants care for their colony, and did they learn it? Colonies on worlds never trained on:
//! untrained brains, brains that only learned to forage, and evolved brains.
//! Args: evolved brain (JSON list of genes), worlds, ticks, ants, first seed, room in the nest.
use cortex_engine::brain::Brain;
use cortex_engine::learning::{OnlineLearner, Rewards, RlParams};
use cortex_engine::rng::{Rng, derive_seed};
use cortex_engine::sim::{ControllerKind, SimSetup, Simulation};
use cortex_engine::supervised::{PretrainConfig, Pretrainer};
use cortex_engine::worldgen::WorldConfig;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let evolved: Vec<f32> = serde_json::from_str(&std::fs::read_to_string(&args[0]).expect("brain file")).expect("genes");
    let n: Vec<u32> = args[1..].iter().map(|v| v.parse().expect("number")).collect();
    let [worlds, ticks, ants, first, room] = n[..] else { panic!("args: brain.json worlds ticks ants first-seed room") };
    let mut p = Pretrainer::new(PretrainConfig::default(), Brain::random(&mut Rng::new(derive_seed(1, &[3]))));
    while !p.step() {}
    let forage = p.brain.genome().to_vec();
    // Name, genes, learning during life.
    let arms = [
        ("untrained", None, false),
        ("learned foraging only", Some(forage), false),
        ("evolved", Some(evolved.clone()), false),
        ("evolved + learning in life", Some(evolved), true),
    ];
    for (name, genome, learn) in arms {
        let runs: Vec<[f64; 6]> = std::thread::scope(|s| {
            let jobs: Vec<_> = (0..worlds)
                .map(|w| {
                    let genome = genome.clone();
                    s.spawn(move || {
                        let seed = first + w;
                        let setup = SimSetup { world: WorldConfig::foraging(), ant_count: ants as usize, seed, pheromones_enabled: true, controller: ControllerKind::Neural, genome, brain_label: None };
                        let mut sim = Simulation::new(&setup);
                        sim.set_underground(seed, room as usize);
                        sim.care = true;
                        if learn {
                            sim.controller.as_neural().unwrap().learner = Some(OnlineLearner::new(ants as usize, Rewards::foraging(), RlParams::default()));
                        }
                        sim.run(ticks);
                        let q = sim.queen.as_ref().unwrap().stats;
                        let dug = sim.underground.as_ref().unwrap().stats.pellets_dug;
                        [q.workers_born, q.queen_meals, q.larva_meals, q.larvae_starved, u64::from(sim.metrics.food_delivered), dug].map(|v| v as f64)
                    })
                })
                .collect();
            jobs.into_iter().map(|j| j.join().unwrap()).collect()
        });
        let mean = |i: usize| runs.iter().map(|r| r[i]).sum::<f64>() / f64::from(worlds);
        println!("{name}: born {:.1}, queen meals {:.1}, larva meals {:.1}, starved {:.1}, food delivered {:.0}, soil dug {:.0}", mean(0), mean(1), mean(2), mean(3), mean(4), mean(5));
        println!("    born per world {:?}", runs.iter().map(|r| r[0] as u32).collect::<Vec<_>>());
    }
}
