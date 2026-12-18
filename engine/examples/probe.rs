// TEMPORARY diagnostic (deleted after tuning).
use cortex_engine::brain::Brain;
use cortex_engine::learning::{OnlineLearner, RlParams, Rewards};
use cortex_engine::rng::{Rng, derive_seed};
use cortex_engine::sim::{ControllerKind, SimSetup, Simulation};
use cortex_engine::supervised::{PretrainConfig, Pretrainer};
use cortex_engine::worldgen::WorldConfig;

fn run(genome: &[f32], rate: Option<f32>, seed: u32) -> Vec<u32> {
    let setup = SimSetup { world: WorldConfig::foraging(), ant_count: 200, seed, pheromones_enabled: true, controller: ControllerKind::Neural, genome: Some(genome.to_vec()) };
    let mut sim = Simulation::new(&setup);
    if let Some(r) = rate {
        let n = sim.ants.count;
        sim.controller.as_neural().unwrap().learner = Some(OnlineLearner::new(n, Rewards::foraging(), RlParams { rate: r, ..Default::default() }));
    }
    // Food keeps appearing so learning has something to learn from all along: re-seed food every 5 min via fresh worlds is complex;
    // instead measure deliveries per 4-minute block.
    let mut blocks = Vec::new();
    let mut last = 0;
    for _ in 0..5 { sim.run(2400); blocks.push(sim.metrics.food_delivered - last); last = sim.metrics.food_delivered; }
    blocks
}

fn main() {
    let mut p = Pretrainer::new(PretrainConfig::default(), Brain::random(&mut Rng::new(derive_seed(1, &[3]))));
    while !p.step() {}
    let pre = p.brain.genome().to_vec();
    let untrained = Brain::random(&mut Rng::new(derive_seed(1, &[3]))).genome().to_vec();
    for (name, g) in [("pretrained", &pre)] { let _ = &untrained;
        for rate in [None, Some(0.002), Some(0.004)] {
            let rs: Vec<Vec<u32>> = (1..=3).map(|s| run(g, rate, 100 + s)).collect();
            let mut col = [0u32; 5]; for r in &rs { for i in 0..5 { col[i] += r[i]; } }
            println!("{name:10} rl {rate:?}: per 4 min {:?}  sum-over-seeds {:?}", rs, col);
        }
    }
}
