use cortex_engine::brain::Brain;
use cortex_engine::learning::{OnlineLearner, RlParams, Rewards};
use cortex_engine::rng::{Rng, derive_seed};
use cortex_engine::sim::{ControllerKind, SimSetup, Simulation};
use cortex_engine::supervised::{PretrainConfig, Pretrainer};
use cortex_engine::worldgen::WorldConfig;
fn live(g: &[f32], p: Option<RlParams>, seed: u32) -> (u32, u32) {
    let setup = SimSetup { world: WorldConfig::foraging(), ant_count: 150, seed, pheromones_enabled: true, controller: ControllerKind::Neural, genome: Some(g.to_vec()), brain_label: None };
    let mut sim = Simulation::new(&setup);
    if let Some(p) = p { let n = sim.ants.count; sim.controller.as_neural().unwrap().learner = Some(OnlineLearner::new(n, Rewards::foraging(), p)); }
    sim.run(3600);
    let (d0, p0) = (sim.metrics.food_delivered, sim.metrics.food_picked_up);
    sim.run(2400);
    (sim.metrics.food_delivered - d0, sim.metrics.food_picked_up - p0)
}
#[test]
fn sweep() {
    let mut p = Pretrainer::new(PretrainConfig::default(), Brain::random(&mut Rng::new(derive_seed(1, &[3]))));
    while !p.step() {}
    let g = p.brain.genome().to_vec();
    let base: (u32, u32) = [201, 202].iter().map(|&s| live(&g, None, s)).fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    println!("fixed {base:?}");
    for (rate, cap, anchor) in [(2e-5, 0.01, 0.0005), (1e-4, 0.01, 0.0005), (3e-4, 0.01, 0.002), (3e-4, 0.002, 0.0005), (1e-3, 0.002, 0.002)] {
        let prm = RlParams { rate, max_step: cap, anchor, ..RlParams::default() };
        let r: (u32, u32) = [201, 202].iter().map(|&s| live(&g, Some(prm), s)).fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        println!("rate {rate} cap {cap} anchor {anchor}: {r:?} ({:+.0}%)", (r.0 as f32 / base.0 as f32 - 1.0) * 100.0);
    }
}
