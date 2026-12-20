//! The queen in the founding chamber: she lays eggs (paid from her reserve, then from food the
//! foragers deliver), the brood grows, and new workers join the colony with their own brains.
use cortex_engine::colony::ants::N_HIDDEN;
use cortex_engine::colony::queen::{FOUNDING_RESERVE, LAY_EVERY, STAGES};
use cortex_engine::learning::lifetime::{OnlineLearner, Rewards, RlParams};
use cortex_engine::sim::{ControllerKind, SimSetup, Simulation};

fn sim(kind: ControllerKind) -> Simulation {
    let setup = SimSetup { world: cortex_engine::environment::worldgen::WorldConfig::foraging(), ant_count: 100, seed: 9, pheromones_enabled: true, controller: kind, genome: None, brain_label: None };
    let mut s = Simulation::new(&setup);
    s.set_underground(9, 40);
    s
}

const HATCH: u64 = STAGES[0] + STAGES[1] + STAGES[2];

#[test]
fn no_queen_without_the_nest() {
    let setup = SimSetup { world: cortex_engine::environment::worldgen::WorldConfig::foraging(), ant_count: 100, seed: 9, pheromones_enabled: true, controller: ControllerKind::Instinct, genome: None, brain_label: None };
    let mut s = Simulation::new(&setup);
    s.run(HATCH as u32 + 600);
    assert!(s.queen.is_none());
    assert_eq!(s.ants.count, 100, "the colony only grows with a queen");
}

#[test]
fn eggs_hatch_into_workers_that_live() {
    let mut s = sim(ControllerKind::Neural);
    let n = s.ants.count;
    s.controller.as_neural().unwrap().learner = Some(OnlineLearner::new(n, Rewards::foraging(), RlParams::default()));
    s.run((HATCH + LAY_EVERY * 3) as u32);
    let q = s.queen.as_ref().unwrap();
    assert!(q.stats.eggs_laid >= 3, "eggs laid: {}", q.stats.eggs_laid);
    assert!(q.stats.workers_born >= 1, "born: {}", q.stats.workers_born);
    assert_eq!(s.ants.count as u64, 100 + q.stats.workers_born);
    let born = s.ants.count - 1;
    assert_eq!(s.ants.alive[born], 1);
    // The newborn has its own brain and keeps running (and learning) without trouble.
    s.run(600);
    assert!(s.ants.count >= 101);
    assert!(s.ants.hidden[born * N_HIDDEN..(born + 1) * N_HIDDEN].iter().any(|&h| h != 0.0), "newborn's brain should be active");
}

#[test]
fn reserve_then_food() {
    let mut s = sim(ControllerKind::Random);
    // Random ants deliver (almost) nothing: after the reserve she stops laying.
    s.run((LAY_EVERY * (FOUNDING_RESERVE + 6)) as u32);
    let q = s.queen.as_ref().unwrap();
    let fed = q.stats.food_used / cortex_engine::colony::queen::EGG_COST;
    assert_eq!(q.stats.reserve, 0);
    assert_eq!(q.stats.eggs_laid, FOUNDING_RESERVE + fed, "every egg beyond the reserve is paid with food");
}

#[test]
fn queen_runs_repeat_exactly() {
    let (mut a, mut b) = (sim(ControllerKind::Neural), sim(ControllerKind::Neural));
    a.run((HATCH + 900) as u32);
    b.run((HATCH + 900) as u32);
    assert_eq!(a.ants.count, b.ants.count);
    assert_eq!(a.state_hash(), b.state_hash());
}
