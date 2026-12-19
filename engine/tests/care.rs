//! Life in the nest: ants with minds decide to fetch food for the queen and larvae, which depend
//! on it; loose soil lies on floors; every piece of food is accounted for.
use cortex_engine::care::{HOLDING, goal};
use cortex_engine::constants::carry;
use cortex_engine::learning::Rewards;
use cortex_engine::mind::Minds;
use cortex_engine::queen::{FOUNDING_RESERVE, Queen, STAGES, STARVE};
use cortex_engine::sim::{ControllerKind, SimSetup, Simulation};
use cortex_engine::underground::{CELLS, L, W};
use cortex_engine::worldgen::WorldConfig;

/// The demonstrator forages well, so the store fills; the nest decisions are each ant's own.
fn colony(kind: ControllerKind) -> Simulation {
    let setup = SimSetup { world: WorldConfig::foraging(), ant_count: 150, seed: 5, pheromones_enabled: true, controller: kind, genome: None, brain_label: None };
    let mut s = Simulation::new(&setup);
    s.set_underground(5, 60);
    s.minds = Some(Minds::new(5, Rewards::foraging()));
    s
}

#[test]
fn ants_feed_the_queen_and_larvae_and_the_colony_grows() {
    let mut s = colony(ControllerKind::Instinct);
    for t in 1..=9000u32 {
        s.step();
        if t % 500 == 0 {
            let q = &s.queen.as_ref().unwrap().stats;
            let held = (0..s.ants.count).filter(|&a| s.ants.underground[a] != 0 && s.ants.carrying[a] == carry::FOOD).count() as u64;
            assert_eq!(q.food_used, held + q.queen_meals + q.larva_meals, "tick {t}: food taken is carried or eaten");
        }
    }
    let q = &s.queen.as_ref().unwrap().stats;
    println!("15 min: {q:?}");
    let m = &s.minds.as_ref().unwrap().nest.ants;
    let tried = |g: usize| m.iter().map(|m| m.tried.iter().map(|t| t[g]).sum::<u32>()).sum::<u32>();
    println!("decisions: instinct {}, queen {}, larvae {}, soil {}", tried(goal::INSTINCT), tried(goal::QUEEN), tried(goal::LARVAE), tried(goal::SOIL));
    let u = s.underground.as_ref().unwrap();
    let (loose, held, surface) = u.soil_accounted(&s.world, &s.ants);
    println!("soil: {loose} loose, {held} held, {surface} on the surface, {} dug", u.stats.pellets_dug);
    assert_eq!(loose + held + surface, u.stats.pellets_dug);
    assert!(q.queen_meals > 5 && q.larva_meals > 5, "{q:?}");
    assert!(q.eggs_laid > FOUNDING_RESERVE, "she lays past her reserve only because ants feed her");
    assert!(q.workers_born > 3, "{q:?}");
    // Carrying soil out works, so ants that tried it expect something from it.
    let (mut sum, mut n) = (0.0, 0);
    for m in m.iter().filter(|m| m.tried[HOLDING][goal::SOIL] > 0) {
        (sum, n) = (sum + m.value[HOLDING][goal::SOIL], n + 1);
    }
    println!("carrying soil out: {n} ants expect {:.2} on average", sum / n as f32);
    assert!(n > 10 && sum / n as f32 > 1.0);
}

#[test]
fn unfed_larvae_stop_growing_and_starve() {
    let grow = |care: bool| {
        let mut q = Queen::new(40.0, 10.6, 40.0, 0, 0);
        for t in 1..=(STAGES.iter().sum::<u64>() + u64::from(STARVE) + 400) {
            q.step(t, 0, 100, 40, care);
        }
        (q.stats.workers_born, q.stats.larvae_starved)
    };
    assert_eq!(grow(true).0, 0);
    assert!(grow(true).1 > 0);
    assert!(grow(false).0 > 0);
    let mut q = Queen::new(40.0, 10.6, 40.0, 0, 0);
    for t in 1..=2500 {
        q.step(t, 0, 100, 40, true);
        while let Some(i) = q.hungry_larva([0.0; 3]) {
            q.feed_larva(i);
        }
    }
    assert!(q.stats.workers_born > 0, "fed larvae grow up");
}

#[test]
fn loose_soil_lies_on_the_floor() {
    let mut s = colony(ControllerKind::Instinct);
    s.minds.as_mut().unwrap().choice = cortex_engine::mind::Choice::Random; // leaves more soil about
    s.run(3000);
    let u = s.underground.as_ref().unwrap();
    assert!(u.loose.iter().any(|&n| n > 0));
    for c in 0..CELLS - W * L {
        if u.loose[c] > 0 && u.soil[c + W * L] == 0 {
            assert!(u.loose[c + W * L] >= 6, "pellets hang in the air at cell {c}");
        }
    }
}

#[test]
fn nest_decisions_repeat_exactly() {
    let run = || {
        let mut s = colony(ControllerKind::Neural);
        s.run(2500);
        (s.state_hash(), s.minds.as_ref().unwrap().hash(), s.underground.as_ref().unwrap().hash())
    };
    assert_eq!(run(), run());
}
