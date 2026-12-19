//! Life in the nest: the queen and larvae live on food that ants put down beside them. The engine
//! gives senses and physics only; these tests check those, not any scripted nursing.
use cortex_engine::ants::{N_INPUTS, N_OUTPUTS, out};
use cortex_engine::brain::{Brain, GENOME_LEN, OLD_GENOME_LEN, upgrade};
use cortex_engine::constants::carry;
use cortex_engine::queen::{Queen, STAGES, STARVE};
use cortex_engine::rng::Rng;
use cortex_engine::sim::{ControllerKind, SimSetup, Simulation};
use cortex_engine::underground::{CELLS, L, W};
use cortex_engine::worldgen::WorldConfig;

fn colony(kind: ControllerKind) -> Simulation {
    let setup = SimSetup { world: WorldConfig::foraging(), ant_count: 150, seed: 5, pheromones_enabled: true, controller: kind, genome: None, brain_label: None };
    let mut s = Simulation::new(&setup);
    s.set_underground(5, 60);
    s.care = true;
    s
}

#[test]
fn food_and_soil_are_never_lost_or_made() {
    let mut s = colony(ControllerKind::Instinct);
    for t in 1..=6000u32 {
        s.step();
        if t % 250 == 0 {
            let q = &s.queen.as_ref().unwrap().stats;
            let u = s.underground.as_ref().unwrap();
            let held = (0..s.ants.count).filter(|&a| s.ants.underground[a] != 0 && s.ants.carrying[a] == carry::FOOD).count() as u64;
            assert_eq!(q.food_used, held + u.food.len() as u64 + q.queen_meals + q.larva_meals, "tick {t}: food is held, lying or eaten");
            assert_eq!(q.food_used + q.food_store, u64::from(s.metrics.food_delivered), "tick {t}");
            let (loose, held, surface) = u.soil_accounted(&s.world, &s.ants);
            assert_eq!(loose + held + surface, u.stats.pellets_dug);
        }
    }
    assert!(s.queen.as_ref().unwrap().stats.food_used > 0);
}

#[test]
fn the_hungry_eat_what_is_put_down_beside_them() {
    let mut s = colony(ControllerKind::Random);
    s.run(500); // the first egg (tick 150) is a hungry larva by now
    let q = s.queen.as_mut().unwrap();
    let larva = q.brood.iter().find(|b| b.hungry()).expect("a hungry larva").pos;
    let before = q.stats.larva_meals;
    assert!(q.eat([larva[0], larva[1], larva[2] + 1.0]).is_some());
    assert_eq!(q.stats.larva_meals, before + 1);
    assert!(q.eat([5.0, 60.0, 5.0]).is_none(), "food far away feeds nobody");
}

#[test]
fn ants_smell_hunger_and_only_while_someone_is_hungry() {
    let mut s = colony(ControllerKind::Instinct);
    s.run(600);
    let below: Vec<usize> = (0..s.ants.count).filter(|&a| s.ants.underground[a] != 0).collect();
    let smell = |s: &Simulation, a: usize| s.ants.inputs[a * N_INPUTS + 15];
    assert!(below.iter().any(|&a| smell(&s, a) > 0.0));
    assert!((0..s.ants.count).filter(|&a| s.ants.on_surface(a)).all(|a| smell(&s, a) == 0.0));
    let (u, q) = (s.underground.as_mut().unwrap(), s.queen.as_mut().unwrap());
    while let Some(i) = q.hungry_larva([0.0; 3]) {
        q.feed_larva(i);
    }
    assert!(!q.hungry());
    u.sense(&mut s.ants, Some(q));
    assert!(below.iter().all(|&a| smell(&s, a) == 0.0));
}

#[test]
fn nothing_but_the_network_moves_an_ant_in_the_nest() {
    // Same outputs, hungry brood or not: the body does the same thing.
    let walk = |care: bool| {
        let mut s = colony(ControllerKind::Random);
        s.run(800);
        s.care = care;
        let (u, q) = (s.underground.as_mut().unwrap(), s.queen.as_mut().unwrap());
        s.ants.outputs.fill(0.0);
        for a in 0..s.ants.count {
            s.ants.outputs[a * N_OUTPUTS + out::SPEED] = 1.0;
        }
        u.act(&mut s.ants, care.then_some(q));
        u.pos.clone()
    };
    assert_eq!(walk(true), walk(false));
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
}

#[test]
fn loose_soil_lies_on_the_floor() {
    let mut s = colony(ControllerKind::Neural);
    s.run(3000);
    let u = s.underground.as_ref().unwrap();
    for c in 0..CELLS - W * L {
        if u.loose[c] > 0 && u.soil[c + W * L] == 0 {
            assert!(u.loose[c + W * L] >= 6, "pellets hang in the air at cell {c}");
        }
    }
}

#[test]
fn runs_with_care_repeat_exactly() {
    let run = || {
        let mut s = colony(ControllerKind::Neural);
        s.run(2500);
        (s.state_hash(), s.underground.as_ref().unwrap().hash())
    };
    assert_eq!(run(), run());
}

#[test]
fn older_saved_brains_still_work() {
    let new = Brain::random(&mut Rng::new(9));
    let old: Vec<f32> = new.genome()[..OLD_GENOME_LEN].to_vec();
    let up = upgrade(old.clone());
    assert_eq!(up.len(), GENOME_LEN);
    assert_eq!(up[up.len() - 20..], old[old.len() - 20..]);
    assert!(Brain::from_genome(old).is_some());
}
