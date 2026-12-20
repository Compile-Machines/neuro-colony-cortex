//! Life in the nest: the queen and larvae live on food that ants put down beside them. The engine
//! gives senses and physics only; these tests check those, not any scripted nursing.
use cortex_engine::colony::ants::{N_HIDDEN, N_INPUTS, N_OUTPUTS, out};
use cortex_engine::brain::network::{Brain, GENOME_LEN, upgrade};
use cortex_engine::common::constants::{WADE_DEPTH, carry};
use cortex_engine::colony::queen::{Brood, Queen, STAGES, STARVE};
use cortex_engine::common::rng::Rng;
use cortex_engine::sim::{ControllerKind, SimSetup, Simulation};
use cortex_engine::colony::underground::{CELLS, L, W};
use cortex_engine::environment::worldgen::WorldConfig;

fn colony(kind: ControllerKind) -> Simulation {
    let setup = SimSetup { world: WorldConfig::foraging(), ant_count: 150, seed: 5, pheromones_enabled: true, controller: kind, genome: None, brain_label: None };
    let mut s = Simulation::new(&setup);
    s.set_underground(5, 60);
    s.set_care(true);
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
            assert_eq!(q.food_used, held + u.food.len() as u64 + q.queen_meals + q.larva_meals + s.life.as_ref().unwrap().stats.meals_below, "tick {t}: food is held, lying or eaten");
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
        s.set_care(care);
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
fn older_saved_brains_do_exactly_what_they_did() {
    // The 12-neuron brain of the last version, upgraded: the new parts change none of its actions.
    let mut rng = Rng::new(9);
    let old: Vec<f32> = (0..237).map(|_| rng.normal() as f32 * 0.4).collect();
    let up = upgrade(old.clone());
    assert_eq!(up.len(), GENOME_LEN);
    assert_eq!(up[up.len() - 4..], old[old.len() - 4..], "colony-neuron settings kept");
    let b = Brain::from_genome(old).expect("older size accepted");
    let mut cut = up.clone();
    // Deafen the new neurons (6..10 of the left half): the actions must stay the same.
    cut[6 * N_INPUTS..10 * N_INPUTS].fill(0.0);
    let c = Brain::from_genome(cut).unwrap();
    let (mut h1, mut h2, mut o1, mut o2) = ([0.0; N_HIDDEN], [0.0; N_HIDDEN], [0.0; N_OUTPUTS], [0.0; N_OUTPUTS]);
    for _ in 0..30 {
        let x: Vec<f32> = (0..N_INPUTS).map(|_| rng.next_f32()).collect();
        b.forward(&x, &mut h1, &mut o1);
        c.forward(&x, &mut h2, &mut o2);
        assert_eq!(o1, o2);
    }
    assert!(h1[6..10].iter().any(|v| *v != 0.0) && h2[6..10].iter().all(|v| *v == 0.0));
}

#[test]
fn workers_hunger_eat_age_and_die_and_newborns_take_their_place() {
    let mut s = colony(ControllerKind::Random);
    s.ants.carrying[0] = carry::FOOD;
    s.ants.energy[0] = 0.4;
    s.ants.energy[1] = 1e-6;
    s.ants.age[2] = s.ants.lifespan[2] - 1;
    s.ants.outputs[out::EAT] = 1.0; // the random controller leaves "eat" alone
    s.step();
    assert!(s.ants.energy[0] > 0.99 && s.ants.carrying[0] == carry::NONE, "ate");
    assert_eq!((s.ants.alive[1], s.ants.alive[2]), (0, 0));
    let l = s.life.as_ref().unwrap().stats;
    assert_eq!((l.meals, l.died_hungry, l.died_old), (1, 1, 1));
    // Nobody feeds the brood here, so put a pupa in: it takes a dead ant's place.
    s.run(100);
    let dead = (0..s.ants.count).filter(|&a| s.ants.alive[a] == 0).count();
    let (n, q) = (s.ants.count, s.queen.as_mut().unwrap());
    q.brood.push(Brood { pos: q.pos, age: STAGES.iter().sum(), meals: 3, unfed: 0, needs_care: true });
    s.run(2);
    assert_eq!(s.ants.count, n);
    assert!((0..n).filter(|&a| s.ants.alive[a] == 0).count() < dead + 1);
    assert_eq!(s.queen.as_ref().unwrap().stats.workers_born, 1);
}

#[test]
fn hard_worlds_are_hard_but_can_be_crossed() {
    for (name, cfg) in [("walled", WorldConfig::walled()), ("river", WorldConfig::river())] {
        for seed in 0..6 {
            let setup = SimSetup { world: cfg.clone(), ant_count: 50, seed, pheromones_enabled: true, controller: ControllerKind::Random, genome: None, brain_label: None };
            let mut s = Simulation::new(&setup);
            let w = &s.world;
            assert!((0..w.size).filter(|&c| w.food[c] > 0).all(|c| (c % w.width) as f32 >= w.food_from_x - 12.0));
            s.run(4000); // water settles and evaporates
            let w = &s.world;
            let free = |c: usize| w.wall[c] == 0 && w.water[c] <= WADE_DEPTH;
            let x = (w.width as f64 * 0.48) as usize + 1;
            let open = (0..w.height).filter(|y| free(y * w.width + x)).count();
            assert!((8..=40).contains(&open), "{name} seed {seed}: {open} of {} cells open", w.height);
        }
    }
    let setup = SimSetup { world: WorldConfig::scarce(), ant_count: 50, seed: 1, pheromones_enabled: true, controller: ControllerKind::Random, genome: None, brain_label: None };
    let mut s = Simulation::new(&setup);
    let before = (s.world.food_patches[0].x, s.world.food_patches[0].y);
    s.world.food.fill(0);
    s.run(60);
    assert_ne!(before, (s.world.food_patches[0].x, s.world.food_patches[0].y));
    assert!(s.world.food.iter().map(|&f| u32::from(f)).sum::<u32>() > 100);
}

#[test]
fn single_hidden_layer_brains_do_exactly_what_they_did() {
    // Recorded from the version with 22 senses and one hidden layer: same genes, same senses.
    const THEN: [f32; N_OUTPUTS] = [-0.28068924, 0.90229386, 0.6237379, 0.9689465, 0.034964047, 0.14515764, 0.80307466];
    let mut rng = Rng::new(9);
    let old: Vec<f32> = (0..520).map(|_| rng.normal() as f32 * 0.4).collect();
    let b = Brain::from_genome(old).expect("older size accepted");
    let (mut h, mut o) = ([0.0; N_HIDDEN], [0.0; N_OUTPUTS]);
    for _ in 0..30 {
        let mut x = [0.7; N_INPUTS]; // whatever the new senses say
        for v in &mut x[..22] {
            *v = rng.next_f32();
        }
        b.forward(&x, &mut h, &mut o);
    }
    assert_eq!(o, THEN);
}
