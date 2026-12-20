//! The underground nest, dug by the colony's own ants: the same ants walk down the entrance
//! and come back up. Soil is conserved, the mound is only soil ants carried up and put down,
//! and runs repeat exactly.
use cortex_engine::common::constants::{carry, material};
use cortex_engine::sim::{ControllerKind, SimSetup, Simulation};
use cortex_engine::colony::underground::ROCK;
use cortex_engine::environment::worldgen::WorldConfig;

fn sim(kind: ControllerKind, room: usize) -> Simulation {
    let setup = SimSetup { world: WorldConfig::foraging(), ant_count: 120, seed: 4, pheromones_enabled: true, controller: kind, genome: None, brain_label: None };
    let mut s = Simulation::new(&setup);
    if room > 0 {
        s.set_underground(4, room);
    }
    s
}

/// Soil pellets dug, and where they all are now.
fn soil_balance(s: &Simulation) -> (u64, u64) {
    let u = s.underground.as_ref().unwrap();
    let (loose, held, surface) = u.soil_accounted(&s.world, &s.ants);
    (u.stats.pellets_dug, loose + held + surface)
}

/// Soil removed from the ground, counted from the soil grid itself (independent of the counters).
fn soil_removed(s: &Simulation, fresh: &[u8]) -> u64 {
    let u = s.underground.as_ref().unwrap();
    fresh.iter().zip(&u.soil).filter(|&(&f, _)| f != ROCK).map(|(&f, &now)| u64::from(f - now)).sum()
}

#[test]
fn worlds_start_without_surface_soil() {
    let s = sim(ControllerKind::Instinct, 0);
    assert!(s.world.material_type.iter().all(|&t| t != material::SOIL));
}

#[test]
fn underground_is_deterministic() {
    let (mut a, mut b) = (sim(ControllerKind::Neural, 40), sim(ControllerKind::Neural, 40));
    a.run(1200);
    b.run(1200);
    assert_eq!(a.underground.as_ref().unwrap().hash(), b.underground.as_ref().unwrap().hash());
    assert_eq!(a.state_hash(), b.state_hash());
}

#[test]
fn the_same_ants_go_down_dig_and_bring_soil_up() {
    let room = 40;
    let mut s = sim(ControllerKind::Instinct, room);
    let fresh = s.underground.as_ref().unwrap().soil.clone();
    let mut most_below = 0;
    let mut ever_below = vec![false; s.ants.count];
    for t in 1..=3000 {
        s.step();
        let below = (0..s.ants.count).filter(|&a| s.ants.underground[a] != 0).count();
        most_below = most_below.max(below);
        // The queen's brood hatches into new workers, so the colony can grow.
        ever_below.resize(s.ants.count, false);
        for a in 0..s.ants.count {
            ever_below[a] |= s.ants.underground[a] != 0;
        }
        if t % 250 == 0 {
            let (dug, accounted) = soil_balance(&s);
            assert_eq!(dug, accounted, "tick {t}: every pellet dug is loose, held or on the surface");
            assert_eq!(dug, soil_removed(&s, &fresh), "tick {t}: counters match the soil grid");
        }
    }
    let u = s.underground.as_ref().unwrap();
    let (_, held, surface) = u.soil_accounted(&s.world, &s.ants);
    let visitors = ever_below.iter().filter(|&&b| b).count();
    println!(
        "5 min, demonstrator: {} trips down, {} up, {} pellets dug, {} carried up, {} on the surface, {} held; {} different ants went down, at most {} at once",
        u.stats.went_down, u.stats.came_up, u.stats.pellets_dug, u.stats.pellets_carried_up, surface, held, visitors, most_below
    );
    assert!(most_below <= room, "room in the nest is respected");
    assert!(u.stats.came_up > 0 && visitors > room, "ants come back up and others take their place");
    assert!(u.stats.pellets_dug > 50 && u.stats.pellets_carried_up > 20, "soil is dug and carried up");
    assert!(surface > 0, "the mound is soil the ants put down");
    // Underground, an ant holds soil, never food.
    for a in 0..s.ants.count {
        if s.ants.underground[a] != 0 {
            assert!(matches!(s.ants.carrying[a], carry::NONE | carry::SOIL));
        }
    }
    // Soil on the surface lies outside the nest: ants cannot drop material inside it.
    for i in 0..s.world.size {
        if s.world.material_type[i] == material::SOIL {
            assert_eq!(s.world.nest[i], 0);
        }
    }
    let open = u.soil.iter().filter(|&&v| v == 0).count();
    assert!(open as u32 == u.stats.open_cells);
    println!("deepest open cell: {} cells down, {} open cells", u.stats.max_depth, open);
}

#[test]
fn skilled_ants_dig_more_than_random_ones() {
    let (mut skilled, mut random) = (sim(ControllerKind::Instinct, 40), sim(ControllerKind::Random, 40));
    skilled.run(3000);
    random.run(3000);
    let (a, b) = (skilled.underground.as_ref().unwrap().stats, random.underground.as_ref().unwrap().stats);
    println!("5 min: demonstrator dug {} and carried up {}; random dug {} and carried up {}", a.pellets_dug, a.pellets_carried_up, b.pellets_dug, b.pellets_carried_up);
    assert!(a.pellets_carried_up > b.pellets_carried_up);
    let (dug, accounted) = soil_balance(&random);
    assert_eq!(dug, accounted, "conserved with random actions too");
}

#[test]
fn closing_the_nest_brings_everyone_up() {
    let mut s = sim(ControllerKind::Instinct, 40);
    s.run(800);
    assert!(s.ants.underground.iter().any(|&u| u != 0));
    s.set_underground(4, 0);
    assert!(s.ants.underground.iter().all(|&u| u == 0));
    s.run(50);
}
