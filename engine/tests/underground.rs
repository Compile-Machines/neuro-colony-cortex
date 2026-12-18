//! The underground nest: real digging by the colony's own controller, deterministic,
//! and it never changes what happens on the surface.
use cortex_engine::sim::{ControllerKind, SimSetup, Simulation};
use cortex_engine::underground::{GROUND, HEIGHT, ROCK, WIDTH};
use cortex_engine::worldgen::WorldConfig;

fn sim(kind: ControllerKind, underground: bool) -> Simulation {
    let setup = SimSetup { world: WorldConfig::foraging(), ant_count: 120, seed: 4, pheromones_enabled: true, controller: kind, genome: None, brain_label: None };
    let mut s = Simulation::new(&setup);
    if underground {
        s.set_underground(4, 40);
    }
    s
}

#[test]
fn underground_does_not_change_the_surface() {
    for kind in [ControllerKind::Neural, ControllerKind::Instinct, ControllerKind::Random] {
        let (mut a, mut b) = (sim(kind, false), sim(kind, true));
        a.run(1500);
        b.run(1500);
        assert_eq!(a.state_hash(), b.state_hash(), "{kind:?}");
    }
}

#[test]
fn underground_is_deterministic() {
    let (mut a, mut b) = (sim(ControllerKind::Neural, true), sim(ControllerKind::Neural, true));
    a.run(1200);
    b.run(1200);
    assert_eq!(a.underground.as_ref().unwrap().hash(), b.underground.as_ref().unwrap().hash());
}

#[test]
fn digging_conserves_soil_and_skilled_workers_haul_it_out() {
    let mut skilled = sim(ControllerKind::Instinct, true);
    let mut random = sim(ControllerKind::Random, true);
    let fresh = cortex_engine::underground::Underground::new(cortex_engine::rng::derive_seed(4, &[40]), 40);
    skilled.run(3000);
    random.run(3000);
    for s in [&skilled, &random] {
        let u = s.underground.as_ref().unwrap();
        // Every pellet is somewhere: still in the soil, loose in a tunnel, carried, or on the mound.
        let soil = |v: &[u8]| -> u64 { v.iter().filter(|&&p| p != ROCK).map(|&p| u64::from(p)).sum() };
        let loose: u64 = u.loose.iter().map(|&p| u64::from(p)).sum();
        let carried: u64 = u.ants.carrying.iter().map(|&c| u64::from(c)).sum();
        let mound: u64 = u.mound.iter().map(|&m| m as u64).sum();
        assert_eq!(soil(&fresh.soil), soil(&u.soil) + loose + carried + mound);
        // Workers never stand inside soil or above ground.
        for a in 0..u.ants.count {
            let (x, y) = (u.ants.x[a] as usize, u.ants.y[a] as usize);
            assert!(y >= GROUND && y < HEIGHT && x < WIDTH && u.soil[y * WIDTH + x] == 0);
        }
    }
    let (us, ur) = (skilled.underground.as_ref().unwrap(), random.underground.as_ref().unwrap());
    println!("5 min: skilled dumped {} (depth {}), random dumped {} (depth {})", us.stats.pellets_dumped, us.stats.max_depth, ur.stats.pellets_dumped, ur.stats.max_depth);
    assert!(us.stats.pellets_dumped > 3 * ur.stats.pellets_dumped.max(1));
    assert!(us.stats.max_depth > ur.stats.max_depth);
}
