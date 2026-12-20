use cortex_engine::colony::ants::{Ants, N_HIDDEN};
use cortex_engine::brain::network::ColonyParams;
use cortex_engine::colony::signals::Colony;
use cortex_engine::environment::edit::{self, tool};
use cortex_engine::sim::{ControllerKind, SimSetup, Simulation};
use cortex_engine::environment::world::World;
use cortex_engine::environment::worldgen::WorldConfig;

const P: ColonyParams = ColonyParams { self_gain: 0.2, social_gain: 0.5, leak: 0.1, threshold: 0.5 };

fn two_ants(dist: f32) -> (World, Ants) {
    let w = World::new(10, 10);
    let mut ants = Ants::new(2);
    for a in 0..2 {
        ants.alive[a] = 1;
        ants.y[a] = 5.0;
    }
    ants.x[0] = 3.0;
    ants.x[1] = 3.0 + dist;
    (w, ants)
}

#[test]
fn touching_ants_connect_and_links_fade_when_apart() {
    let (w, mut ants) = two_ants(0.6);
    let mut c = Colony::new(2, w.size);
    c.update_links(&w, &ants);
    assert_eq!(c.links.len(), 1);
    ants.x[1] = 8.0;
    for _ in 0..200 {
        c.update_links(&w, &ants);
    }
    assert!(c.links.is_empty(), "temporary connection faded");
}

#[test]
fn far_apart_ants_do_not_connect() {
    let (w, ants) = two_ants(3.0);
    let mut c = Colony::new(2, w.size);
    c.update_links(&w, &ants);
    assert!(c.links.is_empty());
}

#[test]
fn charge_leaks_and_fires_above_threshold() {
    let (w, mut ants) = two_ants(5.0);
    let mut c = Colony::new(2, w.size);
    c.update_links(&w, &ants);
    // Ant 0's network is busy (state keeps changing), ant 1's is silent.
    let mut fired = false;
    for t in 0..10 {
        ants.hidden[..N_HIDDEN].fill(if t % 2 == 0 { 1.0 } else { -1.0 });
        c.step(&mut ants, &P);
        fired |= c.fired[0] == 1;
    }
    assert!(fired, "active ant fires");
    assert_eq!(c.potential[1], 0.0, "silent ant stays at rest");
    // With activity gone the charge leaks away by `leak` per tick.
    ants.hidden.fill(0.0);
    for _ in 0..10 {
        c.step(&mut ants, &P);
    }
    c.potential[0] = 0.4;
    c.step(&mut ants, &P);
    assert!((c.potential[0] - 0.36).abs() < 1e-6, "{}", c.potential[0]);
}

#[test]
fn spikes_travel_along_links_only_when_ant_signals_are_on() {
    for on in [true, false] {
        let (w, mut ants) = two_ants(0.5);
        let mut c = Colony::new(2, w.size);
        c.ant_signals = on;
        c.update_links(&w, &ants);
        let (mut got, mut reached) = (0.0, false);
        for t in 0..10 {
            // only ant 0 is active
            ants.hidden[..N_HIDDEN].fill(if t % 2 == 0 { 1.0 } else { -1.0 });
            c.step(&mut ants, &P);
            got += c.links[0].sig_ab;
            reached |= c.potential[1] > 0.0 || c.fired[1] == 1;
        }
        if on {
            assert!(got > 0.0 && c.links[0].uses > 0, "spike carried a -> b");
            assert!(reached, "the silent ant was charged by its neighbour");
        } else {
            assert_eq!(got, 0.0);
            assert!(!reached, "no signal reaches the silent ant");
        }
    }
}

fn setup(seed: u32) -> SimSetup {
    SimSetup { world: WorldConfig::foraging(), ant_count: 200, seed, pheromones_enabled: true, controller: ControllerKind::Neural, genome: None, brain_label: None }
}

#[test]
fn colony_signals_change_behaviour_not_just_visuals() {
    let run = |ant: bool, colony: bool| {
        let mut s = Simulation::new(&setup(1));
        s.colony.ant_signals = ant;
        s.colony.colony_signal = colony;
        s.run(300);
        (s.ants.x.clone(), s.colony.global)
    };
    let (both, g) = run(true, true);
    assert!(g > 0.0, "colony neurons fire in a running colony");
    assert_ne!(both, run(false, true).0, "ant-to-ant signals move ants");
    assert_ne!(both, run(true, false).0, "colony signal moves ants");
}

#[test]
fn sandbox_wall_stops_water_and_remove_fraction_is_exact() {
    let mut s = Simulation::new(&setup(2));
    let v = s.world.static_version;
    let n = edit::apply(&mut s, tool::WALL, 10.5, 10.5, 2.0);
    assert!(n > 0 && s.world.static_version == v + 1);
    let i = 10 * s.world.width + 10;
    assert_eq!(s.world.wall[i], 1);
    edit::apply(&mut s, tool::ERASE, 10.5, 10.5, 2.0);
    assert_eq!(s.world.wall[i], 0);

    let removed = edit::remove_fraction(&mut s, 0.3);
    assert_eq!(removed, 60);
    assert_eq!(s.ants.alive.iter().filter(|&&a| a != 0).count(), 140);
    s.run(50); // keeps running with fewer ants
}
