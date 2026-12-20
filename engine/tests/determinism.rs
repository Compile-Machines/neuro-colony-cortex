use cortex_engine::sim::{ControllerKind, SimSetup, Simulation};
use cortex_engine::environment::worldgen::WorldConfig;

fn setup(world: WorldConfig, ants: usize, seed: u32) -> SimSetup {
    SimSetup { world, ant_count: ants, seed, pheromones_enabled: true, controller: ControllerKind::Neural, genome: None, brain_label: None }
}

#[test]
fn same_seed_gives_identical_runs() {
    for world in [WorldConfig::foraging(), WorldConfig::stream()] {
        let mut a = Simulation::new(&setup(world.clone(), 200, 42));
        let mut b = Simulation::new(&setup(world, 200, 42));
        for _ in 0..300 {
            a.step();
            b.step();
        }
        assert_eq!(a.state_hash(), b.state_hash());
        assert_eq!(a.metrics, b.metrics);
    }
}

#[test]
fn different_seeds_differ() {
    let mut a = Simulation::new(&setup(WorldConfig::foraging(), 200, 1));
    let mut b = Simulation::new(&setup(WorldConfig::foraging(), 200, 2));
    a.run(50);
    b.run(50);
    assert_ne!(a.state_hash(), b.state_hash());
}

#[test]
fn ant_count_clamped_to_50_1000() {
    assert_eq!(Simulation::new(&setup(WorldConfig::foraging(), 5, 1)).ants.count, 50);
    assert_eq!(Simulation::new(&setup(WorldConfig::foraging(), 5000, 1)).ants.count, 1000);
}

#[test]
fn stream_flows_from_source_to_drain() {
    let mut s = Simulation::new(&setup(WorldConfig::stream(), 50, 3));
    s.run(1500);
    assert!(s.metrics.water_sourced > 0.0);
    assert!(s.metrics.water_drained > s.metrics.water_sourced * 0.2, "{:?}", s.metrics);
}

/// Golden fingerprint: proves native (cargo test) and WebAssembly builds compute
/// the exact same run. The TypeScript test checks the WASM build against this value.
#[test]
fn golden_hash() {
    let mut s = Simulation::new(&setup(WorldConfig::stream(), 200, 12345));
    s.run(500);
    let expected = include_str!("golden_hash.txt").trim();
    let got = format!("{:08x}", s.state_hash());
    if expected == "unset" {
        panic!("golden hash not recorded yet; got {got}");
    }
    assert_eq!(got, expected);
}
