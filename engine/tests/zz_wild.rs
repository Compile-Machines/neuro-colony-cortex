use cortex_engine::sim::{ControllerKind, SimSetup, Simulation};
use cortex_engine::worldgen::WorldConfig;
#[test]
fn wild() {
    for (n, kind) in [(200usize, ControllerKind::Instinct), (1000, ControllerKind::Neural)] {
        let setup = SimSetup { world: WorldConfig::wild(), ant_count: n, seed: 1, pheromones_enabled: true, controller: kind, genome: None, brain_label: None };
        let mut s = Simulation::new(&setup);
        s.set_underground(1, 40);
        let t = std::time::Instant::now();
        s.run(600);
        let dt = t.elapsed().as_secs_f64();
        let wet = s.world.water.iter().filter(|&&w| w > 0.02).count();
        println!("{n} ants {kind:?}: {:.0} ticks/s; wet cells {wet} of {}", 600.0 / dt, s.world.size);
        if n == 200 {
            s.run(2400);
            let wet = s.world.water.iter().filter(|&&w| w > 0.02).count();
            let st = s.update_stats().to_vec();
            println!("  after 5 min: delivered {}, wet cells {wet}, nest cell wet {}", st[1], s.world.water[s.world.cell_at(s.world.nests[0].x, s.world.nests[0].y).unwrap()]);
        }
    }
}
