use cortex_engine::sim::{ControllerKind, SimSetup, Simulation};
use cortex_engine::worldgen::WorldConfig;
fn main() {
    for n in [200usize, 1000] {
        let mut s = Simulation::new(&SimSetup { world: WorldConfig::foraging(), ant_count: n, seed: 1, pheromones_enabled: true, controller: ControllerKind::Neural, genome: None });
        let t = std::time::Instant::now();
        for k in 0..6 {
            s.run(250);
            let st = s.update_stats().to_vec();
            println!("{n} ants t={} firing={} links={} colonySignal={:.3} jobs s/c/b/r={}/{}/{}/{} delivered={}", st[0], st[20], st[21], st[19], st[14], st[15], st[16], st[17], st[1]);
            let _ = k;
        }
        println!("  {:.0} ticks/s native", 1500.0 / t.elapsed().as_secs_f64());
    }
}
