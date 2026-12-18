// TEMPORARY diagnostic (delete after): where do ants end up, and how do they turn?
use cortex_engine::ants::{N_OUTPUTS, out};
use cortex_engine::sim::{ControllerKind, SimSetup, Simulation};
use cortex_engine::worldgen::WorldConfig;

fn main() {
    for kind in [ControllerKind::Neural, ControllerKind::Random] {
        for seed in [1u32, 2, 3, 4, 5] {
            let setup = SimSetup { world: WorldConfig::foraging(), ant_count: 200, seed, pheromones_enabled: true, controller: kind, genome: None };
            let mut sim = Simulation::new(&setup);
            let (w, h) = (sim.world.width as f32, sim.world.height as f32);
            let mut turn_sum = 0.0f32; let mut turn_abs = 0.0f32; let mut n = 0.0f32;
            let mut blocked0 = sim.metrics.blocked_moves;
            for t in 0..1200 {
                sim.step();
                if t == 599 { blocked0 = sim.metrics.blocked_moves; }
                if t >= 600 {
                    for a in 0..sim.ants.count { let tr = sim.ants.outputs[a*N_OUTPUTS+out::TURN]; turn_sum += tr; turn_abs += tr.abs(); n += 1.0; }
                }
            }
            let mut edge = 0; let mut alive = 0;
            for a in 0..sim.ants.count {
                if sim.ants.alive[a] == 0 { continue; } alive += 1;
                let (x, y) = (sim.ants.x[a], sim.ants.y[a]);
                if x < 3.0 || y < 3.0 || x > w - 3.0 || y > h - 3.0 { edge += 1; }
            }
            println!("{:?} seed {seed}: at edge {:.0}% | mean turn {:+.2} mean|turn| {:.2} | blocked/ant/tick {:.2}",
                kind, 100.0*edge as f32/alive as f32, turn_sum/n, turn_abs/n,
                (sim.metrics.blocked_moves-blocked0) as f32/(600.0*alive as f32));
        }
    }
}
