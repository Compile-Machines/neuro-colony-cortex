use cortex_engine::brain::Brain;
use cortex_engine::rng::{Rng, derive_seed};
use cortex_engine::sim::{ControllerKind, SimSetup, Simulation};
use cortex_engine::supervised::{PretrainConfig, Pretrainer};
use cortex_engine::underground::*;
use cortex_engine::worldgen::WorldConfig;
#[test]
fn measure() {
    let mut p = Pretrainer::new(PretrainConfig::default(), Brain::random(&mut Rng::new(derive_seed(1, &[3]))));
    while !p.step() {}
    let pre = p.brain.genome().to_vec();
    for (name, kind, g) in [("pretrained", ControllerKind::Neural, Some(pre.clone())), ("demonstrator", ControllerKind::Instinct, None), ("untrained", ControllerKind::Neural, None), ("random", ControllerKind::Random, None)] {
        let setup = SimSetup { world: WorldConfig::foraging(), ant_count: 200, seed: 1, pheromones_enabled: true, controller: kind, genome: g, brain_label: None };
        let mut sim = Simulation::new(&setup);
        sim.set_underground(1, 40);
        for m in 1..=10 {
            sim.run(600);
            if m == 2 || m == 10 {
                let u = sim.underground.as_ref().unwrap();
                println!("{name:12} {m:>2} min: dug {:>5} dumped {:>5} loose {:>5} open {:>4} depth {:>2} mound max {:>4} acts {:?}", u.stats.pellets_dug, u.stats.pellets_dumped, u.stats.pellets_left_loose, u.stats.open_cells, u.stats.max_depth, u.mound.iter().cloned().fold(0.0f32, f32::max), u.activity_counts());
            }
        }
        if name == "pretrained" {
            let u = sim.underground.as_ref().unwrap();
            for y in GROUND - 3..HEIGHT { let row: String = (0..WIDTH).map(|x| { let s = u.soil[y*WIDTH+x]; if y < GROUND { if u.mound[x] as usize >= (GROUND - y) * 3 { '^' } else { ' ' } } else if s == ROCK { '#' } else if s == 0 { if u.loose[y*WIDTH+x] > 0 {'o'} else {' '} } else { '.' } }).collect(); println!("|{row}|"); }
        }
    }
}
