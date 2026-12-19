//! How well colonies care for themselves on worlds never trained on: nest decisions learned by
//! each ant against the same goals picked at random. Args: worlds, ticks, ants, first seed.
use cortex_engine::brain::Brain;
use cortex_engine::learning::Rewards;
use cortex_engine::mind::{Choice, Minds};
use cortex_engine::rng::{Rng, derive_seed};
use cortex_engine::sim::{ControllerKind, SimSetup, Simulation};
use cortex_engine::supervised::{PretrainConfig, Pretrainer};
use cortex_engine::worldgen::WorldConfig;

const ARMS: [&str; 3] = ["untrained, learned", "pretrained, learned", "pretrained, random goals"];

fn main() {
    let a: Vec<u32> = std::env::args().skip(1).filter_map(|v| v.parse().ok()).collect();
    let [worlds, ticks, ants, first] = a[..] else { panic!("args: worlds ticks ants first-seed") };
    let mut p = Pretrainer::new(PretrainConfig::default(), Brain::random(&mut Rng::new(derive_seed(1, &[3]))));
    while !p.step() {}
    let genome = p.brain.genome().to_vec();
    for (k, name) in ARMS.iter().enumerate() {
        let runs: Vec<[u64; 8]> = std::thread::scope(|s| {
            let jobs: Vec<_> = (0..worlds)
                .map(|w| {
                    let genome = (k > 0).then(|| genome.clone());
                    s.spawn(move || {
                        let seed = first + w;
                        let setup = SimSetup { world: WorldConfig::foraging(), ant_count: ants as usize, seed, pheromones_enabled: true, controller: ControllerKind::Neural, genome, brain_label: None };
                        let mut sim = Simulation::new(&setup);
                        sim.set_underground(seed, 40);
                        let mut m = Minds::new(seed, Rewards::foraging());
                        m.choice = if k == 2 { Choice::Random } else { Choice::Learned };
                        sim.minds = Some(m);
                        sim.run(ticks);
                        let q = sim.queen.as_ref().unwrap().stats;
                        let u = sim.underground.as_ref().unwrap();
                        let (loose, _, _) = u.soil_accounted(&sim.world, &sim.ants);
                        [u64::from(sim.metrics.food_delivered), q.queen_meals, q.larva_meals, q.eggs_laid, q.workers_born, q.larvae_starved, u.stats.pellets_dug, loose]
                    })
                })
                .collect();
            jobs.into_iter().map(|j| j.join().unwrap()).collect()
        });
        println!("{name}: per world, {worlds} worlds, {ticks} ticks");
        for (i, what) in ["food delivered", "queen meals", "larva meals", "eggs laid", "workers born", "larvae starved", "soil dug", "soil left in tunnels"].iter().enumerate() {
            println!("  {what:22} {:7.1}   {:?}", runs.iter().map(|r| r[i]).sum::<u64>() as f64 / f64::from(worlds), runs.iter().map(|r| r[i]).collect::<Vec<_>>());
        }
    }
}
