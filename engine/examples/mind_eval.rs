//! Compare colonies on worlds never trained on. Args: worlds, ticks, ants, first world seed.
use cortex_engine::{
    brain::Brain,
    learning::{OnlineLearner, Rewards, RlParams},
    mind::{Choice, GOAL_NAMES, Minds, N_GOALS},
    rng::{Rng, derive_seed},
};
use cortex_engine::{
    sim::{ControllerKind, SimSetup, Simulation},
    supervised::{PretrainConfig, Pretrainer},
    worldgen::WorldConfig,
};
use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering},
};
const ARMS: [&str; 5] = [
    "network only",
    "mind, learned",
    "mind, random goals",
    "network + RL",
    "mind, learned + RL",
];
fn main() {
    let a: Vec<u32> = std::env::args().skip(1).filter_map(|v| v.parse().ok()).collect();
    let (worlds, ticks, ants) = (a[0], a[1], a[2] as usize);
    let first = a[3];
    let arms = a.get(4).map_or(ARMS.len(), |&k| k as usize);
    let mut p = Pretrainer::new(PretrainConfig::default(), Brain::random(&mut Rng::new(derive_seed(1, &[3]))));
    while !p.step() {}
    let h = p.history.last().unwrap().held_out;
    println!("pretrained: agreement {:.3}, turn error {:.3}", h.action_agreement, h.turn_error);
    let g = p.brain.genome().to_vec();
    for (name, world) in [("foraging", WorldConfig::foraging()), ("stream", WorldConfig::stream())] {
        for nest in [40usize, 0] {
            let jobs: Vec<(usize, u32)> = (0..arms).flat_map(|k| (0..worlds).map(move |w| (k, w))).collect();
            let next = AtomicUsize::new(0);
            let res = Mutex::new(vec![[(0u32, 0u32); 5]; worlds as usize]);
            let goals = Mutex::new([[0u32; N_GOALS]; 5]);
            std::thread::scope(|s| {
                for _ in 0..6 {
                    s.spawn(|| {
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            let Some(&(k, w)) = jobs.get(i) else { break };
                            let seed = first + w;
                            let mut sim = Simulation::new(&SimSetup {
                                world: world.clone(),
                                ant_count: ants,
                                seed,
                                pheromones_enabled: true,
                                controller: ControllerKind::Neural,
                                genome: Some(g.clone()),
                                brain_label: None,
                            });
                            if nest > 0 {
                                sim.set_underground(seed, nest);
                            }
                            if k >= 3 {
                                let n = sim.ants.count;
                                sim.controller.as_neural().unwrap().learner =
                                    Some(OnlineLearner::new(n, Rewards::foraging(), RlParams::default()));
                            }
                            if matches!(k, 1 | 2 | 4) {
                                let mut m = Minds::new(seed, Rewards::foraging());
                                if k == 2 {
                                    m.choice = Choice::Random;
                                }
                                sim.minds = Some(m);
                            }
                            sim.run(ticks / 2);
                            let half = sim.metrics.food_delivered;
                            sim.run(ticks - ticks / 2);
                            res.lock().unwrap()[w as usize][k] = (sim.metrics.food_delivered, sim.metrics.food_delivered - half);
                            if let Some(m) = &sim.minds {
                                let mut t = goals.lock().unwrap();
                                for x in &m.ants {
                                    for s in &x.tried {
                                        for j in 0..N_GOALS {
                                            t[k][j] += s[j];
                                        }
                                    }
                                }
                            }
                        }
                    });
                }
            });
            let (res, goals) = (res.into_inner().unwrap(), goals.into_inner().unwrap());
            println!(
                "\n{name}, nest {}: delivered in {ticks} ticks, {worlds} unseen worlds",
                if nest > 0 { "open" } else { "closed" }
            );
            for k in 0..arms {
                let t: u32 = res.iter().map(|r| r[k].0).sum();
                let l: u32 = res.iter().map(|r| r[k].1).sum();
                let b: u32 = res.iter().map(|r| r[0].0).sum();
                let wins = res.iter().filter(|r| r[k].0 > r[0].0).count();
                println!(
                    "  {:20} total {t:5} ({:+.0}%)  second half {l:5}  beats network-only in {wins}/{worlds}  {:?}",
                    ARMS[k],
                    (t as f32 / b.max(1) as f32 - 1.0) * 100.0,
                    res.iter().map(|r| r[k].0).collect::<Vec<_>>()
                );
            }
            println!("  goals chosen (learned / random) {GOAL_NAMES:?}: {:?} / {:?}", goals[1], goals[2]);
        }
    }
}
