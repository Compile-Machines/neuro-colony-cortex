//! Proof that each kind of learning really learns (Stage 3), measured on worlds not trained on.

use cortex_engine::brain::network::{BORN_PAIRS, Brain};
use cortex_engine::learning::evolve::{EvalResult, EvolveConfig, Evolution, evaluate, run_generation, validate, validation_seed};
use cortex_engine::learning::lifetime::{OnlineLearner, RlParams, Rewards};
use cortex_engine::common::rng::{Rng, derive_seed};
use cortex_engine::sim::{ControllerKind, SimSetup, Simulation};
use cortex_engine::learning::supervised::{PretrainConfig, Pretrainer};
use cortex_engine::environment::worldgen::WorldConfig;

fn untrained() -> Vec<f32> {
    Brain::random(&mut Rng::new(derive_seed(1, &[3]))).genome().to_vec()
}

fn pretrained() -> (Vec<f32>, Pretrainer) {
    let cfg = PretrainConfig { ant_count: 60, ticks: 400, rounds: 3, epochs_per_round: 2, ..Default::default() };
    let mut p = Pretrainer::new(cfg, Brain::from_genome(untrained()).unwrap());
    while !p.step() {}
    (p.brain.genome().to_vec(), p)
}

fn eval_cfg() -> EvolveConfig {
    EvolveConfig { ant_count: 100, ticks: 1500, ..Default::default() }
}

fn delivered(g: &[f32], k: u32) -> u32 {
    let cfg = eval_cfg();
    (0..k).map(|i| evaluate(&cfg, g, validation_seed(7, i)).food_delivered).sum()
}

#[test]
fn supervised_pretraining_imitates_and_forages() {
    let (pre, p) = pretrained();
    let last = p.history.last().unwrap();
    println!("held-out agreement {:.3}, turn error {:.3}", last.held_out.action_agreement, last.held_out.turn_error);
    assert!(last.held_out.action_agreement > 0.95, "imitates the demonstrator on data it never trained on");
    assert!(last.held_out.turn_error < 0.1);
    assert!(p.history.first().unwrap().train.loss > last.train.loss * 2.0, "loss went down");
    // Driving alone (no demonstrator), on unseen worlds.
    let (u, t) = (delivered(&untrained(), 3), delivered(&pre, 3));
    println!("food delivered on unseen worlds: untrained {u}, pretrained {t}");
    assert!(t > 30 && t > u * 5 + 10, "pretrained colony forages: {t} vs untrained {u}");
}

/// Deliveries and pickups in the last `tail` ticks of a life, with or without learning.
fn live(genome: &[f32], learn: bool, seed: u32, ticks: u32, tail: u32) -> (u32, u32) {
    let setup = SimSetup { world: WorldConfig::foraging(), ant_count: 150, seed, pheromones_enabled: true, controller: ControllerKind::Neural, genome: Some(genome.to_vec()), brain_label: None };
    let mut sim = Simulation::new(&setup);
    if learn {
        let n = sim.ants.count;
        sim.controller.as_neural().unwrap().learner = Some(OnlineLearner::new(n, Rewards::foraging(), RlParams::default()));
    }
    sim.run(ticks - tail);
    let (d0, p0) = (sim.metrics.food_delivered, sim.metrics.food_picked_up);
    sim.run(tail);
    (sim.metrics.food_delivered - d0, sim.metrics.food_picked_up - p0)
}

#[test]
fn personal_learning_during_life_does_not_harm_a_pretrained_colony() {
    // The schooling the app uses. (The shorter one of the other tests can leave a poor forager, and
    // learning during life makes poor foragers worse: it refines skills, it does not create them.)
    let mut p = Pretrainer::new(PretrainConfig::default(), Brain::from_genome(untrained()).unwrap());
    while !p.step() {}
    let pre = p.brain.genome().to_vec();
    let (mut fixed, mut learned, mut picks_fixed, mut picks_learned) = (0, 0, 0, 0);
    for seed in [201, 202] {
        let (d, p) = live(&pre, false, seed, 6000, 2400);
        fixed += d;
        picks_fixed += p;
        let (d, p) = live(&pre, true, seed, 6000, 2400);
        learned += d;
        picks_learned += p;
    }
    println!("last 4 min: fixed weights {fixed} delivered ({picks_fixed} picks), learning {learned} delivered ({picks_learned} picks)");
    // Each ant has its own brain and learns only from its own rewards (plus a little from ants it
    // touches). One ant meets few rewards in 10 minutes, so the measured effect is small (about
    // -1% to +6% across checks); what is asserted is that personal learning does not harm.
    assert!(learned as f32 > fixed as f32 * 0.95, "personal learning does not harm the colony: {learned} vs {fixed}");
    let _ = (picks_fixed, picks_learned);
}

#[test]
fn evolution_improves_on_unseen_worlds() {
    let (pre, _) = pretrained();
    let cfg = EvolveConfig { population: 12, worlds_per_eval: 1, ticks: 1000, ant_count: 80, ..Default::default() };
    // From random brains: better than untrained ones, for several starts. So short a run mostly
    // stops them doing harm (bumping, wading); it seldom finds foraging. Schooling does that.
    let (mut v_untrained, mut v_evolved) = (0.0, 0.0);
    for seed in 1..=4 {
        let cfg = EvolveConfig { seed, ..cfg.clone() };
        let start = Brain::random(&mut Rng::new(derive_seed(seed, &[3]))).genome().to_vec();
        let mut evo = Evolution::new(cfg.clone(), None);
        for _ in 0..6 {
            run_generation(&mut evo);
        }
        let (u, e) = (validate(&cfg, &start, 3), validate(&cfg, &evo.best, 3));
        println!("unseen worlds, start {seed}: untrained {u:.1}, evolved from random {e:.1}");
        assert!(e > u);
        (v_untrained, v_evolved) = (v_untrained + u, v_evolved + e);
    }
    assert!(v_evolved > v_untrained + 50.0);
    // From the pretrained brain: improves on it.
    let mut evo = Evolution::new(cfg.clone(), Some(pre.clone()));
    for _ in 0..6 {
        run_generation(&mut evo);
    }
    let (v_pre, v_evo) = (validate(&cfg, &pre, 3), validate(&cfg, &evo.best, 3));
    println!("unseen worlds: pretrained {v_pre:.1}, pretrained + evolution {v_evo:.1}");
    assert!(v_evo > v_pre);
}

#[test]
fn evolution_is_identical_for_any_worker_count() {
    let cfg = EvolveConfig { population: 6, worlds_per_eval: 2, ticks: 200, ant_count: 50, learn_in_life: true, ..Default::default() };
    let run = |workers: usize| {
        let mut evo = Evolution::new(cfg.clone(), None);
        for _ in 0..3 {
            // Workers finish in any order; results are put back in task order.
            let tasks = evo.tasks();
            let mut results: Vec<Option<EvalResult>> = vec![None; tasks.len()];
            for w in (0..workers).rev() {
                for k in (w..tasks.len()).step_by(workers).rev() {
                    let (i, s) = tasks[k];
                    results[k] = Some(evaluate(&evo.cfg, &evo.population[i], s));
                }
            }
            let results: Vec<EvalResult> = results.into_iter().map(Option::unwrap).collect();
            evo.advance(&results);
        }
        (evo.population, evo.best_fitness)
    };
    let one = run(1);
    for w in [2, 3, 8] {
        assert_eq!(run(w), one, "{w} workers");
    }
}

#[test]
fn learning_during_life_is_deterministic() {
    let g = untrained();
    let run = || {
        let setup = SimSetup { world: WorldConfig::foraging(), ant_count: 60, seed: 5, pheromones_enabled: true, controller: ControllerKind::Neural, genome: Some(g.clone()), brain_label: None };
        let mut sim = Simulation::new(&setup);
        let n = sim.ants.count;
        sim.controller.as_neural().unwrap().learner = Some(OnlineLearner::new(n, Rewards::foraging(), RlParams::default()));
        sim.run(500);
        let nc = sim.controller.as_neural().unwrap();
        let born: Vec<Vec<f32>> = (0..n).map(|i| cortex_engine::brain::network::individual(&nc.brain, i).genome().to_vec()).collect();
        let now: Vec<Vec<f32>> = nc.ant_brains.iter().map(|b| b.genome().to_vec()).collect();
        (sim.state_hash(), now, born)
    };
    let a = run();
    assert_eq!(a, run());
    // Each ant has its own brain: they differ from each other, and learning changed some of them.
    assert_ne!(a.2[0], a.2[1], "ants are individuals");
    let changed = a.1.iter().zip(&a.2).filter(|(x, y)| x != y).count();
    assert!(changed > 0, "learning changed some brains");
    let _ = g;
}

#[test]
fn each_ant_learns_only_from_its_own_experience() {
    // Learning from contact off: an ant's weights may change only if something happened to that ant.
    let g = untrained();
    let setup = SimSetup { world: WorldConfig::foraging(), ant_count: 80, seed: 1, pheromones_enabled: true, controller: ControllerKind::Neural, genome: Some(g), brain_label: None };
    let mut sim = Simulation::new(&setup);
    let n = sim.ants.count;
    let params = RlParams { social: 0.0, ..RlParams::default() };
    sim.controller.as_neural().unwrap().learner = Some(OnlineLearner::new(n, Rewards::foraging(), params));
    let mut happened = vec![false; n];
    for _ in 0..1500 {
        sim.step();
        for a in 0..n {
            happened[a] |= sim.ants.events[a] != 0;
        }
    }
    let nc = sim.controller.as_neural().unwrap();
    let (mut changed, mut untouched) = (0, 0);
    for a in 0..n {
        let born = cortex_engine::brain::network::individual(&nc.brain, a);
        let moved = nc.ant_brains[a].genome() != born.genome();
        if moved {
            changed += 1;
            assert!(happened[a], "ant {a} changed without any experience of its own");
        } else if !happened[a] {
            untouched += 1;
        }
    }
    println!("{changed} ants learned from their own experience; {untouched} had none and kept their birth weights");
    assert!(changed > 0);
    // Brains stay separate: no two ants share weights.
    for a in 1..n {
        assert_ne!(nc.ant_brains[a].genome(), nc.ant_brains[0].genome());
    }
}

#[test]
fn pretrained_ants_dig_and_put_soil_down_on_the_surface() {
    let (pre, _) = pretrained();
    let setup = SimSetup { world: WorldConfig::foraging(), ant_count: 200, seed: 1, pheromones_enabled: true, controller: ControllerKind::Neural, genome: Some(pre), brain_label: None };
    let mut sim = Simulation::new(&setup);
    sim.set_underground(1, 40);
    sim.run(3000);
    let u = sim.underground.as_ref().unwrap();
    let (loose, held, surface) = u.soil_accounted(&sim.world, &sim.ants);
    println!("5 min, pretrained network: dug {}, carried up {}, on the surface {surface}, held {held}, loose {loose}, deepest {}", u.stats.pellets_dug, u.stats.pellets_carried_up, u.stats.max_depth);
    assert_eq!(u.stats.pellets_dug, loose + held + surface);
    assert!(u.stats.pellets_dug > 50, "they dig");
    assert!(surface > held, "soil carried up is put down, not held forever");
}

#[test]
fn ants_grow_neurons_once_they_learn_something() {
    let (pre, _) = pretrained();
    let run = |grow_at: f32| {
        let setup = SimSetup { world: WorldConfig::foraging(), ant_count: 100, seed: 3, pheromones_enabled: true, controller: ControllerKind::Neural, genome: Some(pre.clone()), brain_label: None };
        let mut sim = Simulation::new(&setup);
        let n = sim.ants.count;
        let params = RlParams { grow_at, ..RlParams::default() };
        sim.controller.as_neural().unwrap().learner = Some(OnlineLearner::new(n, Rewards::foraging(), params));
        let mut had = vec![0; n];
        for _ in 0..4000 {
            sim.step();
            let l = sim.controller.as_neural().unwrap().learner.as_ref().unwrap();
            for (a, had) in had.iter_mut().enumerate() {
                if l.grown_by(a) > *had {
                    *had = l.grown_by(a);
                    assert!(l.ant_total[a] > 0.0, "ant {a} grew without having earned anything");
                }
            }
        }
        sim
    };
    let mut sim = run(RlParams::default().grow_at);
    let nc = sim.controller.as_neural().unwrap();
    let l = nc.learner.as_ref().unwrap();
    let mut growers = 0;
    for (a, b) in nc.ant_brains.iter().enumerate() {
        assert_eq!(b.assoc_count(), 2 * BORN_PAIRS + l.grown_by(a) as usize);
        growers += usize::from(l.grown_by(a) > 0);
    }
    println!("{growers} of {} ants grew {} neurons", nc.ant_brains.len(), l.stats.grown);
    assert!(growers > 0);
    assert!(growers < nc.ant_brains.len(), "growing has to be earned");
    let mut off = run(0.0);
    let nc = off.controller.as_neural().unwrap();
    assert!(nc.ant_brains.iter().all(|b| b.assoc_count() == 2 * BORN_PAIRS));
}
