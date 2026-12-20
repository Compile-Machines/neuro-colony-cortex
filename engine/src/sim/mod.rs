//! One colony in one world. Order of a tick:
//!   1. encounters form/fade links  2. colony neurons charge and fire
//!   3. ants sense  4. brains decide  5. ants act  6. environment updates
//! Everything random draws from this simulation's own seeded Rng.

mod food;
mod nest;
mod setup;
mod stats;

pub use setup::{ControllerKind, SimSetup};
pub use stats::STAT_FIELDS;

use crate::brain::controller::{Controller, RandomController};
use crate::brain::network::{Brain, NeuralController};
use crate::colony::ants::{Ants, Metrics, act_all, build_occupancy, sense_all, sense_events};
use crate::colony::signals::Colony;
use crate::common::rng::{Rng, derive_seed};
use crate::environment::field::{DEFAULT_PHEROMONE, DEFAULT_SCENT, FieldParams, step_pheromone, step_scent};
use crate::environment::water::{DEFAULT_WATER, WaterParams, step_water};
use crate::environment::world::World;
use crate::environment::worldgen::generate_world;

pub const MIN_ANTS: usize = 50;
pub const MAX_ANTS: usize = 1000;

pub struct Simulation {
    pub world: World,
    pub ants: Ants,
    pub rng: Rng,
    pub occupancy: Vec<u16>,
    pub metrics: Metrics,
    pub controller: Box<dyn Controller>,
    pub colony: Colony,
    pub tick: u64,
    pub pheromones_enabled: bool,
    pub water_params: WaterParams,
    pub pheromone_params: FieldParams,
    pub scent_params: FieldParams,
    pub last_sourced: f64,
    pub last_drained: f64,
    pub stats: [f64; STAT_FIELDS.len()],
    /// The nest underground, if switched on (off by default; it does not change the surface).
    pub underground: Option<crate::colony::underground::Underground>,
    /// The queen in the nest's founding chamber; lives while the underground nest is open.
    pub queen: Option<crate::colony::queen::Queen>,
    /// The queen and larvae live only on food that ants put down beside them (off: the simpler
    /// model for baselines, where eggs are paid from the store and larvae grow by themselves).
    pub care: bool,
    /// Workers hunger, age and die (life.rs); on together with `care`.
    pub life: Option<crate::colony::life::Life>,
    seed: u32,
    patch_moves: u32,
}

impl Simulation {
    pub fn new(setup: &SimSetup) -> Self {
        let controller: Box<dyn Controller> = match setup.controller {
            ControllerKind::Random => Box::new(RandomController),
            ControllerKind::Instinct => Box::new(crate::brain::instinct::InstinctController),
            ControllerKind::Neural => {
                let (brain, label) = match setup.genome.clone().and_then(Brain::from_genome) {
                    Some(b) => (b, setup.brain_label.clone().unwrap_or_else(|| "neural network (loaded weights)".into())),
                    None => (
                        Brain::random(&mut Rng::new(derive_seed(setup.seed, &[3]))),
                        "neural network (untrained, random weights)".into(),
                    ),
                };
                Box::new(NeuralController::new(brain, label))
            }
        };
        Self::with_controller(setup, controller)
    }

    pub fn with_controller(setup: &SimSetup, controller: Box<dyn Controller>) -> Self {
        let world = generate_world(&setup.world, derive_seed(setup.seed, &[1]));
        let mut rng = Rng::new(derive_seed(setup.seed, &[2]));
        let ants = Ants::spawn(&world, setup.ant_count.clamp(MIN_ANTS, MAX_ANTS), &mut rng);
        let occupancy = vec![0; world.size];
        let colony = Colony::new(ants.count, world.size);
        Self {
            world,
            ants,
            rng,
            occupancy,
            metrics: Metrics::default(),
            controller,
            colony,
            tick: 0,
            pheromones_enabled: setup.pheromones_enabled,
            water_params: DEFAULT_WATER,
            pheromone_params: DEFAULT_PHEROMONE,
            scent_params: DEFAULT_SCENT,
            last_sourced: 0.0,
            last_drained: 0.0,
            stats: [0.0; STAT_FIELDS.len()],
            underground: None,
            queen: None,
            care: false,
            life: None,
            seed: setup.seed,
            patch_moves: 0,
        }
    }

    pub fn step(&mut self) {
        // Take the controller out for the tick so it can be borrowed alongside the world.
        let mut c = std::mem::replace(&mut self.controller, Box::new(RandomController));
        self.step_with(c.as_mut());
        self.controller = c;
    }

    /// One tick driven by `ctrl` instead of this simulation's own controller.
    pub fn step_with(&mut self, ctrl: &mut dyn Controller) {
        build_occupancy(&self.world, &self.ants, &mut self.occupancy);
        if let Some(p) = ctrl.colony_params() {
            self.colony.update_links(&self.world, &self.ants);
            self.colony.step(&mut self.ants, &p);
        }
        sense_all(&self.world, &mut self.ants, &self.occupancy);
        if let Some(u) = &mut self.underground {
            u.settling = self.care;
            u.sense(&mut self.ants, self.queen.as_ref().filter(|_| self.care));
        }
        if let Some(l) = &self.life {
            l.sense(&mut self.ants);
        }
        sense_events(&mut self.ants);
        // One decision pass for the whole colony, above and below ground, each ant with its own brain.
        ctrl.compute(&mut self.ants, &mut self.rng);
        act_all(&mut self.world, &mut self.ants, &mut self.metrics);
        if let Some(u) = &mut self.underground {
            u.act(&mut self.ants, self.queen.as_mut().filter(|_| self.care));
            u.exchange(&self.world, &mut self.ants, &mut self.queen);
        }
        self.life_step();
        ctrl.learn(&self.ants);
        self.queen_step(ctrl);
        // Pheromones off: anything laid is wiped at once, so ants always sense zero.
        if !self.pheromones_enabled {
            self.world.pheromone.fill(0.0);
        }
        self.regrow_food();
        step_scent(&mut self.world, &self.scent_params);
        step_pheromone(&mut self.world, &self.pheromone_params);
        let ws = step_water(&mut self.world, &self.water_params);
        self.metrics.water_sourced += ws.sourced;
        self.metrics.water_drained += ws.drained;
        self.metrics.water_evaporated += ws.evaporated;
        self.last_sourced = ws.sourced;
        self.last_drained = ws.drained;
        self.tick += 1;
    }

    pub fn run(&mut self, ticks: u32) {
        for _ in 0..ticks {
            self.step();
        }
    }
}
