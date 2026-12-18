//! One colony in one world. Order of a tick:
//!   1. encounters form/fade links  2. colony neurons charge and fire
//!   3. ants sense  4. brains decide  5. ants act  6. environment updates
//! Everything random draws from this simulation's own seeded Rng.

use serde::Deserialize;

use crate::ants::{Ants, Metrics, act_all, build_occupancy, sense_all};
use crate::brain::{Brain, NeuralController};
use crate::colony::Colony;
use crate::controller::{Controller, RandomController};
use crate::field::{DEFAULT_PHEROMONE, DEFAULT_SCENT, FieldParams, step_pheromone, step_scent};
use crate::rng::{Rng, derive_seed};
use crate::water::{DEFAULT_WATER, WaterParams, step_water};
use crate::world::{World, sum};
use crate::worldgen::{WorldConfig, generate_world};

pub const MIN_ANTS: usize = 50;
pub const MAX_ANTS: usize = 1000;

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SimSetup {
    pub world: WorldConfig,
    pub ant_count: usize,
    pub seed: u32,
    #[serde(default = "yes")]
    pub pheromones_enabled: bool,
    /// "neural" (default): ants run neural networks. "random": no brain, baseline.
    #[serde(default)]
    pub controller: ControllerKind,
    /// Trained weights to load; if absent, an untrained brain with random weights from the seed.
    #[serde(default)]
    pub genome: Option<Vec<f32>>,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub enum ControllerKind {
    #[default]
    Neural,
    Random,
}

fn yes() -> bool {
    true
}

/// Live numbers exposed to the UI as one flat f64 array (layout mirrored in TypeScript).
pub const STAT_FIELDS: [&str; 22] = [
    "tick", "foodDelivered", "foodPickedUp", "materialPickedUp", "materialDropped", "materialPushed",
    "blockedMoves", "waterSourced", "waterDrained", "waterEvaporated", "lastSourced", "lastDrained",
    "waterStored", "foodOnGround", "jobSearching", "jobCarrying", "jobBuilding", "jobResting", "antsAlive",
    "colonySignal", "firing", "links",
];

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
}

impl Simulation {
    pub fn new(setup: &SimSetup) -> Self {
        let controller: Box<dyn Controller> = match setup.controller {
            ControllerKind::Random => Box::new(RandomController),
            ControllerKind::Neural => {
                let (brain, label) = match setup.genome.clone().and_then(Brain::from_genome) {
                    Some(b) => (b, "neural network (loaded weights)"),
                    None => (
                        Brain::random(&mut Rng::new(derive_seed(setup.seed, &[3]))),
                        "neural network (untrained, random weights)",
                    ),
                };
                Box::new(NeuralController { brain, label: label.into() })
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
        }
    }

    pub fn step(&mut self) {
        build_occupancy(&self.world, &self.ants, &mut self.occupancy);
        if let Some(p) = self.controller.colony_params() {
            self.colony.update_links(&self.world, &self.ants);
            self.colony.step(&mut self.ants, &p);
        }
        sense_all(&self.world, &mut self.ants, &self.occupancy);
        self.controller.compute(&mut self.ants, &mut self.rng);
        act_all(&mut self.world, &mut self.ants, &mut self.metrics);
        // Pheromones off: anything laid is wiped at once, so ants always sense zero.
        if !self.pheromones_enabled {
            self.world.pheromone.fill(0.0);
        }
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

    pub fn job_counts(&self) -> [u32; 4] {
        let mut c = [0; 4];
        for a in 0..self.ants.count {
            if self.ants.alive[a] != 0 {
                c[self.ants.job[a] as usize] += 1;
            }
        }
        c
    }

    /// Refresh `stats` (see STAT_FIELDS for the layout).
    pub fn update_stats(&mut self) -> &[f64] {
        let m = &self.metrics;
        let jobs = self.job_counts();
        let food_on_ground: u32 = self.world.food.iter().map(|&f| u32::from(f)).sum();
        let alive = self.ants.alive.iter().filter(|&&v| v != 0).count();
        self.stats = [
            self.tick as f64,
            f64::from(m.food_delivered),
            f64::from(m.food_picked_up),
            f64::from(m.material_picked_up),
            f64::from(m.material_dropped),
            f64::from(m.material_pushed),
            f64::from(m.blocked_moves),
            m.water_sourced,
            m.water_drained,
            m.water_evaporated,
            self.last_sourced,
            self.last_drained,
            sum(&self.world.water),
            f64::from(food_on_ground),
            f64::from(jobs[0]),
            f64::from(jobs[1]),
            f64::from(jobs[2]),
            f64::from(jobs[3]),
            alive as f64,
            f64::from(self.colony.global),
            self.colony.fired.iter().filter(|&&f| f != 0).count() as f64,
            self.colony.links.len() as f64,
        ];
        &self.stats
    }

    /// FNV-1a hash over the full mutable state. Equal hashes mean identical runs.
    pub fn state_hash(&self) -> u32 {
        let mut h: u32 = 0x811c_9dc5;
        let mut eat = |bytes: &[u8]| {
            for &b in bytes {
                h = (h ^ u32::from(b)).wrapping_mul(0x0100_0193);
            }
        };
        let w = &self.world;
        let a = &self.ants;
        for f in [&w.water, &w.pheromone, &w.scent, &a.x, &a.y, &a.heading, &a.outputs, &a.hidden] {
            for v in f.iter() {
                eat(&v.to_bits().to_le_bytes());
            }
        }
        for b in [&w.food, &w.material_type, &w.material_count, &a.carrying, &a.job, &a.alive] {
            eat(b);
        }
        eat(&w.wall);
        self.colony.hash_into(&mut eat);
        eat(&self.tick.to_le_bytes());
        h
    }
}
