//! One colony in one world. Order of a tick:
//!   1. encounters form/fade links  2. colony neurons charge and fire
//!   3. ants sense  4. brains decide  5. ants act  6. environment updates
//! Everything random draws from this simulation's own seeded Rng.

use serde::Deserialize;

use crate::colony::ants::{Ants, Metrics, act_all, build_occupancy, sense_all, sense_events};
use crate::brain::network::{Brain, NeuralController};
use crate::colony::signals::Colony;
use crate::brain::controller::{Controller, RandomController};
use crate::environment::field::{DEFAULT_PHEROMONE, DEFAULT_SCENT, FieldParams, step_pheromone, step_scent};
use crate::common::rng::{Rng, derive_seed};
use crate::environment::water::{DEFAULT_WATER, WaterParams, step_water};
use crate::environment::world::{World, sum};
use crate::environment::worldgen::{WorldConfig, generate_world};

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
    /// Shown as the controller name when `genome` is given (e.g. "pretrained").
    #[serde(default)]
    pub brain_label: Option<String>,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub enum ControllerKind {
    #[default]
    Neural,
    Random,
    /// The hand-written demonstrator that supervised pretraining imitates (not a network).
    Instinct,
}

fn yes() -> bool {
    true
}

/// Live numbers exposed to the UI as one flat f64 array (layout mirrored in TypeScript).
pub const STAT_FIELDS: [&str; 23] = [
    "tick", "foodDelivered", "foodPickedUp", "materialPickedUp", "materialDropped", "materialPushed",
    "blockedMoves", "waterSourced", "waterDrained", "waterEvaporated", "lastSourced", "lastDrained",
    "waterStored", "foodOnGround", "jobSearching", "jobCarrying", "jobBuilding", "jobResting", "antsAlive",
    "colonySignal", "firing", "links", "foodDropped",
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

    /// Switch on (or off) a colony that lives only by its own work: the queen and larvae eat what
    /// ants bring them, and workers hunger, age and die.
    pub fn set_care(&mut self, on: bool) {
        self.care = on;
        if on && self.life.is_none() {
            self.life = Some(crate::colony::life::Life::new(self.seed, &mut self.ants));
        } else if !on {
            self.life = None;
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

    /// Switch the underground nest on (fresh, with `workers` nest workers) or off (0).
    /// Open the nest underground (a fresh one) with room for `capacity` ants at once, or close
    /// it (0). Closing brings everyone up: ants below climb out at the entrance with what they
    /// hold, and loose pellets left in the tunnels stay counted in the old nest.
    pub fn set_underground(&mut self, seed: u32, capacity: usize) {
        if let (Some(_), Some(nest)) = (&self.underground, self.world.nests.first()) {
            let (hx, hy) = (nest.x, nest.y);
            for a in 0..self.ants.count {
                if self.ants.underground[a] != 0 {
                    self.ants.underground[a] = 0;
                    if self.ants.carrying[a] == crate::common::constants::carry::FOOD {
                        self.ants.carrying[a] = crate::common::constants::carry::NONE; // already counted as delivered
                    }
                    self.ants.x[a] = hx;
                    self.ants.y[a] = hy;
                }
            }
        }
        self.underground = (capacity > 0).then(|| crate::colony::underground::Underground::new(crate::common::rng::derive_seed(seed, &[40]), capacity, self.ants.count));
        if let Some(u) = &mut self.underground {
            u.tick = self.tick;
        }
        self.queen = self.underground.as_ref().map(|u| {
            let f = u.chamber_floor();
            crate::colony::queen::Queen::new(f[0], f[1], f[2], self.tick, u64::from(self.metrics.food_delivered))
        });
    }

    /// The queen lays and the brood grows; workers that hatch join the colony underground.
    fn queen_step(&mut self, ctrl: &mut dyn Controller) {
        let (Some(q), Some(u)) = (&mut self.queen, &mut self.underground) else { return };
        let laid = q.stats.eggs_laid;
        let below = (0..self.ants.count).filter(|&a| self.ants.underground[a] != 0 && self.ants.alive[a] != 0).count();
        // Places left by dead workers are free for newborns.
        let empty = if self.life.is_some() { crate::colony::life::empty_places(&self.ants, self.tick) } else { 0 };
        let born = q.step(self.tick, u64::from(self.metrics.food_delivered), self.ants.count - empty, u.capacity.saturating_sub(below), self.care);
        self.metrics.workers_born = q.stats.workers_born as u32;
        self.metrics.meals_eaten = (q.stats.queen_meals + q.stats.larva_meals) as u32;
        if q.stats.eggs_laid > laid {
            let p = q.brood.last().map_or([0.0; 3], |b| b.pos);
            u.events.push(crate::colony::underground::Event {
                tick: self.tick,
                ant: self.ants.count as u32,
                kind: crate::colony::underground::log::EGG_LAID,
                x: p[0] as u16,
                y: p[1] as u16,
                z: p[2] as u16,
            });
        }
        let Some(nest) = self.world.nests.first() else { return };
        let (hx, hy) = (nest.x, nest.y);
        for p in born {
            // On the surface it would stand at the nest; it starts underground in the chamber.
            let heading = libm::atan2f(p[2] - q.pos[2], p[0] - q.pos[0]);
            let place = self.life.as_ref().and_then(|_| crate::colony::life::empty_place(&self.ants, self.tick));
            let a = match place {
                Some(a) => {
                    self.ants.replace(a, hx, hy, heading);
                    a
                }
                None => self.ants.push(hx, hy, heading),
            };
            if let Some(l) = &mut self.life {
                let birth = l.born(&mut self.ants, a);
                if let (Some(_), Some(nc)) = (place, ctrl.as_neural()) {
                    nc.reborn(a, birth);
                }
            }
            u.add_newborn(&mut self.ants, a, p, heading);
            self.colony.ensure(self.ants.count);
        }
    }

    /// Food grows back around its patches, never past a patch's starting amount.
    fn regrow_food(&mut self) {
        if self.world.food_moves && self.tick % 50 == 0 {
            self.move_empty_patches();
        }
        let w = &mut self.world;
        if w.food_regrow <= 0.0 || w.food_patches.is_empty() {
            return;
        }
        w.food_regrow_acc += w.food_regrow;
        while w.food_regrow_acc >= 1.0 {
            w.food_regrow_acc -= 1.0;
            let p = w.food_patches[self.rng.int(w.food_patches.len())];
            let r = (p.spread * 3.0).ceil() as i32;
            let (cx, cy) = (p.x as i32, p.y as i32);
            let mut have = 0u32;
            for y in (cy - r).max(0)..=(cy + r).min(w.height as i32 - 1) {
                for x in (cx - r).max(0)..=(cx + r).min(w.width as i32 - 1) {
                    have += u32::from(w.food[y as usize * w.width + x as usize]);
                }
            }
            if have >= p.capacity {
                continue;
            }
            let x = p.x + self.rng.normal() as f32 * p.spread;
            let y = p.y + self.rng.normal() as f32 * p.spread;
            if let Some(c) = w.cell_at(x, y) {
                if w.wall[c] == 0 && w.nest[c] == 0 && w.water[c] <= crate::common::constants::WADE_DEPTH && w.food[c] < crate::common::constants::MAX_FOOD_PER_CELL {
                    w.food[c] += 1;
                }
            }
        }
    }

    /// A patch eaten bare is gone for good; another appears somewhere else.
    fn move_empty_patches(&mut self) {
        let w = &mut self.world;
        for i in 0..w.food_patches.len() {
            let p = w.food_patches[i];
            let r = (p.spread * 4.0).ceil() as i32;
            let (cx, cy) = (p.x as i32, p.y as i32);
            let left = ((cy - r).max(0)..=(cy + r).min(w.height as i32 - 1))
                .any(|y| ((cx - r).max(0)..=(cx + r).min(w.width as i32 - 1)).any(|x| w.food[y as usize * w.width + x as usize] != 0));
            if !left {
                self.patch_moves += 1;
                let mut rng = Rng::new(derive_seed(self.seed, &[80, self.patch_moves]));
                crate::environment::worldgen::place_patch(w, &mut rng, i);
            }
        }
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
            f64::from(m.food_dropped),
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
        for f in [&w.water, &w.pheromone, &w.scent, &a.x, &a.y, &a.heading, &a.outputs, &a.hidden, &a.energy] {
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
