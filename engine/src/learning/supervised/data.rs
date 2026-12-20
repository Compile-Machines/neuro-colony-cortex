//! Teaching data: what ants sensed and what the demonstrator would have done.

use crate::brain::controller::Controller;
use crate::brain::instinct::{instinct, wander_amplitude};
use crate::brain::network::{Brain, ColonyParams};
use crate::colony::ants::{Ants, N_HIDDEN, N_INPUTS, N_OUTPUTS, out};
use crate::common::rng::{Rng, derive_seed};
use crate::environment::worldgen::WorldConfig;
use crate::sim::{ControllerKind, SimSetup, Simulation};

/// Sequences of senses and demonstrator labels, `window` steps each.
#[derive(Default)]
pub struct Dataset {
    pub window: usize,
    pub x: Vec<f32>,
    pub y: Vec<f32>,
}

impl Dataset {
    pub fn len(&self) -> usize {
        if self.window == 0 { 0 } else { self.x.len() / (self.window * N_INPUTS) }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn samples(&self) -> usize {
        self.len() * self.window
    }
}

/// Drives ants during data collection: some by the demonstrator, the rest by the network.
/// Records every living ant's senses and the demonstrator's label for them.
struct Recorder<'a> {
    brain: &'a Brain,
    /// true = this ant is driven by the demonstrator.
    demo: Vec<bool>,
    window: usize,
    buf_x: Vec<Vec<f32>>,
    buf_y: Vec<Vec<f32>>,
    out_x: Vec<f32>,
    out_y: Vec<f32>,
}

impl Controller for Recorder<'_> {
    fn name(&self) -> &str {
        "recorder"
    }

    fn compute(&mut self, ants: &mut Ants, rng: &mut Rng) {
        let mut xi = [0.0f32; N_HIDDEN];
        let mut zeta = [0.0f32; N_OUTPUTS];
        for a in 0..ants.count {
            if ants.alive[a] == 0 {
                continue;
            }
            let x = &ants.inputs[a * N_INPUTS..(a + 1) * N_INPUTS];
            let label = instinct(x);
            self.buf_x[a].extend_from_slice(x);
            self.buf_y[a].extend_from_slice(&label);
            if self.buf_x[a].len() == self.window * N_INPUTS {
                self.out_x.append(&mut self.buf_x[a]);
                self.out_y.append(&mut self.buf_y[a]);
            }
            let o = &mut ants.outputs[a * N_OUTPUTS..(a + 1) * N_OUTPUTS];
            if self.demo[a] {
                o.copy_from_slice(&label);
                o[out::TURN] = (o[out::TURN] + (rng.next_f32() * 2.0 - 1.0) * wander_amplitude(x)).clamp(-1.0, 1.0);
            } else {
                self.brain.draw_noise(rng, &mut xi, &mut zeta);
                let h = &mut ants.hidden[a * N_HIDDEN..(a + 1) * N_HIDDEN];
                self.brain.forward_noisy(x, h, o, &xi, &zeta);
            }
        }
    }

    fn colony_params(&self) -> Option<ColonyParams> {
        Some(self.brain.colony_params())
    }
}

/// Record teaching data in one world. `demo_fraction` of ants follow the demonstrator.
pub fn collect(brain: &Brain, world: &WorldConfig, ants: usize, ticks: u32, seed: u32, demo_fraction: f32, window: usize, nest_room: usize) -> Dataset {
    let setup = SimSetup {
        world: world.clone(),
        ant_count: ants,
        seed,
        pheromones_enabled: true,
        controller: ControllerKind::Random,
        genome: None,
        brain_label: None,
    };
    let mut sim = Simulation::new(&setup);
    // The nest is open, as in the sandbox: ants walk down, dig, and come back up holding soil,
    // so the teaching data covers life underground and soil carried up (the demonstrator puts
    // material down), not only foraging.
    sim.set_underground(derive_seed(seed, &[8]), nest_room);
    let n = sim.ants.count;
    let mut pick = Rng::new(derive_seed(seed, &[7]));
    let mut rec = Recorder {
        brain,
        demo: (0..n).map(|_| pick.next_f32() < demo_fraction).collect(),
        window,
        buf_x: vec![Vec::new(); n],
        buf_y: vec![Vec::new(); n],
        out_x: Vec::new(),
        out_y: Vec::new(),
    };
    for _ in 0..ticks {
        sim.step_with(&mut rec);
    }
    Dataset { window, x: rec.out_x, y: rec.out_y }
}
