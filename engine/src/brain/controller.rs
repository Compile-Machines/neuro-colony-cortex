//! A controller turns every ant's inputs into outputs. In Stage 2 this becomes
//! the ant neural network; the simulation does not care which one it runs.

use crate::colony::ants::{Ants, N_OUTPUTS, out};
use crate::brain::network::{Brain, ColonyParams, NeuralController};
use crate::common::rng::Rng;

pub trait Controller {
    fn name(&self) -> &str;
    fn compute(&mut self, ants: &mut Ants, rng: &mut Rng);
    /// Colony-neuron settings; None means this controller has no colony brain.
    fn colony_params(&self) -> Option<ColonyParams> {
        None
    }
    /// Like `compute`, but nothing these ants do is learned from (used for nest workers).
    fn compute_frozen(&mut self, ants: &mut Ants, rng: &mut Rng) {
        self.compute(ants, rng);
    }
    /// Called after ants act, with this tick's events in `ants.events` (learning hook).
    fn learn(&mut self, _ants: &Ants) {}
    /// The neural network this controller runs, if any.
    fn brain(&self) -> Option<&Brain> {
        None
    }
    /// Ant `a`'s own brain, if each ant has one.
    fn ant_brain(&self, _a: usize) -> Option<&Brain> {
        None
    }
    fn as_neural(&mut self) -> Option<&mut NeuralController> {
        None
    }
}

/// Baseline: ants ignore their senses and act at random (smoothed wandering).
/// No brain and no task knowledge; it exercises the world and is the
/// "untrained" comparison.
pub struct RandomController;

impl Controller for RandomController {
    fn name(&self) -> &str {
        "random (no brain)"
    }

    fn compute(&mut self, ants: &mut Ants, rng: &mut Rng) {
        for a in 0..ants.count {
            if ants.alive[a] == 0 {
                continue;
            }
            let o = &mut ants.outputs[a * N_OUTPUTS..(a + 1) * N_OUTPUTS];
            o[out::TURN] = (o[out::TURN] * 0.7 + (rng.next_f32() - 0.5) * 0.9).clamp(-1.0, 1.0);
            o[out::SPEED] = 0.4 + rng.next_f32() * 0.6;
            o[out::PHEROMONE] = if rng.chance(0.05) { 1.0 } else { 0.0 };
            o[out::PICK_UP] = if rng.chance(0.05) { 1.0 } else { 0.0 };
            o[out::DROP] = if rng.chance(0.03) { 1.0 } else { 0.0 };
            o[out::PUSH] = if rng.chance(0.02) { 0.9 } else { 0.0 };
        }
    }
}
