//! The demonstrator for supervised pretraining: hand-written ant instincts.
//!
//! These rules are the "teacher data" that ant networks first learn to imitate. They are
//! general ant behaviours documented in real ants, nothing task-specific:
//!   - search: wander, follow pheromone trails (steer toward the stronger antenna) and,
//!     once on a trail, keep heading away from the nest; steer toward the antenna that smells
//!     more food, turn less when food smells strong (klinokinesis) and slow down to pick it up
//!   - carrying food: head home by path integration (the nest-direction sense), and lay a
//!     pheromone trail on the way; drop it in the nest
//!   - carrying building material: put it down (foragers have no use for it)
//! They read only senses the network gets too, so everything they do is learnable.
//! They know nothing about walls, dams or any lesson: building has to be learned later
//! from rewards (reinforcement learning and evolution).
//!
//! The demonstrator is a fixed rule set, not a learner; it is shown in the UI as such.

use crate::colony::ants::{Ants, FOOD_SIDES, N_INPUTS, N_OUTPUTS, out};
use crate::brain::controller::Controller;
use crate::common::rng::Rng;

/// Food smell (0..1) at which an ant tries to pick food up.
pub const PICK_SMELL: f32 = 0.3;
/// "Nest distance" input below which the ant is inside the nest (radius 3 of 64).
const IN_NEST: f32 = 0.04;

#[inline]
fn soft_step(x: f32, width: f32) -> f32 {
    1.0 / (1.0 + libm::expf(-x / width))
}

/// The demonstrator's intended action for these senses (no random wander).
/// This is the label a network is trained to reproduce. Yes/no decisions are soft near their
/// cut-off (0.5 exactly at it), so borderline senses give borderline labels instead of an
/// impossible jump; the action itself (above 0.5) is unchanged.
pub fn instinct(x: &[f32]) -> [f32; N_OUTPUTS] {
    let (pl, pc, pr, smell) = (x[0], x[1], x[2], x[3]);
    let (side, ahead, dist, carrying) = (x[4], x[5], x[6], x[7]);
    let mut o = [0.0f32; N_OUTPUTS];
    o[out::SPEED] = 1.0;
    if carrying > 0.5 {
        // Food: home by path integration, laying a trail.
        o[out::TURN] = if ahead < 0.0 { if side >= 0.0 { 0.95 } else { -0.95 } } else { (3.0 * side).clamp(-0.95, 0.95) };
        o[out::PHEROMONE] = 1.0;
        o[out::DROP] = soft_step(IN_NEST - dist, 0.004);
    } else if carrying < -0.5 {
        // Material: put it down.
        o[out::DROP] = 1.0;
    } else {
        // Search: follow the trail gradient; on a trail, keep away from the nest.
        let trail = (pc * 4.0).min(1.0);
        o[out::TURN] = (4.0 * (pr - pl) + 4.0 * (x[FOOD_SIDES + 1] - x[FOOD_SIDES]) - 0.6 * side * trail).clamp(-0.95, 0.95);
        let pick = soft_step(smell - PICK_SMELL, 0.03);
        o[out::PICK_UP] = pick;
        o[out::SPEED] = 1.0 - 0.7 * pick;
    }
    o
}

/// How much random wander the demonstrator adds to its turn (less when food smells strong).
pub fn wander_amplitude(x: &[f32]) -> f32 {
    if x[7] != 0.0 { 0.15 } else { 0.6 * (1.0 - (x[3] * 2.0).min(1.0)) + 0.1 }
}

/// Runs the instincts directly, with random wander. Used to generate teaching data and as a
/// reference point in comparisons.
pub struct InstinctController;

impl Controller for InstinctController {
    fn name(&self) -> &str {
        "ant instincts (hand-written demonstrator, not a network)"
    }

    fn compute(&mut self, ants: &mut Ants, rng: &mut Rng) {
        for a in 0..ants.count {
            if ants.alive[a] == 0 {
                continue;
            }
            let x = &ants.inputs[a * N_INPUTS..(a + 1) * N_INPUTS];
            let mut o = instinct(x);
            o[out::TURN] = (o[out::TURN] + (rng.next_f32() * 2.0 - 1.0) * wander_amplitude(x)).clamp(-1.0, 1.0);
            ants.outputs[a * N_OUTPUTS..(a + 1) * N_OUTPUTS].copy_from_slice(&o);
        }
    }
}
