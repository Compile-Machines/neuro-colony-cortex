//! The ant brain: a small recurrent neural network, written from scratch.
//!
//!   13 inputs -> 12 hidden neurons with short-term memory -> 6 outputs
//!
//! Each hidden neuron keeps part of its previous value (a leaky memory):
//!   h = (1 - tau) * h_prev + tau * tanh(W_in . x + W_rec . h_prev + b)
//! A small tau means a long memory. All ants in a colony share one set of
//! weights (one genome); each ant has its own hidden state.
//!
//! The genome also holds four colony-neuron parameters (see colony.rs), so
//! evolution can tune how ants signal each other.

use crate::ants::{Ants, N_HIDDEN, N_INPUTS, N_OUTPUTS};
use crate::constants::NEURAL_NOISE;
use crate::controller::Controller;
use crate::rng::Rng;

const W_IN: usize = 0;
const W_REC: usize = W_IN + N_HIDDEN * N_INPUTS;
const B_H: usize = W_REC + N_HIDDEN * N_HIDDEN;
const TAU: usize = B_H + N_HIDDEN;
const W_OUT: usize = TAU + N_HIDDEN;
const B_OUT: usize = W_OUT + N_OUTPUTS * N_HIDDEN;
/// Offset of the 4 colony-neuron parameters.
pub const COLONY: usize = B_OUT + N_OUTPUTS;
pub const GENOME_LEN: usize = COLONY + 4;

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + libm::expf(-x))
}

#[derive(Clone, Debug)]
pub struct Brain {
    pub genome: Vec<f32>,
}

impl Brain {
    /// Untrained brain: random weights scaled by fan-in (Xavier-style).
    pub fn random(rng: &mut Rng) -> Self {
        let mut g = vec![0.0f32; GENOME_LEN];
        let mut fill = |from: usize, to: usize, scale: f32, rng: &mut Rng| {
            for v in &mut g[from..to] {
                *v = rng.normal() as f32 * scale;
            }
        };
        // Small random start: neurons sit in their responsive range instead of saturating, so
        // senses and spontaneous activity both move behaviour. Evolution can grow any weight.
        fill(W_IN, W_REC, 1.0 / (N_INPUTS as f32).sqrt(), rng);
        fill(W_REC, B_H, 0.8 / (N_HIDDEN as f32).sqrt(), rng);
        fill(B_H, TAU, 0.1, rng);
        fill(TAU, W_OUT, 1.0, rng);
        fill(W_OUT, B_OUT, 1.0 / (N_HIDDEN as f32).sqrt(), rng);
        fill(B_OUT, COLONY, 0.3, rng);
        // Colony-neuron genes start neutral (mid-range); evolution moves them.
        Self { genome: g }
    }

    pub fn from_genome(genome: Vec<f32>) -> Option<Self> {
        (genome.len() == GENOME_LEN && genome.iter().all(|v| v.is_finite())).then_some(Self { genome })
    }

    /// One noise-free step for one ant. Updates `hidden` in place and writes `out`.
    pub fn forward(&self, x: &[f32], hidden: &mut [f32], out: &mut [f32]) {
        self.forward_noisy(x, hidden, out, &[0.0; N_HIDDEN]);
    }

    /// One step with `noise[j]` added to memory neuron j's input (spontaneous activity).
    pub fn forward_noisy(&self, x: &[f32], hidden: &mut [f32], out: &mut [f32], noise: &[f32]) {
        let g = &self.genome;
        let mut next = [0.0f32; N_HIDDEN];
        for (j, n) in next.iter_mut().enumerate() {
            let mut z = g[B_H + j] + noise[j];
            let wi = &g[W_IN + j * N_INPUTS..W_IN + (j + 1) * N_INPUTS];
            for k in 0..N_INPUTS {
                z += wi[k] * x[k];
            }
            let wr = &g[W_REC + j * N_HIDDEN..W_REC + (j + 1) * N_HIDDEN];
            for k in 0..N_HIDDEN {
                z += wr[k] * hidden[k];
            }
            let tau = 0.1 + 0.9 * sigmoid(g[TAU + j]);
            *n = (1.0 - tau) * hidden[j] + tau * libm::tanhf(z);
        }
        hidden.copy_from_slice(&next);
        for (o, v) in out.iter_mut().enumerate() {
            let mut z = g[B_OUT + o];
            let wo = &g[W_OUT + o * N_HIDDEN..W_OUT + (o + 1) * N_HIDDEN];
            for k in 0..N_HIDDEN {
                z += wo[k] * hidden[k];
            }
            // turn is -1..1, every other output 0..1
            *v = if o == 0 { libm::tanhf(z) } else { sigmoid(z) };
        }
    }

    /// Colony-neuron parameters decoded into usable ranges.
    pub fn colony_params(&self) -> ColonyParams {
        let c = &self.genome[COLONY..COLONY + 4];
        ColonyParams {
            self_gain: 0.02 + 0.3 * sigmoid(c[0]),
            social_gain: 0.02 + 0.25 * sigmoid(c[1]),
            leak: 0.02 + 0.2 * sigmoid(c[2]),
            threshold: 0.15 + 0.5 * sigmoid(c[3]),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ColonyParams {
    /// How strongly an ant's own network activity charges its colony neuron.
    pub self_gain: f32,
    /// How strongly spikes from connected ants charge it.
    pub social_gain: f32,
    /// Fraction of charge lost each tick.
    pub leak: f32,
    /// Charge needed to fire.
    pub threshold: f32,
}

/// Runs the shared brain for every living ant.
pub struct NeuralController {
    pub brain: Brain,
    pub label: String,
}

impl Controller for NeuralController {
    fn name(&self) -> &str {
        &self.label
    }

    fn compute(&mut self, ants: &mut Ants, rng: &mut Rng) {
        // Uniform noise with standard deviation NEURAL_NOISE (cheaper than Gaussian, same effect here).
        let amp = NEURAL_NOISE * 3f32.sqrt();
        let mut noise = [0.0f32; N_HIDDEN];
        for a in 0..ants.count {
            if ants.alive[a] == 0 {
                continue;
            }
            for v in &mut noise {
                *v = (rng.next_f32() * 2.0 - 1.0) * amp;
            }
            let x = &ants.inputs[a * N_INPUTS..(a + 1) * N_INPUTS];
            let h = &mut ants.hidden[a * N_HIDDEN..(a + 1) * N_HIDDEN];
            let o = &mut ants.outputs[a * N_OUTPUTS..(a + 1) * N_OUTPUTS];
            self.brain.forward_noisy(x, h, o, &noise);
        }
    }

    fn colony_params(&self) -> Option<ColonyParams> {
        Some(self.brain.colony_params())
    }
}
