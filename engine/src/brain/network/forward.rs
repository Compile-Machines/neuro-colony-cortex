//! One step of the network: senses in, decisions out.

use crate::colony::ants::{N_ASSOC, N_HIDDEN, N_INPUTS, N_MEMORY, N_OUTPUTS};
use crate::common::constants::{MOTOR_NOISE, NEURAL_NOISE};
use crate::common::rng::Rng;

use super::{B_A, B_H, B_OUT, Brain, GATE, TAU, W_A, W_AO, W_IN, W_OUT, W_REC};
use super::layout::TURN;

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + libm::expf(-x))
}

#[inline]
pub fn tau_of(gene_value: f32) -> f32 {
    0.1 + 0.9 * sigmoid(gene_value)
}

impl Brain {
    /// One noise-free step for one ant. Updates `hidden` in place and writes `out`.
    pub fn forward(&self, x: &[f32], hidden: &mut [f32], out: &mut [f32]) {
        self.forward_noisy(x, hidden, out, &[0.0; N_HIDDEN], &[0.0; N_OUTPUTS]);
    }

    /// Spontaneous activity for one step: every neuron this brain has gets its own.
    pub fn draw_noise(&self, rng: &mut Rng, xi: &mut [f32; N_HIDDEN], motor: &mut [f32; N_OUTPUTS]) {
        for (j, v) in xi.iter_mut().enumerate() {
            let has = j < N_MEMORY || self.weights[GATE + j - N_MEMORY] > 0.0;
            *v = if has { noise(rng, NEURAL_NOISE) } else { 0.0 };
        }
        for v in motor {
            *v = noise(rng, MOTOR_NOISE);
        }
    }

    /// One step with spontaneous activity: `noise[j]` is added to hidden neuron j's input and
    /// `motor[o]` to action o's input. This noise is also what reinforcement learning explores with.
    pub fn forward_noisy(&self, x: &[f32], hidden: &mut [f32], out: &mut [f32], noise: &[f32], motor: &[f32]) {
        let g = &self.weights;
        let mut next = [0.0f32; N_MEMORY];
        let (memory, assoc) = hidden.split_at_mut(N_MEMORY);
        for (j, n) in next.iter_mut().enumerate() {
            let mut z = g[B_H + j] + noise[j];
            let wi = &g[W_IN + j * N_INPUTS..W_IN + (j + 1) * N_INPUTS];
            for k in 0..N_INPUTS {
                z += wi[k] * x[k];
            }
            let wr = &g[W_REC + j * N_MEMORY..W_REC + (j + 1) * N_MEMORY];
            for k in 0..N_MEMORY {
                z += wr[k] * memory[k];
            }
            let tau = tau_of(g[TAU + j]);
            *n = (1.0 - tau) * memory[j] + tau * libm::tanhf(z);
        }
        memory.copy_from_slice(&next);
        for (n, c) in assoc.iter_mut().enumerate() {
            if g[GATE + n] == 0.0 {
                *c = 0.0;
                continue;
            }
            let mut z = g[B_A + n] + noise[N_MEMORY + n];
            let wa = &g[W_A + n * N_MEMORY..W_A + (n + 1) * N_MEMORY];
            for k in 0..N_MEMORY {
                z += wa[k] * next[k];
            }
            *c = libm::tanhf(z);
        }
        for (o, v) in out.iter_mut().enumerate() {
            let mut z = g[B_OUT + o] + motor[o];
            let wo = &g[W_OUT + o * N_MEMORY..W_OUT + (o + 1) * N_MEMORY];
            for k in 0..N_MEMORY {
                z += wo[k] * next[k];
            }
            let wc = &g[W_AO + o * N_ASSOC..W_AO + (o + 1) * N_ASSOC];
            for k in 0..N_ASSOC {
                z += wc[k] * assoc[k];
            }
            // turn is -1..1, every other output 0..1
            *v = if o == TURN { libm::tanhf(z) } else { sigmoid(z) };
        }
    }
}

/// Uniform noise with the given standard deviation (cheaper than Gaussian, same role here).
#[inline]
pub fn noise(rng: &mut Rng, sd: f32) -> f32 {
    (rng.next_f32() * 2.0 - 1.0) * sd * 1.732_050_8
}
