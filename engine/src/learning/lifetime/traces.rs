//! Eligibility traces: which weights recently pushed behaviour which way.

use crate::brain::network::{B_A, B_H, B_OUT, GATE, LEARNABLE, W_A, W_AO, W_IN, W_OUT, W_REC, fold};
use crate::colony::ants::{N_ASSOC, N_INPUTS, N_MEMORY, N_OUTPUTS};
use crate::common::constants::{MOTOR_NOISE, NEURAL_NOISE};

use super::OnlineLearner;

impl OnlineLearner {
    /// Record how this tick's noise moved ant `a`'s neurons (called right after its forward pass
    /// through the network `w`).
    #[allow(clippy::too_many_arguments)]
    pub fn observe(&mut self, a: usize, w: &[f32], x: &[f32], h_prev: &[f32], h_new: &[f32], xi: &[f32], zeta: &[f32]) {
        let s = &mut self.scratch;
        s.fill(0.0);
        let inv_h = 1.0 / (NEURAL_NOISE * NEURAL_NOISE);
        let inv_m = 1.0 / (MOTOR_NOISE * MOTOR_NOISE);
        for j in 0..N_MEMORY {
            let n = xi[j] * inv_h;
            for k in 0..N_INPUTS {
                s[W_IN + j * N_INPUTS + k] = n * x[k];
            }
            for k in 0..N_MEMORY {
                s[W_REC + j * N_MEMORY + k] = n * h_prev[k];
            }
            s[B_H + j] = n;
        }
        for j in (0..N_ASSOC).filter(|j| w[GATE + j] > 0.0) {
            let n = xi[N_MEMORY + j] * inv_h;
            for k in 0..N_MEMORY {
                s[W_A + j * N_MEMORY + k] = n * h_new[k];
            }
            s[B_A + j] = n;
        }
        for o in 0..N_OUTPUTS {
            let n = zeta[o] * inv_m;
            for k in 0..N_MEMORY {
                s[W_OUT + o * N_MEMORY + k] = n * h_new[k];
            }
            for k in 0..N_ASSOC {
                s[W_AO + o * N_ASSOC + k] = n * h_new[N_MEMORY + k];
            }
            s[B_OUT + o] = n;
        }
        let e = &mut self.elig[a * LEARNABLE..(a + 1) * LEARNABLE];
        let d = self.params.trace_decay;
        for v in e.iter_mut() {
            *v *= d;
        }
        fold(s, e);
    }
}
