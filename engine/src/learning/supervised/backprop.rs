//! Backpropagation through time, and how well the network fits.

use serde::Serialize;

use crate::brain::network::{B_A, B_H, B_OUT, GATE, TAU, W_A, W_AO, W_IN, W_OUT, W_REC, sigmoid, tau_of};
use crate::colony::ants::{N_ASSOC, N_INPUTS, N_MEMORY, N_OUTPUTS, out};

/// How much each output's error counts. Eating is not taught: the demonstrator knows nothing of it.
const OUT_WEIGHT: [f32; N_OUTPUTS] = [2.0, 0.5, 1.0, 1.5, 1.5, 0.3, 0.0];

/// Loss and agreement with the demonstrator over some windows.
#[derive(Clone, Copy, Debug, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Fit {
    pub loss: f32,
    /// Mean |turn error| (turn is -1..1).
    pub turn_error: f32,
    /// Share of steps where every on/off action (pheromone, pick up, drop) matches the demonstrator.
    pub action_agreement: f32,
}

/// Backpropagation through time over one window. Adds the gradient (on the full two-sided
/// weights) into `grad` and returns the summed loss and counts for `Fit`.
pub fn bptt_window(w: &[f32], x: &[f32], y: &[f32], t_len: usize, burn_in: usize, pos_weight: &[f32; N_OUTPUTS], grad: Option<&mut [f32]>) -> (f32, f32, u32, u32) {
    // Forward, caching what backward needs.
    let mut hs = vec![[0.0f32; N_MEMORY]; t_len + 1]; // hs[t+1] = memory after step t
    let mut ss = vec![[0.0f32; N_MEMORY]; t_len]; // tanh(a)
    let mut cs = vec![[0.0f32; N_ASSOC]; t_len]; // association neurons
    let mut ys = vec![[0.0f32; N_OUTPUTS]; t_len];
    for t in 0..t_len {
        let xt = &x[t * N_INPUTS..(t + 1) * N_INPUTS];
        let hp = hs[t];
        let mut hn = [0.0f32; N_MEMORY];
        for j in 0..N_MEMORY {
            let mut a = w[B_H + j];
            for k in 0..N_INPUTS {
                a += w[W_IN + j * N_INPUTS + k] * xt[k];
            }
            for k in 0..N_MEMORY {
                a += w[W_REC + j * N_MEMORY + k] * hp[k];
            }
            let s = libm::tanhf(a);
            ss[t][j] = s;
            let tau = tau_of(w[TAU + j]);
            hn[j] = (1.0 - tau) * hp[j] + tau * s;
        }
        hs[t + 1] = hn;
        for n in (0..N_ASSOC).filter(|n| w[GATE + n] > 0.0) {
            let mut a = w[B_A + n];
            for k in 0..N_MEMORY {
                a += w[W_A + n * N_MEMORY + k] * hn[k];
            }
            cs[t][n] = libm::tanhf(a);
        }
        for o in 0..N_OUTPUTS {
            let mut z = w[B_OUT + o];
            for k in 0..N_MEMORY {
                z += w[W_OUT + o * N_MEMORY + k] * hn[k];
            }
            for k in 0..N_ASSOC {
                z += w[W_AO + o * N_ASSOC + k] * cs[t][k];
            }
            ys[t][o] = if o == out::TURN { libm::tanhf(z) } else { sigmoid(z) };
        }
    }

    // Loss and output gradients.
    let mut loss = 0.0f32;
    let mut turn_err = 0.0f32;
    let mut agree = 0u32;
    let mut counted = 0u32;
    let mut dz = vec![[0.0f32; N_OUTPUTS]; t_len];
    for t in burn_in..t_len {
        let yt = &y[t * N_OUTPUTS..(t + 1) * N_OUTPUTS];
        counted += 1;
        let mut all = true;
        for o in 0..N_OUTPUTS {
            let (p, target) = (ys[t][o], yt[o]);
            if o == out::TURN {
                let e = p - target;
                loss += OUT_WEIGHT[o] * 0.5 * e * e;
                dz[t][o] = OUT_WEIGHT[o] * e * (1.0 - p * p);
                turn_err += e.abs();
            } else {
                // Binary cross-entropy; rare "on" labels weighted up so they are not ignored.
                let wt = OUT_WEIGHT[o] * (1.0 + (pos_weight[o] - 1.0) * target);
                let pc = p.clamp(1e-6, 1.0 - 1e-6);
                loss -= wt * (target * libm::logf(pc) + (1.0 - target) * libm::logf(1.0 - pc));
                dz[t][o] = wt * (p - target);
                if matches!(o, out::PHEROMONE | out::PICK_UP | out::DROP) && ((p > 0.5) != (target > 0.5)) {
                    all = false;
                }
            }
        }
        if all {
            agree += 1;
        }
    }

    if let Some(g) = grad {
        // Backward through time.
        let mut dh_next = [0.0f32; N_MEMORY];
        for t in (0..t_len).rev() {
            let hn = hs[t + 1];
            let hp = hs[t];
            let mut dh = dh_next;
            let mut dc = [0.0f32; N_ASSOC];
            for o in 0..N_OUTPUTS {
                let d = dz[t][o];
                if d == 0.0 {
                    continue;
                }
                g[B_OUT + o] += d;
                for k in 0..N_MEMORY {
                    g[W_OUT + o * N_MEMORY + k] += d * hn[k];
                    dh[k] += d * w[W_OUT + o * N_MEMORY + k];
                }
                // Neurons this brain does not have are silent, so their gradients stay 0.
                for k in 0..N_ASSOC {
                    g[W_AO + o * N_ASSOC + k] += d * cs[t][k];
                    dc[k] += d * w[W_AO + o * N_ASSOC + k];
                }
            }
            for n in (0..N_ASSOC).filter(|n| w[GATE + n] > 0.0) {
                let da = dc[n] * (1.0 - cs[t][n] * cs[t][n]);
                g[B_A + n] += da;
                for k in 0..N_MEMORY {
                    g[W_A + n * N_MEMORY + k] += da * hn[k];
                    dh[k] += da * w[W_A + n * N_MEMORY + k];
                }
            }
            let xt = &x[t * N_INPUTS..(t + 1) * N_INPUTS];
            let mut dprev = [0.0f32; N_MEMORY];
            for j in 0..N_MEMORY {
                let raw = w[TAU + j];
                let tau = tau_of(raw);
                let s = ss[t][j];
                // h = (1 - tau) * hp + tau * s
                let da = dh[j] * tau * (1.0 - s * s);
                let sg = sigmoid(raw);
                g[TAU + j] += dh[j] * (s - hp[j]) * 0.9 * sg * (1.0 - sg);
                dprev[j] += dh[j] * (1.0 - tau);
                if da == 0.0 {
                    continue;
                }
                g[B_H + j] += da;
                for k in 0..N_INPUTS {
                    g[W_IN + j * N_INPUTS + k] += da * xt[k];
                }
                for k in 0..N_MEMORY {
                    g[W_REC + j * N_MEMORY + k] += da * hp[k];
                    dprev[k] += da * w[W_REC + j * N_MEMORY + k];
                }
            }
            dh_next = dprev;
        }
    }
    (loss, turn_err, agree, counted)
}

pub(super) fn fit_of((loss, turn, agree, counted): (f32, f32, u32, u32)) -> Fit {
    let c = counted.max(1) as f32;
    Fit { loss: loss / c, turn_error: turn / c, action_agreement: agree as f32 / c }
}
