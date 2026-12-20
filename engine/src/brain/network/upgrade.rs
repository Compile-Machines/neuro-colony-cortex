//! Brains saved by earlier versions, brought up to today's size.

use crate::colony::ants::{N_INPUTS, N_MEMORY};
use crate::common::rng::Rng;

use super::{BORN_PAIRS, COLONY, GENOME_LEN, HALF, grow};
use super::layout::{G_A_GATE, G_B_H, G_B_OUT, G_TAU, G_W_IN, G_W_OUT, G_W_REC};

/// Sizes (inputs, hidden neurons per side, outputs) of brains saved by earlier versions.
const OLD_SIZES: [(usize, usize, usize); 3] = [(13, 6, 6), (18, 6, 6), (22, 10, 7)];

const fn genome_len(n_in: usize, half: usize, n_out: usize) -> usize {
    half * (n_in + 2 * half + 2 + n_out) + n_out - 1 + 4
}

/// Whether `n` genes are a brain this engine can use (today's size or an earlier one).
pub fn known_length(n: usize) -> bool {
    n == GENOME_LEN || OLD_SIZES.iter().any(|&(i, h, o)| n == genome_len(i, h, o))
}

/// Brings an older brain up to today's size without changing what it does. New senses start
/// unconnected. New neurons listen (small weights, always the same ones) but drive nothing yet:
/// learning and evolution decide what becomes of them.
pub fn upgrade(g: Vec<f32>) -> Vec<f32> {
    let Some(&(ni, half, no)) = OLD_SIZES.iter().find(|&&(i, h, o)| g.len() == genome_len(i, h, o)) else { return g };
    let mut n = vec![0.0f32; GENOME_LEN];
    let mut rng = Rng::new(7);
    for v in &mut n[half * N_INPUTS..G_W_REC] {
        *v = rng.normal() as f32 / (N_INPUTS as f32).sqrt();
    }
    let (rec, bh) = (half * ni, half * ni + half * 2 * half);
    let (tau, w_out) = (bh + half, bh + 2 * half);
    let b_out = w_out + no * half;
    for j in 0..half {
        n[G_W_IN + j * N_INPUTS..][..ni].copy_from_slice(&g[j * ni..(j + 1) * ni]);
        for k in 0..2 * half {
            let to = if k < half { k } else { k - half + HALF };
            n[G_W_REC + j * N_MEMORY + to] = g[rec + j * 2 * half + k];
        }
        n[G_B_H + j] = g[bh + j];
        n[G_TAU + j] = g[tau + j];
        for o in 0..no {
            n[G_W_OUT + o * HALF + j] = g[w_out + o * half + j];
        }
    }
    n[G_B_OUT..G_B_OUT + no - 1].copy_from_slice(&g[b_out..b_out + no - 1]);
    n[G_A_GATE..COLONY].fill(-1.0);
    for _ in 0..BORN_PAIRS {
        let listen: Vec<f32> = (0..N_MEMORY).map(|_| rng.normal() as f32).collect();
        grow(&mut n, &listen, &mut rng);
    }
    n[COLONY..].copy_from_slice(&g[b_out + no - 1..]);
    n
}
