//! Where every weight sits, and how the left half mirrors onto the right.

use std::sync::OnceLock;

use crate::colony::ants::{N_ASSOC, N_INPUTS, N_MEMORY, N_OUTPUTS};

/// Memory neurons per side.
pub const HALF: usize = N_MEMORY / 2;
/// Most association neurons per side (each with its mirror image: a pair).
pub const PAIRS: usize = N_ASSOC / 2;
/// Pairs of association neurons a new brain starts with.
pub const BORN_PAIRS: usize = 4;
pub(super) const TURN: usize = 0;

// Genome layout (left half only).
pub(super) const G_W_IN: usize = 0;
pub(super) const G_W_REC: usize = G_W_IN + HALF * N_INPUTS;
pub(super) const G_B_H: usize = G_W_REC + HALF * N_MEMORY;
pub(super) const G_TAU: usize = G_B_H + HALF;
pub(super) const G_W_OUT: usize = G_TAU + HALF;
/// Output biases for every output except turn (a turn bias would break the symmetry).
pub(super) const G_B_OUT: usize = G_W_OUT + N_OUTPUTS * HALF;

/// Association pairs: what each hears from memory (a row per pair), its bias, its say in each
/// action (a row per pair), and whether the pair exists (above 0).
pub(super) const G_A_IN: usize = G_B_OUT + N_OUTPUTS - 1;
pub(super) const G_A_B: usize = G_A_IN + PAIRS * N_MEMORY;
pub(super) const G_A_OUT: usize = G_A_B + PAIRS;
pub(super) const G_A_GATE: usize = G_A_OUT + PAIRS * N_OUTPUTS;

/// Where parts of the genome start, for tools that look inside one.
pub mod gene {
    pub const W_REC: usize = super::G_W_REC;
    pub const W_OUT: usize = super::G_W_OUT;
    pub const B_OUT: usize = super::G_B_OUT;
    pub const A_IN: usize = super::G_A_IN;
    pub const A_OUT: usize = super::G_A_OUT;
    pub const A_GATE: usize = super::G_A_GATE;
}

/// The learnable genes of association pair `p` (all but the one that says it exists).
pub fn pair_genes(p: usize) -> impl Iterator<Item = usize> {
    (G_A_IN + p * N_MEMORY..G_A_IN + (p + 1) * N_MEMORY)
        .chain([G_A_B + p])
        .chain(G_A_OUT + p * N_OUTPUTS..G_A_OUT + (p + 1) * N_OUTPUTS)
}

/// Offset of the 4 colony-neuron parameters.
pub const COLONY: usize = G_A_GATE + PAIRS;
pub const GENOME_LEN: usize = COLONY + 4;

// Expanded (full, both halves) weight layout used by the forward pass and by learning.
pub const W_IN: usize = 0;
pub const W_REC: usize = W_IN + N_MEMORY * N_INPUTS;
pub const B_H: usize = W_REC + N_MEMORY * N_MEMORY;
pub const TAU: usize = B_H + N_MEMORY;
pub const W_OUT: usize = TAU + N_MEMORY;
pub const B_OUT: usize = W_OUT + N_OUTPUTS * N_MEMORY;

/// Memory -> association, association biases, association -> actions, and 1 or 0 for each
/// association neuron: whether this brain has it. Weights of neurons it does not have are 0.
pub const W_A: usize = B_OUT + N_OUTPUTS;
pub const B_A: usize = W_A + N_ASSOC * N_MEMORY;
pub const W_AO: usize = B_A + N_ASSOC;
pub const GATE: usize = W_AO + N_OUTPUTS * N_ASSOC;
pub const EXPANDED_LEN: usize = GATE + N_ASSOC;

/// Mirror image of each input: (index it swaps with, sign). Pheromone left <-> right,
/// and the nest's side direction changes sign; everything else is the same on both sides.
const MIRROR_IN: [(usize, f32); N_INPUTS] = [
    (2, 1.0), (1, 1.0), (0, 1.0), (3, 1.0), (4, -1.0), (5, 1.0), (6, 1.0),
    (7, 1.0), (8, 1.0), (9, 1.0), (10, 1.0), (11, 1.0), (12, 1.0),
    (13, -1.0), (14, 1.0), (15, 1.0), (16, 1.0), (17, 1.0),
    (18, 1.0), (19, 1.0), (21, 1.0), (20, 1.0),
    (23, 1.0), (22, 1.0), (25, 1.0), (24, 1.0), (27, 1.0), (26, 1.0), (28, 1.0), (29, 1.0),
];

#[inline]
fn mirror_hidden(k: usize) -> usize {
    if k < HALF { k + HALF } else { k - HALF }
}

/// No gene: this expanded weight is fixed at zero (the turn bias).
const NONE: usize = usize::MAX;

/// For every expanded weight: which gene it comes from and with what sign.
/// The left half reads its genes directly; the right half is their mirror image.
pub fn ties() -> &'static [(usize, f32)] {
    static T: OnceLock<Vec<(usize, f32)>> = OnceLock::new();
    T.get_or_init(|| {
        let mut t = vec![(NONE, 0.0f32); EXPANDED_LEN];
        for j in 0..HALF {
            let r = j + HALF;
            for k in 0..N_INPUTS {
                let gene = G_W_IN + j * N_INPUTS + k;
                t[W_IN + j * N_INPUTS + k] = (gene, 1.0);
                let (mk, sign) = MIRROR_IN[k];
                t[W_IN + r * N_INPUTS + mk] = (gene, sign);
            }
            for k in 0..N_MEMORY {
                let gene = G_W_REC + j * N_MEMORY + k;
                t[W_REC + j * N_MEMORY + k] = (gene, 1.0);
                t[W_REC + r * N_MEMORY + mirror_hidden(k)] = (gene, 1.0);
            }
            t[B_H + j] = (G_B_H + j, 1.0);
            t[B_H + r] = (G_B_H + j, 1.0);
            t[TAU + j] = (G_TAU + j, 1.0);
            t[TAU + r] = (G_TAU + j, 1.0);
            for o in 0..N_OUTPUTS {
                let gene = G_W_OUT + o * HALF + j;
                t[W_OUT + o * N_MEMORY + j] = (gene, 1.0);
                // Turn reads left minus right; every other action reads both sides alike.
                t[W_OUT + o * N_MEMORY + r] = (gene, if o == TURN { -1.0 } else { 1.0 });
            }
        }
        for p in 0..PAIRS {
            let r = p + PAIRS;
            for k in 0..N_MEMORY {
                let gene = G_A_IN + p * N_MEMORY + k;
                t[W_A + p * N_MEMORY + k] = (gene, 1.0);
                t[W_A + r * N_MEMORY + mirror_hidden(k)] = (gene, 1.0);
            }
            for o in 0..N_OUTPUTS {
                let gene = G_A_OUT + p * N_OUTPUTS + o;
                t[W_AO + o * N_ASSOC + p] = (gene, 1.0);
                t[W_AO + o * N_ASSOC + r] = (gene, if o == TURN { -1.0 } else { 1.0 });
            }
            for n in [p, r] {
                t[B_A + n] = (G_A_B + p, 1.0);
                t[GATE + n] = (G_A_GATE + p, 1.0);
            }
        }
        for o in 1..N_OUTPUTS {
            t[B_OUT + o] = (G_B_OUT + o - 1, 1.0);
        }
        t
    })
}

/// Builds the full two-sided network from a left-half genome.
pub(super) fn expand(g: &[f32], e: &mut [f32]) {
    for (w, &(gene, sign)) in e.iter_mut().zip(ties()) {
        *w = if gene == NONE { 0.0 } else { g[gene] * sign };
    }
    for n in 0..N_ASSOC {
        let has = e[GATE + n] > 0.0;
        e[GATE + n] = f32::from(u8::from(has));
        if !has {
            e[W_A + n * N_MEMORY..W_A + (n + 1) * N_MEMORY].fill(0.0);
            e[B_A + n] = 0.0;
            for o in 0..N_OUTPUTS {
                e[W_AO + o * N_ASSOC + n] = 0.0;
            }
        }
    }
}

/// Chain rule through the mirror: a gradient on the full network, summed onto the genes
/// (as many of them as `genome_grad` holds).
pub fn fold(expanded_grad: &[f32], genome_grad: &mut [f32]) {
    for (&d, &(gene, sign)) in expanded_grad.iter().zip(ties()) {
        if let Some(g) = genome_grad.get_mut(gene) {
            *g += d * sign;
        }
    }
}

/// Genes that learning may change (all except which neurons exist and the colony-neuron settings).
pub const LEARNABLE: usize = G_A_GATE;
