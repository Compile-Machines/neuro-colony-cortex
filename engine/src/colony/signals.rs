//! The colony brain: every ant is also one neuron.
//!
//! - Each ant's colony neuron holds a charge (its "potential"). Its own
//!   network activity charges it; spikes from connected ants charge it more.
//! - The charge leaks a little every tick. Above a threshold the neuron fires
//!   (spikes), resets, and cannot fire again for a few ticks (refractory
//!   period, as in real neurons). Activity counts change in the ant's network
//!   more than steady state, so an ant spikes when something new happens.
//! - When two ants meet (closer than ENCOUNTER_DIST), a temporary connection
//!   forms between them. It carries spikes both ways and fades when they part.
//! - The colony's average firing rate is the "colony signal".
//! - Each ant feels a blend of its own charge and the colony signal through
//!   its "colony signal" input, so these signals change what ants do.

use std::collections::BTreeMap;

use crate::colony::ants::{Ants, N_HIDDEN, N_MEMORY};
use crate::brain::network::ColonyParams;
use crate::environment::world::World;

/// Ants closer than this (in cells) are touching and connect.
pub const ENCOUNTER_DIST: f32 = 1.0;
/// Link strength lost per tick once ants are apart.
pub const LINK_DECAY: f32 = 0.96;
pub const LINK_MIN: f32 = 0.05;
/// Most connections one ant can hold at once (antennae touch a few ants, not a crowd).
pub const MAX_LINKS_PER_ANT: u8 = 6;
pub const MAX_LINKS: usize = 12_000;
/// Ticks after a spike during which a colony neuron cannot fire.
pub const REFRACTORY: u8 = 5;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Link {
    pub a: u16,
    pub b: u16,
    /// 1 while touching, fades after.
    pub strength: f32,
    /// How many spikes this link has carried (drawn as thickness).
    pub uses: u32,
    /// Signal carried this tick: from a to b, and from b to a.
    pub sig_ab: f32,
    pub sig_ba: f32,
}

pub struct Colony {
    /// Charge of each ant's colony neuron.
    pub potential: Vec<f32>,
    /// 1 if the ant fired this tick.
    pub fired: Vec<u8>,
    prev_fired: Vec<u8>,
    refractory: Vec<u8>,
    /// Hidden state at the previous colony step, to measure change.
    prev_hidden: Vec<f32>,
    degree: Vec<u8>,
    pub links: Vec<Link>,
    index: BTreeMap<(u16, u16), usize>,
    /// Smoothed fraction of ants firing per tick (the colony signal).
    pub global: f32,
    pub ant_signals: bool,
    pub colony_signal: bool,
    // Ants bucketed by cell, for finding neighbours.
    cell_start: Vec<u32>,
    cell_ants: Vec<u16>,
    // Flat export buffers for the brain view.
    pub export_pairs: Vec<u32>,
    pub export_data: Vec<f32>,
}

impl Colony {
    pub fn new(ants: usize, cells: usize) -> Self {
        Self {
            potential: vec![0.0; ants],
            fired: vec![0; ants],
            prev_fired: vec![0; ants],
            refractory: vec![0; ants],
            prev_hidden: vec![0.0; ants * N_MEMORY],
            degree: vec![0; ants],
            links: Vec::new(),
            index: BTreeMap::new(),
            global: 0.0,
            ant_signals: true,
            colony_signal: true,
            cell_start: vec![0; cells + 1],
            cell_ants: vec![0; ants],
            export_pairs: Vec::new(),
            export_data: Vec::new(),
        }
    }

    /// Room for `n` ants (new workers are born during a run).
    pub fn ensure(&mut self, n: usize) {
        if self.potential.len() >= n {
            return;
        }
        self.potential.resize(n, 0.0);
        self.fired.resize(n, 0);
        self.prev_fired.resize(n, 0);
        self.refractory.resize(n, 0);
        self.prev_hidden.resize(n * N_MEMORY, 0.0);
        self.degree.resize(n, 0);
        self.cell_ants.resize(n, 0);
    }

    /// Form links between touching ants, fade the rest.
    pub fn update_links(&mut self, w: &World, ants: &Ants) {
        // Bucket ants by cell (counting sort: deterministic order).
        self.cell_start.fill(0);
        let cell_of = |a: usize| w.cell_at(ants.x[a], ants.y[a]);
        for a in 0..ants.count {
            if ants.on_surface(a) {
                if let Some(c) = cell_of(a) {
                    self.cell_start[c + 1] += 1;
                }
            }
        }
        for c in 0..w.size {
            self.cell_start[c + 1] += self.cell_start[c];
        }
        let mut fill = self.cell_start.clone();
        for a in 0..ants.count {
            if ants.on_surface(a) {
                if let Some(c) = cell_of(a) {
                    self.cell_ants[fill[c] as usize] = a as u16;
                    fill[c] += 1;
                }
            }
        }

        for l in &mut self.links {
            l.strength *= LINK_DECAY;
        }

        let (width, height) = (w.width as i32, w.height as i32);
        let d2max = ENCOUNTER_DIST * ENCOUNTER_DIST;
        for a in 0..ants.count {
            if !ants.on_surface(a) {
                continue;
            }
            let (x, y) = (ants.x[a], ants.y[a]);
            let (cx, cy) = (x as i32, y as i32);
            for yy in (cy - 1)..=(cy + 1) {
                if yy < 0 || yy >= height { continue; }
                for xx in (cx - 1)..=(cx + 1) {
                    if xx < 0 || xx >= width { continue; }
                    let c = (yy * width + xx) as usize;
                    for k in self.cell_start[c]..self.cell_start[c + 1] {
                        let b = self.cell_ants[k as usize] as usize;
                        if b <= a {
                            continue;
                        }
                        let (dx, dy) = (ants.x[b] - x, ants.y[b] - y);
                        if dx * dx + dy * dy > d2max {
                            continue;
                        }
                        let key = (a as u16, b as u16);
                        if let Some(&i) = self.index.get(&key) {
                            self.links[i].strength = 1.0;
                        } else if self.links.len() < MAX_LINKS
                            && self.degree[a] < MAX_LINKS_PER_ANT
                            && self.degree[b] < MAX_LINKS_PER_ANT
                        {
                            self.index.insert(key, self.links.len());
                            self.links.push(Link { a: key.0, b: key.1, strength: 1.0, uses: 0, sig_ab: 0.0, sig_ba: 0.0 });
                            self.degree[a] += 1;
                            self.degree[b] += 1;
                        }
                    }
                }
            }
        }

        // Drop faded links (and links to dead ants), keeping order.
        let before = self.links.len();
        let alive = &ants.alive;
        let degree = &mut self.degree;
        self.links.retain(|l| {
            let keep = l.strength >= LINK_MIN && alive[l.a as usize] != 0 && alive[l.b as usize] != 0;
            if !keep {
                degree[l.a as usize] -= 1;
                degree[l.b as usize] -= 1;
            }
            keep
        });
        if self.links.len() != before {
            self.index.clear();
            for (i, l) in self.links.iter().enumerate() {
                self.index.insert((l.a, l.b), i);
            }
        }
    }

    /// Charge, leak and fire every colony neuron; set each ant's colony-signal input.
    pub fn step(&mut self, ants: &mut Ants, p: &ColonyParams) {
        core::mem::swap(&mut self.fired, &mut self.prev_fired);
        let n = ants.count;

        // Spikes from last tick travel along links.
        let mut social = vec![0.0f32; n];
        for l in &mut self.links {
            let (a, b) = (l.a as usize, l.b as usize);
            l.sig_ab = if self.ant_signals && self.prev_fired[a] != 0 { l.strength } else { 0.0 };
            l.sig_ba = if self.ant_signals && self.prev_fired[b] != 0 { l.strength } else { 0.0 };
            social[b] += l.sig_ab;
            social[a] += l.sig_ba;
            l.uses += u32::from(l.sig_ab > 0.0) + u32::from(l.sig_ba > 0.0);
        }

        let mut alive = 0u32;
        let mut firing = 0u32;
        for a in 0..n {
            self.fired[a] = 0;
            if ants.alive[a] == 0 {
                self.potential[a] = 0.0;
                continue;
            }
            alive += 1;
            // The memory layer drives the colony neuron (association neurons differ from ant to ant).
            let h = &ants.hidden[a * N_HIDDEN..a * N_HIDDEN + N_MEMORY];
            let prev = &mut self.prev_hidden[a * N_MEMORY..(a + 1) * N_MEMORY];
            let (mut level, mut change) = (0.0f32, 0.0f32);
            for k in 0..N_MEMORY {
                level += h[k].abs();
                change += (h[k] - prev[k]).abs();
            }
            prev.copy_from_slice(h);
            let activity = (0.25 * level + 2.0 * change) / N_MEMORY as f32;
            let mut v = self.potential[a] * (1.0 - p.leak) + p.self_gain * activity + p.social_gain * social[a];
            if self.refractory[a] > 0 {
                self.refractory[a] -= 1;
            } else if v >= p.threshold {
                self.fired[a] = 1;
                self.refractory[a] = REFRACTORY;
                firing += 1;
                v = 0.0;
            }
            self.potential[a] = v;
        }
        let rate = if alive > 0 { firing as f32 / alive as f32 } else { 0.0 };
        self.global += (rate - self.global) * 0.1;

        // Feed back: half own charge, half colony-wide signal.
        let colony_part = if self.colony_signal { (self.global * 4.0).min(1.0) } else { 0.0 };
        for a in 0..n {
            ants.colony_signal[a] = if ants.alive[a] != 0 {
                0.5 * (self.potential[a] / p.threshold).min(1.0) + 0.5 * colony_part
            } else {
                0.0
            };
        }
    }

    /// Fill flat arrays for the brain view: pairs (a, b) and data (strength, uses, sig_ab, sig_ba).
    pub fn export(&mut self) {
        self.export_pairs.clear();
        self.export_data.clear();
        for l in &self.links {
            self.export_pairs.extend_from_slice(&[u32::from(l.a), u32::from(l.b)]);
            self.export_data.extend_from_slice(&[l.strength, l.uses as f32, l.sig_ab, l.sig_ba]);
        }
    }

    /// Mix links and charges into a state hash.
    pub fn hash_into(&self, eat: &mut impl FnMut(&[u8])) {
        for v in self.potential.iter().chain(&self.prev_hidden) {
            eat(&v.to_bits().to_le_bytes());
        }
        eat(&self.fired);
        eat(&self.refractory);
        for l in &self.links {
            eat(&l.a.to_le_bytes());
            eat(&l.b.to_le_bytes());
            eat(&l.strength.to_bits().to_le_bytes());
            eat(&l.uses.to_le_bytes());
        }
        eat(&self.global.to_bits().to_le_bytes());
    }
}
