//! Supervised pretraining: ant networks learn to imitate the ant-instinct demonstrator.
//!
//! Method, all from scratch:
//! - Data: sequences of (what an ant senses, what the demonstrator would do), recorded in
//!   seeded worlds. Labels come from `instinct::instinct` (the demonstrator's intent).
//! - DAgger (Ross et al. 2011): in round 0 the demonstrator drives every ant; in later rounds
//!   more and more ants are driven by the network itself while the demonstrator still labels
//!   what it *should* do. The network then also learns to recover from its own mistakes,
//!   which plain imitation does not teach.
//! - Training: backpropagation through time over windows of the recurrent network, with
//!   Adam. Gradients are folded back through the left/right mirror onto the genome.
//! - Honesty: 10% of windows are held out and never trained on; their loss and agreement
//!   are reported separately, so overfitting is visible.

use serde::{Deserialize, Serialize};

use crate::colony::ants::{Ants, N_ASSOC, N_HIDDEN, N_INPUTS, N_MEMORY, N_OUTPUTS, out};
use crate::brain::network::{B_A, B_H, B_OUT, Brain, ColonyParams, EXPANDED_LEN, GATE, GENOME_LEN, TAU, W_A, W_AO, W_IN, W_OUT, W_REC, fold, sigmoid, tau_of};
use crate::brain::controller::Controller;
use crate::brain::instinct::{instinct, wander_amplitude};
use crate::common::rng::{Rng, derive_seed};
use crate::sim::{ControllerKind, SimSetup, Simulation};
use crate::environment::worldgen::WorldConfig;

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct PretrainConfig {
    pub seed: u32,
    /// Worlds the teaching data is recorded in (mixed, so instincts cover water and material too).
    pub worlds: Vec<WorldConfig>,
    pub ant_count: usize,
    /// Simulated ticks recorded per world per round.
    pub ticks: u32,
    /// DAgger rounds; round 0 is pure demonstration.
    pub rounds: u32,
    pub epochs_per_round: u32,
    /// Window length for backpropagation through time; the first `burn_in` steps only warm up memory.
    pub window: usize,
    pub burn_in: usize,
    pub learning_rate: f32,
    pub batch: usize,
    /// Room in the nest while recording (0 = nest closed). Open by default, as in the sandbox.
    pub nest_room: usize,
}

impl Default for PretrainConfig {
    fn default() -> Self {
        Self {
            seed: 1,
            worlds: vec![WorldConfig::foraging(), WorldConfig::stream()],
            ant_count: 80,
            ticks: 500,
            rounds: 4,
            epochs_per_round: 3,
            window: 32,
            burn_in: 8,
            learning_rate: 0.01,
            batch: 32,
            nest_room: 40,
        }
    }
}

/// How much each output's error counts. Eating is not taught: the demonstrator knows nothing of it.
const OUT_WEIGHT: [f32; N_OUTPUTS] = [2.0, 0.5, 1.0, 1.5, 1.5, 0.3, 0.0];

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

/// Adam optimiser (Kingma & Ba 2015).
pub struct Adam {
    m: Vec<f32>,
    v: Vec<f32>,
    t: i32,
    pub lr: f32,
}

impl Adam {
    pub fn new(n: usize, lr: f32) -> Self {
        Self { m: vec![0.0; n], v: vec![0.0; n], t: 0, lr }
    }

    pub fn step(&mut self, params: &mut [f32], grad: &[f32]) {
        const B1: f32 = 0.9;
        const B2: f32 = 0.999;
        self.t += 1;
        let c1 = 1.0 - libm::powf(B1, self.t as f32);
        let c2 = 1.0 - libm::powf(B2, self.t as f32);
        for i in 0..params.len() {
            self.m[i] = B1 * self.m[i] + (1.0 - B1) * grad[i];
            self.v[i] = B2 * self.v[i] + (1.0 - B2) * grad[i] * grad[i];
            params[i] -= self.lr * (self.m[i] / c1) / ((self.v[i] / c2).sqrt() + 1e-8);
        }
    }
}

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

/// One full report line per training epoch.
#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EpochReport {
    pub round: u32,
    pub epoch: u32,
    /// Share of ants the demonstrator drove while this round's data was recorded.
    pub demo_fraction: f32,
    pub samples: usize,
    pub train: Fit,
    pub held_out: Fit,
}

/// Runs pretraining in small steps so a UI can show progress.
pub struct Pretrainer {
    pub cfg: PretrainConfig,
    pub brain: Brain,
    train: Dataset,
    held: Dataset,
    adam: Adam,
    rng: Rng,
    round: u32,
    epoch: u32,
    collected: bool,
    pos_weight: [f32; N_OUTPUTS],
    pub history: Vec<EpochReport>,
}

impl Pretrainer {
    /// Starts from `brain` (usually an untrained random one).
    pub fn new(cfg: PretrainConfig, brain: Brain) -> Self {
        let window = cfg.window.max(cfg.burn_in + 2);
        let lr = cfg.learning_rate;
        let seed = cfg.seed;
        Self {
            cfg: PretrainConfig { window, ..cfg },
            brain,
            train: Dataset { window, ..Default::default() },
            held: Dataset { window, ..Default::default() },
            adam: Adam::new(GENOME_LEN, lr),
            rng: Rng::new(derive_seed(seed, &[20])),
            round: 0,
            epoch: 0,
            collected: false,
            pos_weight: [1.0; N_OUTPUTS],
            history: Vec::new(),
        }
    }

    pub fn done(&self) -> bool {
        self.round >= self.cfg.rounds
    }

    /// Total steps (collections + epochs) and how many are done, for a progress bar.
    pub fn progress(&self) -> (u32, u32) {
        let per = 1 + self.cfg.epochs_per_round;
        (self.round * per + u32::from(self.collected) + self.epoch, self.cfg.rounds * per)
    }

    /// Share of ants the demonstrator drives in a round: 1, then halving, last round 0.
    pub fn demo_fraction(&self, round: u32) -> f32 {
        if round + 1 >= self.cfg.rounds && round > 0 { 0.0 } else { libm::powf(0.5, round as f32) }
    }

    pub fn dataset_samples(&self) -> (usize, usize) {
        (self.train.samples(), self.held.samples())
    }

    /// Do one unit of work: record a round's data, or train one epoch. Returns true when finished.
    pub fn step(&mut self) -> bool {
        if self.done() {
            return true;
        }
        if !self.collected {
            self.collect_round();
            self.collected = true;
            return false;
        }
        self.train_epoch();
        self.epoch += 1;
        if self.epoch >= self.cfg.epochs_per_round {
            self.epoch = 0;
            self.collected = false;
            self.round += 1;
        }
        self.done()
    }

    fn collect_round(&mut self) {
        let frac = self.demo_fraction(self.round);
        let (w, n_in, n_out) = (self.cfg.window, N_INPUTS, N_OUTPUTS);
        for (wi, world) in self.cfg.worlds.clone().iter().enumerate() {
            let seed = derive_seed(self.cfg.seed, &[21, self.round, wi as u32]);
            let d = collect(&self.brain, world, self.cfg.ant_count, self.cfg.ticks, seed, frac, w, self.cfg.nest_room);
            // Every 10th window is held out, never trained on.
            for i in 0..d.len() {
                let xs = &d.x[i * w * n_in..(i + 1) * w * n_in];
                let ys = &d.y[i * w * n_out..(i + 1) * w * n_out];
                let target = if i % 10 == 9 { &mut self.held } else { &mut self.train };
                target.x.extend_from_slice(xs);
                target.y.extend_from_slice(ys);
            }
        }
        // Rare "on" actions get more weight, from how rare they are in the data (capped).
        let mut pos = [0u64; N_OUTPUTS];
        for row in self.train.y.chunks_exact(N_OUTPUTS) {
            for o in 0..N_OUTPUTS {
                if row[o] > 0.5 {
                    pos[o] += 1;
                }
            }
        }
        let total = (self.train.y.len() / N_OUTPUTS).max(1) as f32;
        for o in 1..N_OUTPUTS {
            let p = (pos[o] as f32 / total).max(1e-4);
            self.pos_weight[o] = ((1.0 - p) / p).sqrt().clamp(1.0, 8.0);
        }
    }

    fn train_epoch(&mut self) {
        let n = self.train.len();
        let (w, burn) = (self.cfg.window, self.cfg.burn_in);
        let mut order: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            order.swap(i, self.rng.int(i + 1));
        }
        let mut grad_e = vec![0.0f32; EXPANDED_LEN];
        let mut grad_g = vec![0.0f32; GENOME_LEN];
        let mut sums = (0.0f32, 0.0f32, 0u32, 0u32);
        for chunk in order.chunks(self.cfg.batch.max(1)) {
            grad_e.fill(0.0);
            let weights = self.brain.weights();
            for &i in chunk {
                let xs = &self.train.x[i * w * N_INPUTS..(i + 1) * w * N_INPUTS];
                let ys = &self.train.y[i * w * N_OUTPUTS..(i + 1) * w * N_OUTPUTS];
                let r = bptt_window(weights, xs, ys, w, burn, &self.pos_weight, Some(&mut grad_e));
                sums = (sums.0 + r.0, sums.1 + r.1, sums.2 + r.2, sums.3 + r.3);
            }
            grad_g.fill(0.0);
            fold(&grad_e, &mut grad_g);
            let scale = 1.0 / (chunk.len() * (w - burn)) as f32;
            for g in &mut grad_g {
                *g *= scale;
            }
            let adam = &mut self.adam;
            self.brain.update_genome(|genes| adam.step(genes, &grad_g));
        }
        let train = fit_of(sums);
        let held_out = self.evaluate_held();
        self.history.push(EpochReport {
            round: self.round,
            epoch: self.epoch,
            demo_fraction: self.demo_fraction(self.round),
            samples: self.train.samples(),
            train,
            held_out,
        });
    }

    fn evaluate_held(&self) -> Fit {
        let (w, burn) = (self.cfg.window, self.cfg.burn_in);
        let mut sums = (0.0f32, 0.0f32, 0u32, 0u32);
        for i in 0..self.held.len() {
            let xs = &self.held.x[i * w * N_INPUTS..(i + 1) * w * N_INPUTS];
            let ys = &self.held.y[i * w * N_OUTPUTS..(i + 1) * w * N_OUTPUTS];
            let r = bptt_window(self.brain.weights(), xs, ys, w, burn, &self.pos_weight, None);
            sums = (sums.0 + r.0, sums.1 + r.1, sums.2 + r.2, sums.3 + r.3);
        }
        fit_of(sums)
    }
}

fn fit_of((loss, turn, agree, counted): (f32, f32, u32, u32)) -> Fit {
    let c = counted.max(1) as f32;
    Fit { loss: loss / c, turn_error: turn / c, action_agreement: agree as f32 / c }
}
