//! Every ant with its own brain, and the controller that runs them.

use crate::brain::controller::Controller;
use crate::colony::ants::{Ants, N_HIDDEN, N_INPUTS, N_OUTPUTS};
use crate::common::rng::Rng;
use crate::learning::lifetime::OnlineLearner;

use super::{Brain, ColonyParams, LEARNABLE, noise};

/// How much each ant's inherited weights differ from the colony's founding brain at birth
/// (standard deviation added to every learnable gene). Real ants are never identical.
pub const INDIVIDUALITY: f32 = 0.03;
/// Ant indices stay below this, so later births never repeat a founder's differences.
const MAX_INDEX: usize = 1_000_000;

/// Every ant has its own brain: its own copy of the weights, born from the founding brain with
/// small individual differences, and (with learning on) changed only by its own experience.
pub struct NeuralController {
    /// The founding brain every ant inherits from (also supplies the colony-neuron settings).
    pub brain: Brain,
    /// One brain per ant, by ant index (made on the first tick, when the ant count is known).
    pub ant_brains: Vec<Brain>,
    pub label: String,
    /// Reinforcement learning during life. None = weights stay fixed.
    pub learner: Option<OnlineLearner>,
}

/// Ant `a`'s brain at birth: the founder plus its own small differences. Seeded from the founder's
/// genes and the ant index, so the same founder always gives the same individuals.
pub fn individual(founder: &Brain, a: usize) -> Brain {
    let mut h: u32 = 0x811c_9dc5;
    for g in founder.genome() {
        for b in g.to_le_bytes() {
            h = (h ^ u32::from(b)).wrapping_mul(0x0100_0193);
        }
    }
    let mut rng = Rng::new(crate::common::rng::derive_seed(h, &[51, a as u32]));
    let mut b = founder.clone();
    b.update_genome(|genes| {
        for g in &mut genes[..LEARNABLE] {
            *g += noise(&mut rng, INDIVIDUALITY);
        }
    });
    b
}

impl NeuralController {
    pub fn new(brain: Brain, label: impl Into<String>) -> Self {
        Self { brain, ant_brains: Vec::new(), label: label.into(), learner: None }
    }

    fn ensure(&mut self, n: usize) {
        while self.ant_brains.len() < n {
            let a = self.ant_brains.len();
            self.ant_brains.push(individual(&self.brain, a));
        }
        if let Some(l) = &mut self.learner {
            l.ensure(n);
        }
    }

    /// A newborn took the place of dead ant `a`: give it a brain of its own. `birth` makes each
    /// newborn different.
    pub fn reborn(&mut self, a: usize, birth: u32) {
        if a < self.ant_brains.len() {
            self.ant_brains[a] = individual(&self.brain, MAX_INDEX + birth as usize);
            if let Some(l) = &mut self.learner {
                l.reborn(a, &self.ant_brains[a]);
            }
        }
    }

    /// The ant whose own experience earned it the most reward (with learning), else ant 0.
    pub fn best_ant(&self) -> Option<usize> {
        if self.ant_brains.is_empty() {
            return None;
        }
        Some(self.learner.as_ref().map_or(0, |l| l.best_ant().min(self.ant_brains.len() - 1)))
    }
}

impl Controller for NeuralController {
    fn name(&self) -> &str {
        &self.label
    }

    fn compute(&mut self, ants: &mut Ants, rng: &mut Rng) {
        self.ensure(ants.count);
        let mut xi = [0.0f32; N_HIDDEN];
        let mut zeta = [0.0f32; N_OUTPUTS];
        let mut h_prev = [0.0f32; N_HIDDEN];
        for a in 0..ants.count {
            if ants.alive[a] == 0 {
                continue;
            }
            self.ant_brains[a].draw_noise(rng, &mut xi, &mut zeta);
            let x = &ants.inputs[a * N_INPUTS..(a + 1) * N_INPUTS];
            let h = &mut ants.hidden[a * N_HIDDEN..(a + 1) * N_HIDDEN];
            h_prev.copy_from_slice(h);
            let o = &mut ants.outputs[a * N_OUTPUTS..(a + 1) * N_OUTPUTS];
            self.ant_brains[a].forward_noisy(x, h, o, &xi, &zeta);
            if let Some(l) = &mut self.learner {
                l.observe(a, self.ant_brains[a].weights(), x, &h_prev, h, &xi, &zeta);
            }
        }
    }

    fn ant_brain(&self, a: usize) -> Option<&Brain> {
        self.ant_brains.get(a)
    }

    fn compute_frozen(&mut self, ants: &mut Ants, rng: &mut Rng) {
        let learner = self.learner.take();
        self.compute(ants, rng);
        self.learner = learner;
    }

    fn learn(&mut self, ants: &Ants) {
        if let Some(l) = &mut self.learner {
            l.apply(ants, &mut self.ant_brains);
        }
    }

    fn colony_params(&self) -> Option<ColonyParams> {
        Some(self.brain.colony_params())
    }

    fn brain(&self) -> Option<&Brain> {
        Some(&self.brain)
    }

    fn as_neural(&mut self) -> Option<&mut NeuralController> {
        Some(self)
    }
}
