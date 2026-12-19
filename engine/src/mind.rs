//! Each ant's own mind: it remembers places, weighs its options, decides, and learns from
//! how the decision turned out.
//!
//! The neural network (brain.rs) is the reflex level: senses in, movement out, every tick.
//! The mind sits above it and works on the scale of seconds. While an ant is searching it picks
//! one goal at a time, then steers; the network still does everything else (pick up, drop, lay
//! trail, speed) and takes the steering back as soon as food smells strong.
//!
//!   remember  where it found food, how reliable each place is, and where it got into trouble
//!   weigh     a learned value for each goal, general plus situation-specific (Q-learning over
//!             multi-tick goals: Sutton, Precup & Singh 1999), plus curiosity for goals it has
//!             rarely tried there (an upper-confidence bonus)
//!   decide    the highest total wins; ties are broken at random
//!   react     trouble, or a remembered place turning out empty, makes it think again at once
//!   learn     the value moves toward the reward that followed, the next options included
//!   tell      an ant with a good place shares it with one that has none when they touch
//!             (tandem running in real ants)
//!
//! All values start at zero: nothing here says which goal is right. The available goals and
//! situations are designed by hand; which goal an ant prefers when is learned.
//! This models decision making. It is not evidence of feelings or awareness.

use serde::Serialize;

use crate::ants::{Ants, N_INPUTS, N_OUTPUTS, event, out};
use crate::constants::carry;
use crate::learning::Rewards;
use crate::rng::{Rng, derive_seed};
use crate::world::World;

pub const GOAL_NAMES: [&str; 4] = ["follow instinct", "go to remembered food", "explore new ground", "back away from trouble"];
pub const N_GOALS: usize = GOAL_NAMES.len();
pub mod goal {
    pub const INSTINCT: usize = 0;
    pub const REMEMBER: usize = 1;
    pub const EXPLORE: usize = 2;
    pub const BACK_OFF: usize = 3;
}
/// Situations: food memory (none, doubtful, reliable) x on a trail x just had trouble.
pub const N_SITUATIONS: usize = 12;

/// Longest an ant sticks to one goal while searching before it thinks again (ticks).
const COMMIT: u32 = 80;
const BACK_OFF_FOR: u32 = 20;
/// Value of a reward one tick later (0.998: worth half after about 35 s).
const DISCOUNT: f32 = 0.998;
/// Learning slows as experience grows (first outcomes count most) but never stops below these.
const RATE_GENERAL: f32 = 0.05;
const RATE_SPECIFIC: f32 = 0.1;
/// Size of the curiosity bonus.
const CURIOSITY: f32 = 0.5;
/// Food smell above which the network's own steering takes over.
const SMELL_REFLEX: f32 = 0.2;
const SAME_PLACE: f32 = 6.0;
const ARRIVED: f32 = 3.0;
const MAX_PLACES: usize = 3;
const FORGET_BELOW: f32 = 0.1;
const TROUBLE_TICKS: u16 = 30;
const TELL_EVERY: u64 = 10;
const CONTACT: f32 = 1.5;

/// A remembered food place.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Place {
    pub x: f32,
    pub y: f32,
    /// 0..1: how much the ant trusts it.
    pub trust: f32,
    /// The ant that told it, or None if it found the place itself.
    pub told_by: Option<u32>,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Mind {
    pub places: Vec<Place>,
    /// What each goal is worth in general: experience carried over to every situation.
    pub general: [f32; N_GOALS],
    /// How much better or worse each goal is in one particular situation.
    pub specific: [[f32; N_GOALS]; N_SITUATIONS],
    pub tried: [[u32; N_GOALS]; N_SITUATIONS],
    pub goal: usize,
    pub situation: usize,
    /// Reward minus expectation at the last finished decision.
    pub surprise: f32,
    pub decisions: u32,
    target: [f32; 2],
    trouble_at: [f32; 2],
    trouble: u16,
    deciding: bool,
    age: u32,
    earned: f32,
    discount: f32,
    rethink: bool,
}

impl Mind {
    fn new() -> Self {
        Self {
            places: Vec::new(),
            general: [0.0; N_GOALS],
            specific: [[0.0; N_GOALS]; N_SITUATIONS],
            tried: [[0; N_GOALS]; N_SITUATIONS],
            goal: goal::INSTINCT,
            situation: 0,
            surprise: 0.0,
            decisions: 0,
            target: [0.0; 2],
            trouble_at: [0.0; 2],
            trouble: 0,
            deciding: false,
            age: 0,
            earned: 0.0,
            discount: 1.0,
            rethink: true,
        }
    }

    fn situation_now(&self, inputs: &[f32]) -> usize {
        let best = self.places.iter().map(|p| p.trust).fold(0.0, f32::max);
        let memory = if best < FORGET_BELOW { 0 } else if best < 0.6 { 1 } else { 2 };
        let trail = usize::from(inputs[..3].iter().any(|&p| p > 0.1));
        memory * 4 + trail * 2 + usize::from(self.trouble > 0)
    }

    /// Goals that make sense now: you cannot return to a place you do not remember.
    pub fn possible(situation: usize) -> [bool; N_GOALS] {
        [true, situation >= 4, true, situation % 2 == 1]
    }

    /// What the ant has learned to expect from goal `g` in situation `s`.
    pub fn expects(&self, s: usize, g: usize) -> f32 {
        self.general[g] + self.specific[s][g]
    }

    /// Times it has tried goal `g`, in any situation.
    pub fn experience(&self, g: usize) -> u32 {
        self.tried.iter().map(|t| t[g]).sum()
    }

    /// Move the expectation toward what really happened.
    fn learn_outcome(&mut self, s: usize, g: usize, outcome: f32) {
        self.surprise = outcome - self.expects(s, g);
        let n = self.experience(g).max(1) as f32;
        self.general[g] += (1.0 / n).max(RATE_GENERAL) * (outcome - self.general[g]);
        let left = outcome - self.expects(s, g);
        self.specific[s][g] += (1.0 / (1.0 + self.tried[s][g] as f32)).max(RATE_SPECIFIC) * left;
    }

    fn best_value(&self, s: usize) -> f32 {
        let ok = Self::possible(s);
        (0..N_GOALS).filter(|&g| ok[g]).map(|g| self.expects(s, g)).fold(f32::NEG_INFINITY, f32::max)
    }

    /// What the ant expects from each goal, curiosity included (None = not possible now).
    pub fn weigh(&self, s: usize) -> [Option<f32>; N_GOALS] {
        let ok = Self::possible(s);
        let ln = libm::logf(1.0 + self.decisions as f32);
        core::array::from_fn(|g| ok[g].then(|| self.expects(s, g) + CURIOSITY * (ln / (1.0 + self.experience(g) as f32)).sqrt()))
    }

    fn remember(&mut self, x: f32, y: f32) {
        if let Some(p) = self.places.iter_mut().find(|p| near(p.x, p.y, x, y, SAME_PLACE)) {
            (p.x, p.y) = (0.5 * (p.x + x), 0.5 * (p.y + y));
            p.trust += 0.4 * (1.0 - p.trust);
            return;
        }
        self.add(Place { x, y, trust: 0.6, told_by: None });
    }

    fn add(&mut self, place: Place) {
        if self.places.len() >= MAX_PLACES {
            let worst = (0..self.places.len()).min_by(|&a, &b| self.places[a].trust.total_cmp(&self.places[b].trust)).unwrap_or(0);
            self.places.swap_remove(worst);
        }
        self.places.push(place);
    }

    /// Trust against walking distance: a near, reliable place wins.
    fn pick_place(&self, x: f32, y: f32) -> Option<Place> {
        let score = |p: &Place| p.trust / (20.0 + ((p.x - x).powi(2) + (p.y - y).powi(2)).sqrt());
        self.places.iter().copied().max_by(|a, b| score(a).total_cmp(&score(b)))
    }
}

#[inline]
fn near(ax: f32, ay: f32, bx: f32, by: f32, d: f32) -> bool {
    (ax - bx).powi(2) + (ay - by).powi(2) < d * d
}

/// How ants choose. `Learned` is the real thing; the others are controls for experiments.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Choice {
    Learned,
    /// Same goals and memory, but picked at random: shows what learning adds.
    Random,
}

/// Every ant's mind. Minds are separate: only `tell` passes anything between them.
pub struct Minds {
    pub ants: Vec<Mind>,
    pub choice: Choice,
    rng: Rng,
    rewards: [f32; event::COUNT],
    tick: u64,
    /// Times one ant told another about a food place.
    pub told: u64,
    /// The same ants' decisions inside the nest (care.rs).
    pub nest: crate::care::NestMinds,
}

impl Minds {
    pub fn new(seed: u32, rewards: Rewards) -> Self {
        Self { ants: Vec::new(), choice: Choice::Learned, rng: Rng::new(derive_seed(seed, &[60])), rewards: rewards.weights(), tick: 0, told: 0, nest: crate::care::NestMinds::new(seed) }
    }

    fn ensure(&mut self, n: usize) {
        self.ants.resize_with(n, Mind::new);
    }

    /// After the networks ran, before the ants act: decide goals and steer toward them.
    pub fn decide(&mut self, w: &World, ants: &mut Ants, may_tell: bool) {
        self.ensure(ants.count);
        if may_tell && self.tick % TELL_EVERY == 0 {
            self.tell(ants);
        }
        self.tick += 1;
        for a in 0..ants.count {
            if !ants.on_surface(a) || ants.carrying[a] != carry::NONE {
                continue;
            }
            let (x, y, h) = (ants.x[a], ants.y[a], ants.heading[a]);
            let inputs = &ants.inputs[a * N_INPUTS..(a + 1) * N_INPUTS];
            let m = &mut self.ants[a];
            let limit = if m.goal == goal::BACK_OFF { BACK_OFF_FOR } else { COMMIT };
            if m.rethink || m.age >= limit {
                choose(m, self.choice, w, &mut self.rng, inputs, x, y);
            }
            if inputs[3] > SMELL_REFLEX {
                continue; // food right here: the network handles it
            }
            let (tx, ty) = match m.goal {
                goal::REMEMBER | goal::EXPLORE => (m.target[0] - x, m.target[1] - y),
                goal::BACK_OFF => (x - m.trouble_at[0], y - m.trouble_at[1]),
                _ => continue,
            };
            let rel = libm::atan2f(ty, tx) - h;
            let (side, ahead) = (libm::sinf(rel), libm::cosf(rel));
            let turn = if ahead < 0.0 { if side >= 0.0 { 0.95 } else { -0.95 } } else { (3.0 * side).clamp(-0.95, 0.95) };
            // Mostly the goal, partly the network, so movement stays natural.
            let o = &mut ants.outputs[a * N_OUTPUTS + out::TURN];
            *o = (0.75 * turn + 0.25 * *o).clamp(-1.0, 1.0);
        }
    }

    /// After the ants acted: remember, notice surprises, collect the reward of the current goal.
    pub fn learn(&mut self, ants: &Ants) {
        for a in 0..ants.count.min(self.ants.len()) {
            if ants.alive[a] == 0 {
                continue;
            }
            let m = &mut self.ants[a];
            m.age += 1;
            m.discount *= DISCOUNT;
            m.trouble = m.trouble.saturating_sub(1);
            if ants.underground[a] != 0 {
                continue; // time still passes (and is discounted), but these goals are for the surface
            }
            let (x, y, ev) = (ants.x[a], ants.y[a], ants.events[a]);
            m.earned += m.discount * Rewards::score(&self.rewards, ev);
            if ev & event::FOOD_PICKED != 0 {
                m.remember(x, y);
            }
            if ev & (event::FOOD_PICKED | event::FOOD_DELIVERED | event::FOOD_DROPPED) != 0 {
                m.rethink = true; // decides once its jaws are free again
            }
            if ev & (event::IN_WATER | event::BLOCKED) != 0 {
                if m.trouble == 0 {
                    m.rethink = true;
                }
                m.trouble = TROUBLE_TICKS;
                m.trouble_at = [x, y];
            }
            let there = near(x, y, m.target[0], m.target[1], ARRIVED);
            if there && matches!(m.goal, goal::REMEMBER | goal::EXPLORE) && !m.rethink && ants.carrying[a] == carry::NONE {
                let smell = ants.inputs[a * N_INPUTS + 3];
                if smell <= SMELL_REFLEX {
                    // Reached it and nothing is here: trust it less, maybe forget it.
                    if m.goal == goal::REMEMBER {
                        for p in &mut m.places {
                            if near(p.x, p.y, x, y, SAME_PLACE) {
                                p.trust *= 0.4;
                            }
                        }
                        m.places.retain(|p| p.trust >= FORGET_BELOW);
                    }
                    m.rethink = true;
                }
            }
        }
    }

    /// Searching ants with no food memory that touch an ant that has a trusted one learn it.
    fn tell(&mut self, ants: &Ants) {
        let knows: Vec<(usize, Place)> = (0..ants.count)
            .filter(|&a| ants.on_surface(a))
            .filter_map(|a| {
                let best = self.ants[a].places.iter().copied().max_by(|p, q| p.trust.total_cmp(&q.trust))?;
                (best.trust >= 0.6).then_some((a, best))
            })
            .collect();
        for a in 0..ants.count {
            if !ants.on_surface(a) || !self.ants[a].places.is_empty() {
                continue;
            }
            let teller = knows.iter().find(|(b, _)| *b != a && near(ants.x[a], ants.y[a], ants.x[*b], ants.y[*b], CONTACT));
            if let Some(&(b, p)) = teller {
                // Second-hand knowledge is trusted less, so it is not passed on until confirmed.
                self.ants[a].add(Place { trust: p.trust * 0.55, told_by: Some(b as u32), ..p });
                self.told += 1;
            }
        }
    }

    /// Mix every mind into a fingerprint (determinism tests).
    pub fn hash(&self) -> u32 {
        let mut h: u32 = 0x811c_9dc5;
        let mut eat = |v: u32| h = (h ^ v).wrapping_mul(0x0100_0193);
        for m in &self.nest.ants {
            eat(m.goal as u32);
            eat(m.decisions);
            m.value.iter().flatten().for_each(|v| eat(v.to_bits()));
        }
        for m in &self.ants {
            eat(m.goal as u32);
            eat(m.decisions);
            m.specific.iter().flatten().chain(&m.general).for_each(|v| eat(v.to_bits()));
            m.places.iter().for_each(|p| eat(p.x.to_bits() ^ p.trust.to_bits()));
        }
        h
    }
}

/// Close the finished decision (learn from it), then make the next one.
fn choose(m: &mut Mind, how: Choice, w: &World, rng: &mut Rng, inputs: &[f32], x: f32, y: f32) {
    let s = m.situation_now(inputs);
    if m.deciding {
        let outcome = m.earned + m.discount * m.best_value(s).max(0.0);
        m.learn_outcome(m.situation, m.goal, outcome);
    }
    let weighed = m.weigh(s);
    let (mut pick, mut best, mut ties) = (goal::INSTINCT, f32::NEG_INFINITY, 0usize);
    for (g, v) in weighed.iter().enumerate() {
        let Some(v) = *v else { continue };
        let v = if how == Choice::Random { 0.0 } else { v };
        if v > best {
            (pick, best, ties) = (g, v, 1);
        } else if v == best {
            ties += 1;
            if rng.int(ties) == 0 {
                pick = g;
            }
        }
    }
    m.target = match pick {
        goal::REMEMBER => m.pick_place(x, y).map_or([x, y], |p| [p.x, p.y]),
        goal::EXPLORE => {
            let ang = rng.range(-core::f64::consts::PI, core::f64::consts::PI) as f32;
            let d = rng.range(15.0, 45.0) as f32;
            [
                (x + libm::cosf(ang) * d).clamp(2.0, w.width as f32 - 2.0),
                (y + libm::sinf(ang) * d).clamp(2.0, w.height as f32 - 2.0),
            ]
        }
        _ => [x, y],
    };
    m.tried[s][pick] += 1;
    m.decisions += 1;
    (m.goal, m.situation, m.deciding, m.rethink) = (pick, s, true, false);
    (m.age, m.earned, m.discount) = (0, 0.0, 1.0);
}
