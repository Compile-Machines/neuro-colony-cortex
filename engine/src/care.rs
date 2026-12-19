//! Life inside the nest: each ant below ground decides for itself what the colony needs from it
//! (feed the queen, feed the larvae, carry loose soil out, or follow its instinct to dig and
//! explore) and learns from how that turned out.
//!
//! Food is physical here. Foragers bring it to the store at the entrance; an ant that decides to
//! feed someone climbs to the store, takes one piece, walks down to the chamber and hands it
//! over. Nobody is assigned: an ant close enough to smell hunger may act on it or not.
//!
//! What is designed by hand: the goals, the situations an ant can tell apart, how good each
//! result feels (`FED`, `SOIL_OUT`, `SOIL_MOVED`) and how to walk to a chosen target. What is
//! learned, by each ant separately and from zero: which goal is worth choosing when.

use crate::ants::{Ants, N_OUTPUTS, event, out};
use crate::constants::{carry, job};
use crate::mind::Choice;
use crate::queen::Queen;
use crate::rng::{Rng, derive_seed};
use crate::underground::{Underground, V3, activity, add, dot, log};

pub const GOAL_NAMES: [&str; 4] = ["follow instinct", "feed the queen", "feed the larvae", "carry loose soil out"];
pub const N_GOALS: usize = GOAL_NAMES.len();
pub mod goal {
    pub const INSTINCT: usize = 0;
    pub const QUEEN: usize = 1;
    pub const LARVAE: usize = 2;
    pub const SOIL: usize = 3;
}
/// Queen hungry x larvae hungry x loose soil near, and one more: soil already in its jaws.
pub const N_SITUATIONS: usize = 9;
pub const HOLDING: usize = 8;

/// How good each result feels. Feeding nestmates is strongly rewarding, as it is for real nurses.
const FED: f32 = 5.0;
const SOIL_OUT: f32 = 2.0;
/// Digging a pellet loose, and (negative) leaving one lying in a tunnel.
const SOIL_MOVED: f32 = 0.3;
const DISCOUNT: f32 = 0.998;
const RATE: f32 = 0.1;
const CURIOSITY: f32 = 0.7;
/// Longest an ant keeps at one goal before it thinks again (ticks).
const COMMIT: u32 = 400;
/// Hunger can be smelled this many steps from the queen along the tunnels.
const SMELL_STEPS: u16 = 20;
/// Close enough to hand over food (cells).
const REACH: f32 = 2.0;
/// How far an ant notices loose soil (cells).
const SEE_SOIL: i32 = 4;

#[derive(Clone, Debug, Default)]
pub struct NestMind {
    /// What each goal brought on average, per situation.
    pub value: [[f32; N_GOALS]; N_SITUATIONS],
    pub tried: [[u32; N_GOALS]; N_SITUATIONS],
    pub goal: usize,
    pub situation: usize,
    /// Result minus expectation at the last finished decision.
    pub surprise: f32,
    pub decisions: u32,
    deciding: bool,
    below: bool,
    had_food: bool,
    age: u32,
    earned: f32,
    discount: f32,
    soil_at: Option<usize>,
}

impl NestMind {
    /// Goals that make sense now: nobody to feed or nothing to carry rules a goal out.
    pub fn possible(s: usize) -> [bool; N_GOALS] {
        if s == HOLDING { [true, false, false, true] } else { [true, s & 4 != 0, s & 2 != 0, s & 1 != 0] }
    }

    /// Expectation plus curiosity about goals it has rarely tried here.
    fn weigh(&self, s: usize, g: usize) -> f32 {
        let seen: u32 = self.tried[s].iter().sum();
        self.value[s][g] + CURIOSITY * (libm::logf(1.0 + seen as f32) / (1.0 + self.tried[s][g] as f32)).sqrt()
    }

    fn choose(&mut self, s: usize, how: Choice, rng: &mut Rng) {
        let (mut pick, mut best, mut ties) = (goal::INSTINCT, f32::NEG_INFINITY, 0usize);
        for (g, ok) in Self::possible(s).into_iter().enumerate() {
            if !ok {
                continue;
            }
            let v = if how == Choice::Random { 0.0 } else { self.weigh(s, g) };
            if v > best {
                (pick, best, ties) = (g, v, 1);
            } else if v == best {
                ties += 1;
                if rng.int(ties) == 0 {
                    pick = g;
                }
            }
        }
        self.tried[s][pick] += 1;
        self.decisions += 1;
        (self.goal, self.situation, self.deciding) = (pick, s, true);
        (self.age, self.earned, self.discount, self.soil_at) = (0, 0.0, 1.0, None);
    }

    /// The decision is over: move the expectation toward what it really brought.
    fn finish(&mut self) {
        if !self.deciding {
            return;
        }
        let (s, g) = (self.situation, self.goal);
        self.surprise = self.earned - self.value[s][g];
        self.value[s][g] += (1.0 / self.tried[s][g].max(1) as f32).max(RATE) * self.surprise;
        self.deciding = false;
    }
}

pub struct NestMinds {
    pub ants: Vec<NestMind>,
    rng: Rng,
}

impl NestMinds {
    pub fn new(seed: u32) -> Self {
        Self { ants: Vec::new(), rng: Rng::new(derive_seed(seed, &[61])) }
    }

    /// After the networks ran, before the bodies act: decide, then walk toward the decision.
    pub fn decide(&mut self, u: &mut Underground, q: &Queen, ants: &mut Ants, how: Choice) {
        self.ants.resize_with(ants.count, NestMind::default);
        u.fetch.clear();
        u.fetch.resize(ants.count, 0);
        u.update_inward(q.pos);
        let (queen, larvae) = (q.hungry(), q.brood.iter().any(|b| b.hungry()));
        for a in 0..ants.count {
            if ants.alive[a] == 0 || ants.underground[a] == 0 {
                continue;
            }
            let (p, _, _) = u.body(a);
            let m = &mut self.ants[a];
            m.below = true;
            let held = ants.carrying[a];
            if held != carry::FOOD && (!m.deciding || m.age >= COMMIT) {
                m.finish();
                let s = if held == carry::SOIL {
                    HOLDING
                } else {
                    let smells = q.stats.food_store > 0 && u.inward(p).is_some_and(|(_, d)| d <= SMELL_STEPS);
                    usize::from(smells && queen) * 4
                        + usize::from(smells && larvae) * 2
                        + usize::from(u.loose_near(p, SEE_SOIL).is_some())
                };
                m.choose(s, how, &mut self.rng);
            }
            let toward: Option<V3> = if held == carry::FOOD {
                m.had_food = true;
                // Someone else may have fed them on the way: then whoever is still hungry.
                if m.goal == goal::QUEEN && !queen && larvae {
                    m.goal = goal::LARVAE;
                } else if m.goal == goal::LARVAE && !larvae && queen {
                    m.goal = goal::QUEEN;
                }
                if !queen && !larvae {
                    u.way_out(p).map(|t| t.0) // nobody needs it: back to the store
                } else {
                    let larva = if m.goal == goal::LARVAE { q.hungry_larva(p) } else { None };
                    let t = add(larva.map_or(q.pos, |i| q.brood[i].pos), p, -1.0);
                    if dot(t, t) < 16.0 { Some(t) } else { u.inward(p).map(|t| t.0) }
                }
            } else {
                match m.goal {
                    goal::QUEEN | goal::LARVAE => {
                        u.fetch[a] = 1;
                        u.way_out(p).map(|t| t.0)
                    }
                    goal::SOIL if held == carry::SOIL => u.way_out(p).map(|t| t.0),
                    goal::SOIL => {
                        if m.soil_at.is_none_or(|c| u.loose[c] == 0) {
                            m.soil_at = u.loose_near(p, SEE_SOIL);
                        }
                        m.soil_at.map(|c| add(Underground::centre(c), p, -1.0))
                    }
                    _ => continue, // instinct: the network does everything
                }
            };
            let grab = m.goal == goal::SOIL && held == carry::NONE && u.loose_in_reach(a);
            let turn = toward.and_then(|t| u.turn_toward(a, t));
            let o = &mut ants.outputs[a * N_OUTPUTS..(a + 1) * N_OUTPUTS];
            if let Some(t) = turn {
                o[out::TURN] = (0.85 * t + 0.15 * o[out::TURN]).clamp(-1.0, 1.0);
            }
            o[out::SPEED] = o[out::SPEED].max(0.8);
            o[out::PICK_UP] = if grab { 1.0 } else { 0.0 };
            o[out::DROP] = 0.0;
        }
    }

    /// After the bodies acted: hand over food, notice results, learn from finished decisions.
    pub fn learn(&mut self, u: &mut Underground, q: &mut Queen, ants: &mut Ants) {
        for a in 0..ants.count.min(self.ants.len()) {
            let m = &mut self.ants[a];
            if !m.below || ants.alive[a] == 0 {
                continue;
            }
            m.age += 1;
            m.discount *= DISCOUNT;
            if ants.underground[a] == 0 {
                if ants.carrying[a] == carry::SOIL {
                    m.earned += SOIL_OUT * m.discount;
                }
                m.finish();
                (m.below, m.had_food) = (false, false);
                continue;
            }
            let ev = ants.events[a];
            if ev & event::MATERIAL_PICKED != 0 && m.goal == goal::INSTINCT {
                m.earned += SOIL_MOVED * m.discount;
                m.finish(); // now it holds soil: a new situation
            }
            if ev & event::MATERIAL_DROPPED != 0 {
                m.earned -= SOIL_MOVED * m.discount;
                m.finish();
            }
            if matches!(m.goal, goal::QUEEN | goal::LARVAE) {
                u.activity[a] = activity::NURSING;
                ants.job[a] = if ants.carrying[a] == carry::FOOD { job::CARRYING } else { job::SEARCHING };
            }
            if ants.carrying[a] == carry::FOOD {
                let (p, _, _) = u.body(a);
                let near = |t: V3| {
                    let d = add(t, p, -1.0);
                    dot(d, d) < REACH * REACH
                };
                let fed = if m.goal == goal::QUEEN && q.hungry() && near(q.pos) {
                    q.feed_queen();
                    Some(log::FED_QUEEN)
                } else if m.goal == goal::LARVAE {
                    q.hungry_larva(p).filter(|&i| near(q.brood[i].pos)).map(|i| {
                        q.feed_larva(i);
                        log::FED_LARVA
                    })
                } else {
                    None
                };
                if let Some(kind) = fed {
                    ants.carrying[a] = carry::NONE;
                    m.earned += FED * m.discount;
                    m.had_food = false;
                    u.log_at(a, kind, p);
                    m.finish();
                }
            } else if m.had_food {
                m.had_food = false; // put it back in the store: nobody needed it
                m.finish();
            }
        }
    }
}
