//! What each event is worth.

use serde::{Deserialize, Serialize};

use crate::colony::ants::event;

/// Reward (or penalty, if negative) for each event, per ant per tick.
/// Lessons define these; the same numbers drive learning during life and evolution's score.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct Rewards {
    pub food_picked: f32,
    pub food_delivered: f32,
    pub material_picked: f32,
    pub material_dropped: f32,
    pub material_pushed: f32,
    pub blocked: f32,
    pub in_water: f32,
    pub food_dropped: f32,
    /// A hungry queen or larva ate food this ant put down.
    pub fed_nestmate: f32,
    /// Ate while hungry.
    pub ate: f32,
}

impl Default for Rewards {
    fn default() -> Self {
        Self::foraging()
    }
}

impl Rewards {
    /// Foraging: find food, bring it home. Mild costs for bumping into things and wading.
    pub fn foraging() -> Self {
        Self {
            food_picked: 1.0,
            food_delivered: 5.0,
            material_picked: -0.1,
            material_dropped: 0.0,
            material_pushed: 0.0,
            blocked: -0.005,
            in_water: -0.01,
            // Cancels the pick-up reward, so dropping food and picking it up again earns nothing
            // (without this, learning finds that loophole and farms it).
            food_dropped: -1.0,
            fed_nestmate: 5.0,
            ate: 1.0,
        }
    }

    /// In the order of `event::NAMES`.
    pub fn weights(&self) -> [f32; event::COUNT] {
        [
            self.food_picked,
            self.food_delivered,
            self.material_picked,
            self.material_dropped,
            self.material_pushed,
            self.blocked,
            self.in_water,
            self.food_dropped,
            self.fed_nestmate,
            self.ate,
        ]
    }

    /// Reward for one ant's events this tick.
    #[inline]
    pub fn score(w: &[f32; event::COUNT], ev: u16) -> f32 {
        let mut r = 0.0;
        for (i, &wi) in w.iter().enumerate() {
            if ev & (1 << i) != 0 {
                r += wi;
            }
        }
        r
    }
}
