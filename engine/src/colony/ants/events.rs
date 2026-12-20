//! What can happen to an ant in a tick, and the colony totals.

/// Things an ant can run into or do in one tick. Lessons attach rewards to these.
pub mod event {
    pub const FOOD_PICKED: u16 = 1;
    pub const FOOD_DELIVERED: u16 = 2;
    pub const MATERIAL_PICKED: u16 = 4;
    pub const MATERIAL_DROPPED: u16 = 8;
    pub const MATERIAL_PUSHED: u16 = 16;
    pub const BLOCKED: u16 = 32;
    pub const IN_WATER: u16 = 64;
    /// Food put down anywhere except the nest.
    pub const FOOD_DROPPED: u16 = 128;
    /// Food it put down was eaten on the spot by a hungry nestmate (queen or larva).
    pub const FED_NESTMATE: u16 = 256;
    /// Ate, and was hungry.
    pub const ATE: u16 = 512;
    pub const COUNT: usize = 10;
    pub const NAMES: [&str; COUNT] = [
        "foodPicked", "foodDelivered", "materialPicked", "materialDropped", "materialPushed", "blocked", "inWater", "foodDropped", "fedNestmate", "ate",
    ];
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Metrics {
    pub food_delivered: u32,
    pub food_picked_up: u32,
    /// Food put down outside the nest.
    pub food_dropped: u32,
    pub material_picked_up: u32,
    pub material_dropped: u32,
    pub material_pushed: u32,
    pub blocked_moves: u32,
    /// Ant-ticks spent standing in water.
    pub wading: u32,
    /// Meals the queen and larvae ate, and workers raised, with the nest open.
    pub meals_eaten: u32,
    pub workers_born: u32,
    pub workers_starved: u32,
    pub water_sourced: f64,
    pub water_drained: f64,
    pub water_evaporated: f64,
}
