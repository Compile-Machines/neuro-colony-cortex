/// Simulated time: 10 ticks = 1 simulated second.
pub const TICKS_PER_SECOND: u32 = 10;

pub mod material {
    pub const NONE: u8 = 0;
    pub const TWIG: u8 = 1;
    pub const PEBBLE: u8 = 2;
}

/// What an ant is holding.
pub mod carry {
    pub const NONE: u8 = 0;
    pub const FOOD: u8 = 1;
    pub const TWIG: u8 = 2;
    pub const PEBBLE: u8 = 3;
}

/// Current job, derived from what the ant actually did this tick.
pub mod job {
    pub const SEARCHING: u8 = 0;
    pub const CARRYING: u8 = 1;
    pub const BUILDING: u8 = 2;
    pub const RESTING: u8 = 3;
}

pub const MAX_STACK: u8 = 3;
pub const MAX_FOOD_PER_CELL: u8 = 8;
/// Ants cannot walk into water deeper than this.
pub const WADE_DEPTH: f32 = 0.12;

/// How easily water passes a cell holding material, indexed [material][stack height].
/// 1 = open ground, 0 = sealed. One twig leaks a lot; stacked pebbles barely leak.
pub const PERMEABILITY: [[f32; 4]; 3] = [
    [1.0, 1.0, 1.0, 1.0],
    [1.0, 0.35, 0.12, 0.04],
    [1.0, 0.12, 0.015, 0.002],
];

pub const ANT_MAX_SPEED: f32 = 0.6; // cells per tick
pub const ANT_MAX_TURN: f32 = 0.5; // radians per tick
/// Spontaneous activity of each memory neuron per tick (uniform noise, this standard deviation).
/// Real neurons are noisy: identical wiring never gives identical ants. Seeded, so runs repeat.
pub const NEURAL_NOISE: f32 = 0.35;
/// Motor noise on each action's input per tick: real movements are never exactly repeatable.
/// Together with NEURAL_NOISE this is the exploration that reinforcement learning learns from.
pub const MOTOR_NOISE: f32 = 0.15;
pub const PHEROMONE_DEPOSIT: f32 = 1.0;
pub const PHEROMONE_MAX: f32 = 20.0;
