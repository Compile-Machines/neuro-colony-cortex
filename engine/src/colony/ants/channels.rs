//! What an ant senses and decides, by name, and the size of its brain.

/// What each ant senses, normalised to roughly -1..1.
pub const INPUT_NAMES: [&str; 30] = [
    "pheromone left",
    "pheromone center",
    "pheromone right",
    "food smell",
    "nest direction (side)",
    "nest direction (ahead)",
    "nest distance",
    "carrying",
    "nearby ants",
    "water nearby",
    "material nearby",
    "wall height ahead",
    "colony signal",
    // Only felt inside the nest (0 on the surface); see colony/underground.
    "hunger smell (side)",
    "hunger smell (ahead)",
    "hunger smell (strength)",
    "food within reach",
    "food in jaws (nest)",
    // Its own body (0 while ants neither hunger nor age; see life.rs).
    "own hunger",
    "own age",
    // Antennae touching a wall, deep water or soil to either side.
    "obstacle left",
    "obstacle right",
    // The same things as above, but told apart by side, so an ant can steer by them. Underground,
    // soil plays the part of food smell here too.
    "food smell left",
    "food smell right",
    "ants left",
    "ants right",
    "material left",
    "material right",
    // What just happened to it.
    "bumped",
    "recent food",
];

pub const OWN_HUNGER: usize = 18;
pub const OWN_AGE: usize = 19;
pub const OBSTACLE: usize = 20;
/// Left one of each pair; the right one follows it.
pub const FOOD_SIDES: usize = 22;
pub const ANT_SIDES: usize = 24;
pub const MATERIAL_SIDES: usize = 26;
pub const BUMPED: usize = 28;
pub const RECENT_FOOD: usize = 29;
/// Angle of the antennae that feel for obstacles.
pub const FEELER_ANGLE: f32 = 0.9;
pub const N_INPUTS: usize = INPUT_NAMES.len();
/// What each ant decides. Turn is -1..1, the rest 0..1; actions fire above 0.5.
pub const OUTPUT_NAMES: [&str; 7] = ["turn", "speed", "release pheromone", "pick up", "drop", "push", "eat"];
pub const N_OUTPUTS: usize = OUTPUT_NAMES.len();

pub mod out {
    pub const TURN: usize = 0;
    pub const SPEED: usize = 1;
    pub const PHEROMONE: usize = 2;
    pub const PICK_UP: usize = 3;
    pub const DROP: usize = 4;
    pub const PUSH: usize = 5;
    /// Eat the food in its jaws (only a hungry ant can).
    pub const EAT: usize = 6;
}

/// First hidden layer: neurons with short-term memory.
pub const N_MEMORY: usize = 20;

/// Second hidden layer: room for this many association neurons. A brain starts with some of them
/// and grows the others (see brain/network); the ones it has not grown stay silent.
pub const N_ASSOC: usize = 24;
/// Hidden neurons per ant brain, both layers.
pub const N_HIDDEN: usize = N_MEMORY + N_ASSOC;
