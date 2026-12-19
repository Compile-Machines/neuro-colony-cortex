//! Neuro Colony Cortex engine: world, water, pheromones, ants, their brains, the colony brain,
//! and learning (supervised pretraining, reinforcement learning during life, evolution).
//! Plain Rust with no browser dependencies, so it runs the same in WebAssembly and in `cargo test`.

pub mod ants;
pub mod brain;
pub mod care;
pub mod colony;
pub mod constants;
pub mod controller;
pub mod edit;
pub mod evolve;
pub mod ffi;
pub mod ffi_learn;
pub mod field;
pub mod instinct;
pub mod learning;
pub mod mind;
pub mod queen;
pub mod rng;
pub mod sim;
pub mod supervised;
pub mod underground;
pub mod water;
pub mod world;
pub mod worldgen;
