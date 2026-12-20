//! Neuro Colony Cortex engine: world, water, pheromones, ants, their brains, the colony brain,
//! and learning (supervised pretraining, reinforcement learning during life, evolution).
//! Plain Rust with no browser dependencies, so it runs the same in WebAssembly and in `cargo test`.

pub mod brain;
pub mod colony;
pub mod common;
pub mod environment;
pub mod learning;
pub mod sim;
pub mod wasm;
