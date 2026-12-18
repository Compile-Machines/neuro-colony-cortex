//! CortiColony engine: world, water, pheromones, ants and (later) brains and training.
//! Plain Rust with no browser dependencies, so it runs the same in WebAssembly and in `cargo test`.

pub mod ants;
pub mod constants;
pub mod controller;
pub mod ffi;
pub mod field;
pub mod rng;
pub mod sim;
pub mod water;
pub mod world;
pub mod worldgen;
