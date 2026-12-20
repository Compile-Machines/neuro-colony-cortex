//! Builds a world from plain data. Lessons (later stages) change these fields;
//! nothing here knows about a particular task such as dam building.
//! Positions are fractions of the map (0..1).

mod config;
mod generate;
mod patches;
mod presets;

pub use config::{Barrier, BarrierKind, FoodConfig, NestConfig, PondConfig, StreamConfig, Terrain, WorldConfig};
pub use generate::generate_world;
pub use patches::place_patch;
pub use presets::{Preset, presets};
