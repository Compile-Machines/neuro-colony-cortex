//! The colony underground: a 3D block of soil below the nest entrance.
//!
//! There is one colony. The same ants that forage walk into the entrance hole at the centre
//! of the nest and come back out of it; nothing assigns them to "nest work". Down here their
//! senses are re-mapped to life in the soil (the brain is the ant's own, unchanged):
//!
//! - "food smell" is soil just ahead of the head (a tunnel face, or a loose pellet), so "pick
//!   up" digs;
//! - "carrying" reads as carrying food while the ant holds a soil pellet, so it heads "home";
//! - the nest-direction senses point to the entrance, so home is the way out;
//! - pheromone is a separate underground field, laid and followed with the same outputs.
//!
//! Bodies walk on surfaces, as real ants do: an ant stands on whatever soil touches it (floor,
//! wall or ceiling), its brain steers left and right on that surface, and walking into a wall
//! means climbing onto it. With nothing to hold on to it falls. The head looks slightly down
//! at the surface ahead, so digging forward also digs downward: tunnels can descend without
//! any rule saying so.
//!
//! An ant that reaches the top of the shaft climbs out holding whatever it holds. Soil it
//! brings up is ordinary surface material, put down where the ant decides. Every pellet is
//! accounted for (`soil_accounted`). Foragers leave food at the nest entrance, which is the
//! colony's store. With care on (`Simulation::care`) an ant can pick a piece up there, carry it in
//! its jaws and put it down anywhere; a hungry queen or larva eats what lies within its reach.
//! Ants smell hunger along the tunnels (`hunger smell` senses) and feel food near and in their
//! jaws. What they do with those senses is up to each ant's network: nothing steers them. Loose
//! pellets fall to the tunnel floor. Simplifications: soil does not cave in, one entrance.

mod act;
mod entrance;
mod founding;
mod paths;
mod records;
mod sense;
mod space;
mod vectors;

pub use records::{Event, Stats, activity, log};
pub use space::idx;
pub(crate) use vectors::{V3, add, dot};

use crate::common::rng::Rng;

/// Cells across (x), down (depth) and along (z).
pub const W: usize = 80;
pub const D: usize = 128;
pub const L: usize = 80;
pub const CELLS: usize = W * D * L;
/// Soil value of a rock: cannot be dug.
pub const ROCK: u8 = 255;
const MAX_LOOSE: u8 = 6;
const PHER_MAX: f32 = 20.0;
const PHER_KEEP: f32 = 0.996;
/// Pheromone evaporates in steps of this many ticks (same rate, less work).
const PHER_EVERY: u64 = 8;
const SENSE_DIST: f32 = 2.0;
const SENSE_ANGLE: f32 = 0.7;
/// Chance per tick that a digging attempt loosens a pellet (digging takes effort).
const DIG_CHANCE: f32 = 0.35;
/// How far the head looks down toward the surface it walks on (0 = straight ahead).
const HEAD_TILT: f32 = 0.4;
/// Falling speed (cells per tick) with nothing to hold on to.
const FALL: f32 = 0.5;
/// An underground ant this close to the top of the shaft climbs out.
const EXIT_RADIUS: f32 = 2.56;
/// A surface ant this close to the centre of the nest walks into the entrance hole.
pub const HOLE_RADIUS: f32 = 1.0;
/// Surface cells per underground cell.
pub const CELL: f32 = 0.5;

pub struct Underground {
    pub entrance_x: usize,
    pub entrance_z: usize,
    /// Pellets left in each cell (0 = open, ROCK = undiggable). Index with `idx`.
    pub soil: Vec<u8>,
    /// Loose pellets lying in open cells.
    pub loose: Vec<u8>,
    pub pheromone: Vec<f32>,
    /// Soil on the surface along the line through the entrance (pellets per column of x),
    /// read from the world each tick, for the side view.
    pub mound: Vec<f32>,
    /// Bodies while underground, indexed like the colony's ants: position (x, depth, z, in
    /// cells), heading and the normal of the surface the ant stands on (unit vectors, depth
    /// axis pointing down). Meaningful where `Ants::underground` is set.
    pub pos: Vec<f32>,
    pub head: Vec<f32>,
    pub up: Vec<f32>,
    pub activity: Vec<u8>,
    hold: Vec<u8>,
    /// Set when an ant has just come through the hole, until it has moved away from it.
    lock: Vec<u8>,
    /// Most ants underground at once (room in the nest).
    pub capacity: usize,
    occ: Vec<u16>,
    rng: Rng,
    pub stats: Stats,
    pub events: Vec<Event>,
    pub tick: u64,
    /// Bumped whenever soil or loose pellets change (views rebuild from it).
    pub version: u32,
    /// Steps along open tunnels to the top of the shaft (u16::MAX: not connected). Recomputed
    /// when a cell is dug open; this is the ant's memory of the way out along its tunnels.
    home: Vec<u16>,
    home_cells: Vec<u32>,
    opened: u32,
    home_for: u32,
    /// The same from whoever is hungry: how their smell spreads along the tunnels.
    hunger: Vec<u16>,
    hunger_cells: Vec<u32>,
    /// Cells where food lies in the tunnels, one entry per piece.
    pub food: Vec<u32>,
    /// Pieces at the entrance store, as of this tick.
    store: u64,
    /// Loose pellets fall to the floor. On with care (see `Simulation::care`); off in the simpler model that
    /// networks are pretrained and compared in.
    pub settling: bool,
}
