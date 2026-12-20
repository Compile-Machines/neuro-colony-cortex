//! The nest underground: arrays and reports.

use crate::sim::Simulation;

use super::memory::set_out;

/// Open a fresh underground nest with room for `workers` ants at once, or close it with 0.
/// The ants themselves come from the colony, through the entrance.
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_underground(h: *mut Simulation, seed: u32, workers: u32) {
    unsafe { &mut *h }.set_underground(seed, workers.min(400) as usize);
}

/// Underground array ids, mirrored in TypeScript.
pub mod ug_field {
    /// u8 per cell (index (depth * L + z) * W + x): pellets of soil left (0 open, 255 rock)
    pub const SOIL: u32 = 0;
    /// u8 per cell: loose pellets lying there
    pub const LOOSE: u32 = 1;
    /// f32 per cell
    pub const PHEROMONE: u32 = 2;
    /// f32 per column: soil pellets on the surface above the column
    pub const MOUND: u32 = 3;
    /// f32 * 3 per ant: x, depth, z (cells)
    pub const ANT_POS: u32 = 4;
    /// f32 * 3 per ant: heading (unit vector, depth axis down)
    pub const ANT_HEAD: u32 = 5;
    /// f32 * 3 per ant: normal of the surface it stands on
    pub const ANT_UP: u32 = 6;
    /// u8 per ant: what it carries (constants::carry; SOIL while holding a pellet)
    pub const ANT_CARRYING: u32 = 7;
    /// u8 per ant (underground::activity)
    pub const ANT_ACTIVITY: u32 = 8;
    /// f32 per ant * 6: this tick's outputs (what its brain decided)
    pub const ANT_OUTPUTS: u32 = 9;
    /// u8 per ant: 1 while it is underground (ant arrays are indexed like the colony's)
    pub const ANT_PRESENT: u32 = 10;
}

/// Pointer to an underground array, or null when the underground is off.
///
/// # Safety
/// `h` must be a live handle. Valid until the underground is switched off or rebuilt.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_ug_ptr(h: *mut Simulation, id: u32) -> *const u8 {
    let s = unsafe { &*h };
    let Some(u) = &s.underground else { return core::ptr::null() };
    match id {
        ug_field::SOIL => u.soil.as_ptr(),
        ug_field::LOOSE => u.loose.as_ptr(),
        ug_field::PHEROMONE => u.pheromone.as_ptr().cast(),
        ug_field::MOUND => u.mound.as_ptr().cast(),
        ug_field::ANT_POS => u.pos.as_ptr().cast(),
        ug_field::ANT_HEAD => u.head.as_ptr().cast(),
        ug_field::ANT_UP => u.up.as_ptr().cast(),
        ug_field::ANT_CARRYING => s.ants.carrying.as_ptr(),
        ug_field::ANT_ACTIVITY => u.activity.as_ptr(),
        ug_field::ANT_OUTPUTS => s.ants.outputs.as_ptr().cast(),
        ug_field::ANT_PRESENT => s.ants.underground.as_ptr(),
        _ => core::ptr::null(),
    }
}

/// Underground layout, stats, activity counts and the events since the last call (drained),
/// as JSON in OUT. Returns 0 when the underground is off.
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_ug_report(h: *mut Simulation) -> u32 {
    let s = unsafe { &mut *h };
    let Some(u) = &mut s.underground else { return 0 };
    let events = std::mem::take(&mut u.events);
    let (loose, held, surface) = u.soil_accounted(&s.world, &s.ants);
    let j = serde_json::json!({
        "width": crate::colony::underground::W,
        "depth": crate::colony::underground::D,
        "length": crate::colony::underground::L,
        "entranceX": u.entrance_x,
        "entranceZ": u.entrance_z,
        "version": u.version,
        "capacity": u.capacity,
        "colony": s.ants.count,
        "living": s.ants.alive.iter().filter(|&&v| v != 0).count(),
        "life": s.life.as_ref().map(|l| l.stats),
        "hungryWorkers": if s.life.is_some() { (0..s.ants.count).filter(|&a| s.ants.alive[a] != 0 && s.ants.energy[a] < 0.25).count() } else { 0 },
        "stats": u.stats,
        "soil": { "loose": loose, "held": held, "surface": surface },
        "activity": u.activity_counts(&s.ants),
        "activityNames": crate::colony::underground::activity::NAMES,
        "events": events,
        "hash": u.hash(),
        // Flat: x, depth, z (cell) per piece of food lying in the tunnels.
        "food": u.food.iter().flat_map(|&c| { let c = c as usize; [c % crate::colony::underground::W, c / (crate::colony::underground::W * crate::colony::underground::L), (c / crate::colony::underground::W) % crate::colony::underground::L] }).collect::<Vec<usize>>(),
        "queen": s.queen.as_ref().map(|q| serde_json::json!({
            "pos": q.pos,
            "heading": q.heading,
            "stats": q.stats,
            // Flat: x, depth, z, stage (0 egg, 1 larva, 2 pupa) per brood item.
            "brood": q.brood.iter().flat_map(|b| [b.pos[0], b.pos[1], b.pos[2], f32::from(b.stage())]).collect::<Vec<f32>>(),
            "stageNames": crate::colony::queen::STAGE_NAMES,
            "needsCare": s.care,
            "rules": {
                "layEvery": crate::colony::queen::LAY_EVERY,
                "eggCost": crate::colony::queen::EGG_COST,
                "stages": crate::colony::queen::STAGES,
                "larvaMeals": crate::colony::queen::LARVA_MEALS,
            },
        })),
    });
    set_out(j.to_string());
    1
}

/// The nest's soil version (bumped when soil or loose pellets change), or -1 without a nest.
///
/// # Safety
/// `h` must be a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_ug_version(h: *mut Simulation) -> i32 {
    unsafe { &*h }.underground.as_ref().map_or(-1, |u| u.version as i32)
}
