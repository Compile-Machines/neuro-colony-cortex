use cortex_engine::ants::{Ants, Metrics, N_OUTPUTS, act_all, out};
use cortex_engine::constants::{carry, material};
use cortex_engine::world::{NestSite, World};

/// A 10x3 strip with a nest at the left; one ant at (3.5, 1.5) facing +x.
fn strip() -> (World, Ants) {
    let mut w = World::new(10, 3);
    w.nest[10] = 1;
    w.nests.push(NestSite { id: 1, x: 0.5, y: 1.5, radius: 1.0 });
    let mut ants = Ants::new(1);
    ants.alive[0] = 1;
    ants.x[0] = 3.5;
    ants.y[0] = 1.5;
    (w, ants)
}

fn set(ants: &mut Ants, vals: &[(usize, f32)]) {
    ants.outputs[..N_OUTPUTS].fill(0.0);
    for &(k, v) in vals {
        ants.outputs[k] = v;
    }
}

#[test]
fn food_counts_only_when_dropped_in_nest() {
    let (mut w, mut ants) = strip();
    let mut m = Metrics::default();
    w.food[13] = 1;
    set(&mut ants, &[(out::PICK_UP, 1.0)]);
    act_all(&mut w, &mut ants, &mut m);
    assert_eq!(ants.carrying[0], carry::FOOD);
    assert_eq!(w.food[13], 0);

    set(&mut ants, &[(out::DROP, 1.0)]);
    act_all(&mut w, &mut ants, &mut m);
    assert_eq!(m.food_delivered, 0, "dropped outside the nest");
    assert_eq!(w.food[13], 1);

    set(&mut ants, &[(out::PICK_UP, 1.0)]);
    act_all(&mut w, &mut ants, &mut m);
    ants.x[0] = 0.5;
    set(&mut ants, &[(out::DROP, 1.0)]);
    act_all(&mut w, &mut ants, &mut m);
    assert_eq!(m.food_delivered, 1);
    assert_eq!(ants.carrying[0], carry::NONE);
}

#[test]
fn material_drops_ahead_and_stacks_to_limit() {
    let (mut w, mut ants) = strip();
    let mut m = Metrics::default();
    for _ in 0..4 {
        ants.carrying[0] = carry::PEBBLE;
        set(&mut ants, &[(out::DROP, 1.0)]);
        act_all(&mut w, &mut ants, &mut m);
    }
    assert_eq!(w.material_type[14], material::PEBBLE);
    assert_eq!(w.material_count[14], 3);
    assert_eq!(w.material_count[13], 1, "4th unit falls where the ant stands");
}

#[test]
fn push_moves_material_forward() {
    let (mut w, mut ants) = strip();
    let mut m = Metrics::default();
    w.material_type[14] = material::TWIG;
    w.material_count[14] = 1;
    set(&mut ants, &[(out::PUSH, 1.0)]);
    act_all(&mut w, &mut ants, &mut m);
    assert_eq!(w.material_count[14], 0);
    assert_eq!(w.material_count[15], 1);
    assert_eq!(m.material_pushed, 1);
}

#[test]
fn walls_and_deep_water_block_movement() {
    let (mut w, mut ants) = strip();
    let mut m = Metrics::default();
    w.wall[14] = 1;
    set(&mut ants, &[(out::SPEED, 1.0)]);
    for _ in 0..5 { act_all(&mut w, &mut ants, &mut m); }
    assert_eq!(ants.x[0] as usize, 3);
    w.wall[14] = 0;
    w.water[14] = 1.0;
    for _ in 0..5 { act_all(&mut w, &mut ants, &mut m); }
    assert_eq!(ants.x[0] as usize, 3);
    assert!(m.blocked_moves > 0);
}
