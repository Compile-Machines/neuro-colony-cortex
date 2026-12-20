use cortex_engine::environment::field::{FieldParams, diffuse};
use cortex_engine::environment::world::{World, sum};

fn step(w: &mut World, p: FieldParams, n: u32) {
    for _ in 0..n {
        diffuse(&mut w.pheromone, &mut w.scratch_field, &w.wall, w.width, w.height, &p);
    }
}

#[test]
fn spreads_without_losing_mass() {
    let mut w = World::new(21, 21);
    w.pheromone[10 * 21 + 10] = 100.0;
    step(&mut w, FieldParams { diffusion: 0.2, evaporation: 0.0 }, 50);
    assert!(sum(&w.pheromone) > 99.0);
    assert!(w.pheromone[10 * 21 + 12] > 0.0);
    assert!(w.pheromone[10 * 21 + 10] < 100.0);
}

#[test]
fn evaporates() {
    let mut w = World::new(10, 10);
    w.pheromone.fill(5.0);
    step(&mut w, FieldParams { diffusion: 0.1, evaporation: 0.02 }, 100);
    let expected = 500.0 * 0.98f64.powi(100);
    assert!((sum(&w.pheromone) - expected).abs() < 0.5);
}

#[test]
fn does_not_cross_walls() {
    let mut w = World::new(10, 5);
    for y in 0..5 { w.wall[y * 10 + 5] = 1; }
    w.pheromone[2 * 10 + 2] = 50.0;
    step(&mut w, FieldParams { diffusion: 0.3, evaporation: 0.0 }, 200);
    for y in 0..5 {
        for x in 5..10 {
            assert_eq!(w.pheromone[y * 10 + x], 0.0);
        }
    }
}
