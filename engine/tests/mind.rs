//! The ant's own mind: memory, decisions, learning from outcomes, telling others.

use cortex_engine::ants::{Ants, N_INPUTS, event};
use cortex_engine::constants::carry;
use cortex_engine::learning::Rewards;
use cortex_engine::mind::{Minds, goal};
use cortex_engine::sim::{ControllerKind, SimSetup, Simulation};
use cortex_engine::world::World;
use cortex_engine::worldgen::{WorldConfig, generate_world};

fn one_ant(n: usize) -> (World, Ants, Minds) {
    let w = generate_world(&WorldConfig::foraging(), 1);
    let mut ants = Ants::new(n);
    for a in 0..n {
        ants.alive[a] = 1;
        ants.x[a] = 20.0 + 10.0 * a as f32;
        ants.y[a] = 20.0;
    }
    (w, ants, Minds::new(1, Rewards::foraging()))
}

/// The ant finds food at its spot and brings it home.
fn find_food(w: &World, ants: &mut Ants, m: &mut Minds, a: usize) {
    ants.events[a] = event::FOOD_PICKED;
    ants.carrying[a] = carry::FOOD;
    m.learn(ants);
    ants.events[a] = event::FOOD_DELIVERED;
    ants.carrying[a] = carry::NONE;
    m.learn(ants);
    ants.events[a] = 0;
    m.decide(w, ants, false);
}

#[test]
fn a_good_outcome_raises_the_value_of_the_goal_that_led_to_it() {
    let (w, mut ants, mut m) = one_ant(2);
    m.decide(&w, &mut ants, false);
    let (g, s) = (m.ants[0].goal, m.ants[0].situation);
    let other = m.ants[1].general;
    find_food(&w, &mut ants, &mut m, 0);
    assert!(m.ants[0].expects(s, g) > 1.0, "{}", m.ants[0].expects(s, g));
    assert!(m.ants[0].surprise > 5.0, "food out of nowhere is a big surprise");
    assert_eq!(m.ants[1].general, other, "another ant learns nothing from it");
}

#[test]
fn remembers_food_and_stops_trusting_an_empty_place() {
    let (w, mut ants, mut m) = one_ant(1);
    m.decide(&w, &mut ants, false);
    find_food(&w, &mut ants, &mut m, 0);
    let p = m.ants[0].places[0];
    assert_eq!((p.x, p.y, p.told_by), (20.0, 20.0, None));
    // Nothing smells here any more. Standing on the spot, whenever it chooses to go back there
    // it finds nothing, and in the end forgets the place.
    ants.inputs[..N_INPUTS].fill(0.0);
    for _ in 0..20_000 {
        m.decide(&w, &mut ants, false);
        m.learn(&ants);
        if m.ants[0].places.is_empty() {
            return;
        }
    }
    panic!("never forgot the empty place");
}

#[test]
fn trouble_makes_it_think_again_at_once() {
    let (w, mut ants, mut m) = one_ant(1);
    m.decide(&w, &mut ants, false);
    let n = m.ants[0].decisions;
    ants.events[0] = event::IN_WATER;
    m.learn(&ants);
    m.decide(&w, &mut ants, false);
    assert_eq!(m.ants[0].decisions, n + 1);
    assert_eq!(m.ants[0].situation % 2, 1, "it knows it is in trouble");
}

#[test]
fn touching_ants_tell_only_when_signals_are_on() {
    for on in [false, true] {
        let (w, mut ants, mut m) = one_ant(2);
        m.decide(&w, &mut ants, false);
        find_food(&w, &mut ants, &mut m, 0);
        ants.x[1] = ants.x[0] + 0.5;
        for _ in 0..10 {
            m.decide(&w, &mut ants, on);
        }
        let heard = m.ants[1].places.first().and_then(|p| p.told_by);
        assert_eq!(heard, on.then_some(0));
    }
}

#[test]
fn runs_with_minds_repeat_exactly_and_minds_change_behaviour() {
    let run = |minds: bool, signals: bool| {
        let setup = SimSetup { world: WorldConfig::stream(), ant_count: 150, seed: 3, pheromones_enabled: true, controller: ControllerKind::Neural, genome: None, brain_label: None };
        let mut s = Simulation::new(&setup);
        s.colony.ant_signals = signals;
        s.set_underground(3, 40);
        if minds {
            s.minds = Some(Minds::new(3, Rewards::foraging()));
        }
        s.run(1500);
        (s.state_hash(), s.minds.as_ref().map(|m| (m.hash(), m.told, m.ants.iter().any(|a| a.goal == goal::EXPLORE))))
    };
    let a = run(true, true);
    assert_eq!(a, run(true, true));
    assert_ne!(a.0, run(false, true).0);
    assert_eq!(run(true, false).1.unwrap().1, 0, "signals off: nothing is told");
}
