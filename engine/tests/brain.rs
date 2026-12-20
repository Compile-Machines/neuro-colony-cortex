use cortex_engine::colony::ants::{N_ASSOC, N_HIDDEN, N_INPUTS, N_MEMORY, N_OUTPUTS};
use cortex_engine::brain::network::{BORN_PAIRS, Brain, GENOME_LEN, PAIRS, gene, pair_genes};
use cortex_engine::common::rng::Rng;

#[test]
fn zero_weights_give_neutral_outputs() {
    let b = Brain::from_genome(vec![0.0; GENOME_LEN]).unwrap();
    let mut h = [0.0; N_HIDDEN];
    let mut o = [0.0; N_OUTPUTS];
    b.forward(&[1.0; N_INPUTS], &mut h, &mut o);
    assert!(h.iter().all(|&v| v == 0.0));
    assert_eq!(o[0], 0.0, "turn = tanh(0)");
    assert!(o[1..].iter().all(|&v| (v - 0.5).abs() < 1e-6), "others = sigmoid(0)");
}

#[test]
fn hidden_layer_remembers_past_inputs() {
    let mut rng = Rng::new(4);
    let b = Brain::random(&mut rng);
    let mut h = [0.0; N_HIDDEN];
    let mut o = [0.0; N_OUTPUTS];
    b.forward(&[1.0; N_INPUTS], &mut h, &mut o);
    let after_signal = h;
    // Same (zero) input now, but different history -> different state.
    let mut h_fresh = [0.0; N_HIDDEN];
    b.forward(&[0.0; N_INPUTS], &mut h, &mut o);
    let mut o2 = [0.0; N_OUTPUTS];
    b.forward(&[0.0; N_INPUTS], &mut h_fresh, &mut o2);
    assert_ne!(h, h_fresh, "memory of the earlier input persists");
    assert_ne!(after_signal, [0.0; N_HIDDEN]);
    assert!(h.iter().all(|v| v.abs() <= 1.0));
}

#[test]
fn rejects_wrong_length_or_non_finite_genomes() {
    assert!(Brain::from_genome(vec![0.0; GENOME_LEN - 1]).is_none());
    let mut g = vec![0.0; GENOME_LEN];
    g[3] = f32::NAN;
    assert!(Brain::from_genome(g).is_none());
}

/// Mirror of the inputs: left and right twins swap, nest side and hunger side change sign.
fn mirror(x: &[f32; N_INPUTS]) -> [f32; N_INPUTS] {
    let mut m = *x;
    m.swap(0, 2);
    m[4] = -x[4];
    m[13] = -x[13];
    for left in [20, 22, 24, 26] {
        m.swap(left, left + 1);
    }
    m
}

#[test]
fn brain_is_bilateral_no_built_in_turn() {
    for seed in 1..20 {
        let mut b = Brain::random(&mut Rng::new(seed));
        // Neurons grown later must keep the symmetry too, with a say in every action.
        let mut rng = Rng::new(seed + 100);
        let listen: Vec<f32> = (0..N_MEMORY).map(|_| rng.normal() as f32).collect();
        let p = b.grow(&listen, &mut rng).unwrap();
        b.update_genome(|g| pair_genes(p).for_each(|i| g[i] += 0.3));
        // Symmetric senses (same on both sides), no noise: walks straight, forever.
        let sym = [0.3, 0.9, 0.3, 0.5, 0.0, 1.0, 0.4, 0.0, 0.2, 0.0, 0.1, 1.0, 0.6, 0.0, 0.8, 0.5, 1.0, 0.0, 0.4, 0.5, 1.0, 1.0, 0.6, 0.6, 0.2, 0.2, 0.3, 0.3, 1.0, 0.7];
        let (mut h, mut o) = ([0.0; N_HIDDEN], [0.0; N_OUTPUTS]);
        for _ in 0..50 {
            b.forward(&sym, &mut h, &mut o);
            assert!(o[0].abs() < 1e-5, "seed {seed}: turn {} with symmetric senses", o[0]);
        }
        // Mirrored world -> mirrored turn, identical other actions.
        let x = [0.9, 0.2, 0.1, 0.7, 0.8, -0.3, 0.5, 1.0, 0.4, 0.2, 0.0, 0.0, 0.3, -0.6, 0.4, 0.7, 0.0, 1.0, 0.2, 0.9, 1.0, 0.0, 0.8, 0.1, 0.0, 0.5, 0.3, 0.1, 1.0, 0.4];
        let (mut h1, mut o1, mut h2, mut o2) = ([0.0; N_HIDDEN], [0.0; N_OUTPUTS], [0.0; N_HIDDEN], [0.0; N_OUTPUTS]);
        for _ in 0..20 {
            b.forward(&x, &mut h1, &mut o1);
            b.forward(&mirror(&x), &mut h2, &mut o2);
        }
        assert!((o1[0] + o2[0]).abs() < 1e-5, "seed {seed}: turns {} vs {}", o1[0], o2[0]);
        for k in 1..N_OUTPUTS {
            assert!((o1[k] - o2[k]).abs() < 1e-5);
        }
    }
}

#[test]
fn growing_neurons_changes_nothing_until_they_learn() {
    let mut rng = Rng::new(3);
    let born = Brain::random(&mut rng);
    assert_eq!(born.assoc_count(), 2 * BORN_PAIRS);
    let mut b = born.clone();
    let (mut h1, mut h2, mut o1, mut o2) = ([0.0; N_HIDDEN], [0.0; N_HIDDEN], [0.0; N_OUTPUTS], [0.0; N_OUTPUTS]);
    for t in 0..40 {
        let x: Vec<f32> = (0..N_INPUTS).map(|_| rng.next_f32()).collect();
        born.forward(&x, &mut h1, &mut o1);
        b.forward(&x, &mut h2, &mut o2);
        assert_eq!(o1, o2, "a new pair has no say yet");
        if t % 4 == 3 {
            b.grow(&h2[..N_MEMORY], &mut rng);
        }
    }
    assert_eq!(b.assoc_count(), N_ASSOC, "it grows until there is no room");
    assert!(b.grow(&h2[..N_MEMORY], &mut rng).is_none());
    assert!(h2[N_MEMORY..].iter().all(|v| *v != 0.0), "grown neurons are active");
    // A saved brain keeps what it grew, and a grown neuron can come to matter.
    let mut g = b.genome().to_vec();
    g[gene::A_OUT + (PAIRS - 1) * N_OUTPUTS + 1] = 2.0;
    let saved = Brain::from_genome(g).unwrap();
    assert_eq!(saved.assoc_count(), N_ASSOC);
    saved.forward(&[0.5; N_INPUTS], &mut h2.clone(), &mut o1);
    b.forward(&[0.5; N_INPUTS], &mut h2, &mut o2);
    assert_ne!(o1[1], o2[1]);
}
