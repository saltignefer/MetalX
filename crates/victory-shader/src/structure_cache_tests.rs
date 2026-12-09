//! The memory [`Bools`] keeps between calls changes no answer and no node: epoch marks walk
//! as the `Vec::contains` walk did (across wrap-around too), `given` remembered gives the
//! node a recomputation makes and leaves the tables as it would, and `meet` remembered
//! answers as a fresh search, and `support` stays exact once it stops keeping answers at its
//! cap of atoms.

use super::*;

fn random(seed: u64) -> impl FnMut(usize) -> usize {
    let mut state = seed;
    move |n: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % n as u64) as usize
    }
}

/// `vars` as it was: linear `contains` over the nodes seen and the variables found.
fn vars_reference(b: &Bools, root: Bool) -> Vec<u32> {
    let (mut seen, mut vars, mut stack) = (Vec::new(), Vec::new(), vec![root]);
    while let Some(x) = stack.pop() {
        let (v, lo, hi) = b.nodes[x.0 as usize];
        if v == TERMINAL || seen.contains(&x) {
            continue;
        }
        seen.push(x);
        if !vars.contains(&v) {
            vars.push(v);
        }
        stack.extend([lo, hi]);
    }
    vars
}

/// `given` as it was: no memory, a new restrict memo per variable.
fn given_reference(b: &mut Bools, mut x: Bool, known: Bool) -> Bool {
    for v in vars_reference(b, x) {
        let atom = b.mk(v, Bool::FALSE, Bool::TRUE);
        let not = b.not(atom);
        if b.implies(known, atom) {
            x = b.restrict(x, v, true, &mut Map::default());
        } else if b.implies(known, not) {
            x = b.restrict(x, v, false, &mut Map::default());
        }
    }
    x
}

/// Functions of `vars` atoms put together at random.
fn graph(b: &mut Bools, vars: u64, made: usize, random: &mut impl FnMut(usize) -> usize) -> Vec<Bool> {
    let mut f: Vec<Bool> = (0..vars).map(|i| b.atom(Atom::Constant(i + 2), i as usize)).collect();
    f.extend([Bool::FALSE, Bool::TRUE]);
    for _ in 0..made {
        let (x, y) = (f[random(f.len())], f[random(f.len())]);
        let next = match random(4) {
            0 => b.and(x, y),
            1 => b.or(x, y),
            2 => b.xor(x, y),
            _ => b.not(x),
        };
        f.push(next);
    }
    f
}

#[test]
fn vars_walk_in_the_order_of_the_contains_walk_across_epoch_wraparound() {
    let mut random = random(0x9E37_79B9_7F4A_7C15);
    let mut b = Bools::new();
    let f = graph(&mut b, 14, 400, &mut random);
    let check = |b: &Bools| {
        for &x in &f {
            assert_eq!(b.vars(x), vars_reference(b, x), "{x:?}");
        }
    };
    check(&b);
    // Through the wrap: each call takes an epoch, so the next `f.len()` calls cross it.
    lock(&b.caches.walk).epoch = u32::MAX - 5;
    check(&b);
    assert!(lock(&b.caches.walk).epoch < 1000, "the epoch wrapped");
    check(&b);
    // More nodes after the walk tables were sized.
    let g = graph(&mut b, 20, 200, &mut random);
    for &x in &g {
        assert_eq!(b.vars(x), vars_reference(&b, x), "{x:?}");
        let mut sorted = vars_reference(&b, x);
        sorted.sort_unstable();
        let atoms: Vec<Atom> = sorted.into_iter().map(|v| b.atoms[v as usize]).collect();
        assert_eq!(b.support(x), atoms);
        assert_eq!(b.support(x), atoms, "kept");
    }
}

#[test]
fn given_remembered_makes_the_nodes_and_tables_of_given_anew() {
    let mut random = random(0xD1B5_4A32_D192_ED03);
    let mut mine = Bools::new();
    let f = graph(&mut mine, 12, 300, &mut random);
    let mut theirs = mine.clone();
    let mut asked = Vec::new();
    for _ in 0..3000 {
        // Repeats among the queries, as one guard per instruction of a block gives.
        let (x, known) = if !asked.is_empty() && random(3) == 0 {
            asked[random(asked.len())]
        } else {
            (f[random(f.len())], f[random(f.len())])
        };
        asked.push((x, known));
        let before = mine.nodes.len();
        let r = mine.given(x, known);
        let expected = given_reference(&mut theirs, x, known);
        assert_eq!(r, expected, "given({x:?}, {known:?})");
        assert_eq!(mine.nodes, theirs.nodes);
        assert_eq!(mine.unique, theirs.unique);
        assert_eq!(mine.memo, theirs.memo);
        let again = mine.nodes.len();
        assert_eq!(mine.given(x, known), r);
        assert_eq!(mine.nodes.len(), again, "a hit makes no node");
        assert!(again >= before);
    }
}

#[test]
fn meet_remembered_answers_as_a_fresh_search_as_nodes_are_added() {
    let mut random = random(0x2545_F491_4F6C_DD1D);
    let mut b = Bools::new();
    let mut f = graph(&mut b, 10, 150, &mut random);
    for round in 0..3 {
        for _ in 0..1500 {
            let all: Vec<(Bool, bool)> = (0..1 + random(4))
                .map(|_| (f[random(f.len())], random(2) == 0))
                .collect();
            let fresh = b.meet_seen(&all, &mut Meets::default());
            assert_eq!(b.meet(&all), fresh, "{all:?} round {round}");
            let mut shuffled = all.clone();
            shuffled.reverse();
            shuffled.push(all[0]);
            assert_eq!(b.meet(&shuffled), fresh, "{all:?} round {round}");
        }
        f.extend(graph(&mut b, 10 + round, 100, &mut random));
    }
}

#[test]
fn support_past_its_cap_of_kept_atoms_answers_as_the_walk_does() {
    let mut random = random(0x94D0_49BB_1331_11EB);
    let mut b = Bools::new();
    let f = graph(&mut b, 16, 300, &mut random);
    let exact = |b: &Bools, x: Bool| -> Vec<Atom> {
        let mut vars = vars_reference(b, x);
        vars.sort_unstable();
        vars.into_iter().map(|v| b.atoms[v as usize]).collect()
    };
    let distinct: std::collections::HashSet<Bool> = f.iter().copied().collect();
    let all: usize = distinct.iter().map(|&x| exact(&b, x).len().max(1)).sum();
    let cap = all / 4;
    assert!(cap > 0);
    for round in 0..2 {
        for &x in &f {
            assert_eq!(b.support_kept(x, cap), exact(&b, x), "{x:?} round {round}");
        }
        let kept = lock(&b.caches.supports);
        assert!(kept.atoms <= cap, "round {round}");
        assert!(kept.by.len() < distinct.len(), "the cap stopped keeping, round {round}");
        assert_eq!(kept.atoms, kept.by.values().map(|a| a.len().max(1)).sum::<usize>());
    }
    for &x in &f {
        assert_eq!(b.support(x), exact(&b, x), "{x:?} at the full cap");
    }
}
