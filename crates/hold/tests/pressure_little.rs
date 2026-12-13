//! Requirement: a block that does not fit makes only a share of the unused
//! ones give back (an eighth of the limit, or its own size if larger), so two
//! phases of a program that take turns do not empty each other. Its own
//! binary: the limit is the process's.

use std::hint::black_box;
use std::time::Duration;

use hold::{Hold, held_large, set_hold_limit};

#[global_allocator]
static ALLOC: Hold = Hold;

const LIMIT: u64 = 32 << 20;

#[test]
fn one_block_does_not_empty_the_lists() {
    set_hold_limit(LIMIT);
    // The other phase: its blocks fill the limit and wait.
    // Between others that stay, so none of their memory is enough for 2 MiB.
    let mut blocks: Vec<Vec<u8>> = (0..128).map(|_| Vec::with_capacity(1 << 20)).collect();
    blocks.iter_mut().step_by(2).for_each(|b| *b = Vec::new());
    let held = held_large();
    assert!(held > LIMIT * 3 / 4, "the limit was not filled: {held}");

    // One block that does not fit, given back twice a while apart.
    for _ in 0..2 {
        black_box(Vec::<u8>::with_capacity(2 << 20));
        std::thread::sleep(Duration::from_millis(150));
    }
    black_box(Vec::<u8>::with_capacity(2 << 20));

    let left = held_large();
    assert!(
        left >= held - LIMIT / 4,
        "{held} held, {left} left after one block of 2 MiB"
    );
}
