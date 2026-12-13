//! Requirement: with the limit full of blocks nobody takes any more, a block
//! that is taken and given back again and again comes to be held in their
//! place, instead of being made anew at every turn until the decay. Its own
//! binary: the limit is the process's.

use std::hint::black_box;
use std::time::Duration;

use hold::{Hold, held_large, misses, set_hold_limit};

#[global_allocator]
static ALLOC: Hold = Hold;

const LIMIT: u64 = 8 << 20;

fn take_and_give(size: usize) {
    black_box(Vec::<u8>::with_capacity(size));
}

#[test]
fn a_full_limit_makes_room_for_the_block_in_use() {
    set_hold_limit(LIMIT);
    // Every other of these is freed and never taken again: they fill the limit,
    // a piece here and one there, too short for what comes next.
    let mut blocks: Vec<Vec<u8>> = (0..32).map(|_| Vec::with_capacity(1 << 20)).collect();
    blocks.iter_mut().step_by(2).for_each(|b| *b = Vec::new());
    let held = held_large();
    assert!(held > LIMIT / 2, "the limit was not filled");

    // A block over the limit can never be held whole: the others stay.
    for _ in 0..3 {
        take_and_give(16 << 20);
        std::thread::sleep(Duration::from_millis(150));
    }
    assert!(
        held_large() >= held,
        "given back for a block that cannot fit"
    );

    // A block of another class, in use: for a while it finds no room.
    for _ in 0..10 {
        take_and_give(3 << 20);
        std::thread::sleep(Duration::from_millis(50));
    }
    let made = misses().0;
    for _ in 0..100 {
        take_and_give(3 << 20);
    }
    assert_eq!(misses().0, made, "the block in use was made anew");
    assert!(
        held_large() <= LIMIT,
        "{} held past the limit",
        held_large()
    );
}
