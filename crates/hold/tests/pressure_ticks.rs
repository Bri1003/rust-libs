//! Requirement: a caller that reports ticks and has paused keeps what it
//! holds also with the limit full; as its clock goes on, the block in use
//! finds room. Its own binary: the limit and the ticks are the process's.

use std::hint::black_box;
use std::time::Duration;

use hold::{Hold, advance_ticks, held_large, misses, set_hold_limit};

#[global_allocator]
static ALLOC: Hold = Hold;

const LIMIT: u64 = 8 << 20;

fn take_and_give(size: usize) {
    black_box(Vec::<u8>::with_capacity(size));
}

#[test]
fn a_paused_caller_keeps_what_it_holds() {
    set_hold_limit(LIMIT);
    advance_ticks(1);
    // Every other is freed, so none of their memory is enough for 3 MiB.
    let mut blocks: Vec<Vec<u8>> = (0..32).map(|_| Vec::with_capacity(1 << 20)).collect();
    blocks.iter_mut().step_by(2).for_each(|b| *b = Vec::new());
    let held = held_large();
    assert!(held > LIMIT / 2, "the limit was not filled");

    // The clock goes on, the caller's ticks do not: no room is made, and
    // the block in use is made anew at every turn.
    let before = misses().0;
    for _ in 0..10 {
        take_and_give(3 << 20);
        std::thread::sleep(Duration::from_millis(50));
    }
    assert_eq!(misses().0 - before, 10, "room was made during a pause");
    assert!(held_large() >= held, "given back during a pause");

    for _ in 0..10 {
        advance_ticks(12);
        take_and_give(3 << 20);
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
