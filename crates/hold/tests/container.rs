//! Requirement: in a container hold keeps free a share of what the container
//! may have, not of what the machine has. CI runs the test in one and says in
//! `HOLD_MEMORY` how many bytes it gave it; elsewhere there is nothing to try.

use hold::{HOLD_FLOOR, HOLD_LIMIT, HOLD_SHARE, Hold, hold_limit};

#[global_allocator]
static ALLOC: Hold = Hold;

#[test]
fn the_limit_follows_the_container() {
    let Ok(memory) = std::env::var("HOLD_MEMORY") else {
        return;
    };
    let share = memory.parse::<u64>().unwrap() / HOLD_SHARE;
    assert!(
        (HOLD_FLOOR..HOLD_LIMIT).contains(&share),
        "it shows nothing"
    );
    assert_eq!(hold_limit(), share);
}
