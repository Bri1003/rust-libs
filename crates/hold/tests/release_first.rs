//! Requirement: `release` works before the process has held any block: on
//! Linux its barrier must not need one to have been used before.

#[test]
fn release_before_any_block() {
    hold::release();
    assert_eq!(hold::held_large(), 0);
}
