//! The atomics of the parts that `tests/loom.rs` checks in every order: it
//! compiles them against loom's.

pub(crate) use std::sync::atomic::{AtomicBool, AtomicU64, Ordering, fence};

/// A static on a cache line of its own: one that every thread reads all the
/// time, which no other static's writes should take away, or one they all
/// write.
#[repr(align(64))]
pub(crate) struct Padded<T>(pub(crate) T);
