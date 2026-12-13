//! The atomics of the parts that `tests/loom.rs` checks in every order: it
//! compiles them against loom's.

pub(crate) use std::sync::atomic::{AtomicU64, Ordering};
