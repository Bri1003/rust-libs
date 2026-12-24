//! The locks of the parts that `tests/loom.rs` checks in every order: it
//! compiles them against loom's.

pub(crate) use std::sync::atomic::{AtomicUsize, Ordering};
pub(crate) use std::sync::{Arc, Condvar, Mutex, MutexGuard};

#[cfg(any(test, not(windows)))]
pub(crate) use std::{
    sync::RwLock,
    thread::{Builder, JoinHandle},
};
