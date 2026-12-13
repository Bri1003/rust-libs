//! The time of a `fork`, whose child has one thread: what the others had taken
//! would stay taken in it. And they run on while macOS copies the memory, so
//! that some of it is older than the rest: a list with a block in it whose
//! memory is no more. So the thread that forks first takes every lock, as the
//! allocators of the systems do, and lets go of them after, on both sides.
//!
//! What goes without a lock needs none here. The word of a page, the links of
//! its blocks and the bits of its segment are in one mapping, which is copied
//! at once; those above them, of the segments that have something, may be old,
//! and are only hints; and the rest is a thread's own, which is gone.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use crate::{decay, large, segment};

/// From now on a fork is waited for. Called at the first block of each thread,
/// of which the program's first comes, as a rule, before anything else it gives
/// to `pthread_atfork`. Of that the first given is the last to run before a
/// fork and the first after it: the others find hold open, and may allocate.
///
/// What is left out is a fork while the first block is being taken and another
/// thread is taking its own. The runtime of a Rust program takes one before
/// there are threads.
pub(crate) fn watch() {
    static WATCHED: AtomicBool = AtomicBool::new(false);
    if !WATCHED.swap(true, Relaxed) {
        decay::start_clock();
        // SAFETY: the three are functions for it. If they cannot be
        // registered, the child may wait for ever for a lock that was taken.
        unsafe { libc::pthread_atfork(Some(before), Some(after), Some(in_child)) };
    }
}

extern "C" fn before() {
    large::shut();
    segment::GROWING.shut();
}

extern "C" fn after() {
    // SAFETY: taken by this thread, in `before`.
    unsafe {
        segment::GROWING.open();
        large::open();
    }
}

extern "C" fn in_child() {
    decay::forget_turn();
    large::forget_owners();
    after();
}
