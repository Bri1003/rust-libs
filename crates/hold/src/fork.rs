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

use crate::{decay, large, segment};

/// Run before `main`, or when the library is loaded: before there is a fork to
/// miss, and before whatever else the program gives to `pthread_atfork`. Of that
/// the first given is the last to run before a fork and the first after it,
/// so the others find hold open.
#[used]
// SAFETY: the section is of pointers to functions such as this one.
#[cfg_attr(
    target_vendor = "apple",
    unsafe(link_section = "__DATA,__mod_init_func,mod_init_funcs")
)]
#[cfg_attr(not(target_vendor = "apple"), unsafe(link_section = ".init_array"))]
static WATCH: extern "C" fn() = {
    extern "C" fn watch() {
        decay::start_clock();
        // SAFETY: the three are functions for it. If they cannot be
        // registered, the child may wait for ever for a lock that was taken.
        unsafe { libc::pthread_atfork(Some(before), Some(after), Some(in_child)) };
    }
    watch
};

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
