//! The two halves of an asymmetric barrier: [`light`] costs nothing, and
//! [`heavy`] stands for both, on every processor the process runs on.

#[cfg(not(miri))]
use std::sync::atomic::{Ordering::SeqCst, compiler_fence};

#[cfg(not(miri))]
#[inline]
pub(crate) fn light() {
    compiler_fence(SeqCst);
}

#[cfg(all(windows, not(miri)))]
pub(crate) fn available() -> bool {
    true
}

#[cfg(all(windows, not(miri)))]
pub(crate) fn heavy() {
    // SAFETY: no arguments; it only interrupts the process's processors.
    unsafe { windows_sys::Win32::System::Threading::FlushProcessWriteBuffers() };
}

#[cfg(all(any(target_os = "linux", target_os = "android"), not(miri)))]
pub(crate) fn available() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Relaxed) {
        0 => {
            let ok = register();
            STATE.store(if ok { 1 } else { 2 }, Relaxed);
            ok
        }
        state => state == 1,
    }
}

/// Registers the process for the expedited barrier.
#[cfg(all(any(target_os = "linux", target_os = "android"), not(miri)))]
fn register() -> bool {
    const REGISTER_PRIVATE_EXPEDITED: libc::c_int = 1 << 4;
    // SAFETY: it changes nothing but what the kernel notes of the process.
    unsafe { libc::syscall(libc::SYS_membarrier, REGISTER_PRIVATE_EXPEDITED, 0) == 0 }
}

#[cfg(all(any(target_os = "linux", target_os = "android"), not(miri)))]
pub(crate) fn heavy() {
    const PRIVATE_EXPEDITED: libc::c_int = 1 << 3;
    // Registers first: this may be the process's first use. With no
    // barrier every owner takes the mutex, and nobody needs one.
    if !available() {
        return;
    }
    // SAFETY: a barrier on the process's threads, registered before any
    // owner went without the mutex (`available`).
    let done = || unsafe { libc::syscall(libc::SYS_membarrier, PRIVATE_EXPEDITED, 0) == 0 };
    // The child of a `fork` may have to register again. Without the
    // barrier the owner may be in unseen: nothing is safe.
    if !(done() || register() && done()) {
        std::process::abort();
    }
}

// No such barrier: the owners always take the mutex.
#[cfg(not(any(windows, target_os = "linux", target_os = "android", miri)))]
pub(crate) fn available() -> bool {
    false
}

#[cfg(not(any(windows, target_os = "linux", target_os = "android", miri)))]
pub(crate) fn heavy() {}

// Miri has no process-wide barrier: a full fence on both sides.
#[cfg(miri)]
pub(crate) fn light() {
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
}

#[cfg(miri)]
pub(crate) fn heavy() {
    light();
}

#[cfg(miri)]
pub(crate) fn available() -> bool {
    true
}
