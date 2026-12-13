//! The two halves of an asymmetric barrier: [`light`] costs nothing, and
//! [`heavy`] stands for both, on every processor the process runs on. Where
//! it is not [`available`] nobody may count on it.

use std::sync::atomic::{Ordering::SeqCst, compiler_fence, fence};

pub(crate) use imp::{available, heavy};

#[inline]
pub(crate) fn light() {
    // Miri has no barrier of the whole process: a full one on both sides.
    if cfg!(miri) {
        fence(SeqCst);
    } else {
        compiler_fence(SeqCst);
    }
}

#[cfg(all(windows, not(miri)))]
mod imp {
    pub(crate) fn available() -> bool {
        true
    }

    pub(crate) fn heavy() {
        // SAFETY: no arguments; it only interrupts the process's processors.
        unsafe { windows_sys::Win32::System::Threading::FlushProcessWriteBuffers() };
    }
}

#[cfg(all(any(target_os = "linux", target_os = "android"), not(miri)))]
mod imp {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

    pub(crate) fn available() -> bool {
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
    fn register() -> bool {
        const REGISTER_PRIVATE_EXPEDITED: libc::c_int = 1 << 4;
        // SAFETY: it changes nothing but what the kernel notes of the process.
        unsafe { libc::syscall(libc::SYS_membarrier, REGISTER_PRIVATE_EXPEDITED, 0) == 0 }
    }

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
}

#[cfg(miri)]
mod imp {
    pub(crate) fn available() -> bool {
        true
    }

    pub(crate) fn heavy() {
        super::light();
    }
}

// No such barrier: the owners always take the mutex.
#[cfg(not(any(windows, target_os = "linux", target_os = "android", miri)))]
mod imp {
    pub(crate) fn available() -> bool {
        false
    }

    pub(crate) fn heavy() {}
}
