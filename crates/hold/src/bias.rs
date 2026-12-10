//! A lock biased to one thread: its owner pays no locked instruction, the
//! others pay for both with a barrier over the whole process.
//!
//! The owner says it is in (`busy`) and then looks whether it must share
//! (`shared`); another thread says it wants to share and then looks whether
//! the owner is in. Each writes before it reads the other's word, which
//! needs a full barrier on both sides: the process-wide one of the other
//! thread stands for both, so the owner's costs nothing.

use std::cell::UnsafeCell;
use std::sync::atomic::{
    AtomicBool, AtomicU32,
    Ordering::{Acquire, Relaxed, Release},
};

use crate::lock::{Mutex, lock, try_lock};

/// Turns the owner takes the mutex before it goes without it again, if no
/// other thread has come in the meantime.
const REBIAS_AFTER: u32 = 1024;

pub(crate) struct Biased<T> {
    /// Another thread has been in: the owner takes the mutex too.
    shared: AtomicBool,
    /// The owner is in without the mutex.
    busy: AtomicBool,
    /// The owner's turns under the mutex since another thread was in.
    turns: AtomicU32,
    mutex: Mutex<()>,
    value: UnsafeCell<T>,
}

// SAFETY: the value is reached by one thread at a time (see `own` and
// `remote`).
unsafe impl<T: Send> Sync for Biased<T> {}

impl<T> Biased<T> {
    pub(crate) const fn new(value: T) -> Self {
        Self {
            shared: AtomicBool::new(false),
            busy: AtomicBool::new(false),
            turns: AtomicU32::new(0),
            mutex: Mutex::new(()),
            value: UnsafeCell::new(value),
        }
    }

    /// `f` on the value, by the owner.
    ///
    /// # Safety
    /// The calling thread is the only owner now, and `f` does not come back
    /// to this lock.
    #[inline]
    pub(crate) unsafe fn own<R>(&self, f: impl FnOnce(&mut T) -> R) -> R {
        self.busy.store(true, Relaxed);
        barrier::light();
        if !self.shared.load(Acquire) {
            // SAFETY: whoever else wants in waits for `busy` to fall.
            let out = f(unsafe { &mut *self.value.get() });
            self.busy.store(false, Release);
            return out;
        }
        self.busy.store(false, Release);
        let _held = lock(&self.mutex);
        // SAFETY: the mutex is held, and the owner is here.
        let out = f(unsafe { &mut *self.value.get() });
        // Nobody else for a while: the owner is alone again. Whoever comes
        // next takes the mutex first, and so sees it.
        let turns = self.turns.load(Relaxed) + 1;
        self.turns.store(turns, Relaxed);
        if turns >= REBIAS_AFTER && barrier::available() {
            self.shared.store(false, Relaxed);
        }
        out
    }

    /// A new owner, before its first [`Biased::own`]: alone, whoever came
    /// into the one before it, unless there is no barrier.
    pub(crate) fn adopt(&self) {
        let _held = lock(&self.mutex);
        self.shared.store(!barrier::available(), Relaxed);
    }

    /// The mutex held: from now on the owner takes it too.
    fn share(&self) {
        self.turns.store(0, Relaxed);
        if !self.shared.load(Relaxed) {
            self.shared.store(true, Relaxed);
            barrier::heavy();
        }
    }

    /// `f` on the value, by any thread, waiting for it.
    pub(crate) fn remote<R>(&self, f: impl FnOnce(&mut T) -> R) -> R {
        let _held = lock(&self.mutex);
        self.share();
        let mut spins = 0u32;
        while self.busy.load(Acquire) {
            spins += 1;
            if spins < 100 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
        // SAFETY: the mutex is held and the owner is not in without it.
        f(unsafe { &mut *self.value.get() })
    }

    /// [`Biased::remote`] if nobody is in now.
    pub(crate) fn try_remote<R>(&self, f: impl FnOnce(&mut T) -> R) -> Option<R> {
        let _held = try_lock(&self.mutex)?;
        self.share();
        // SAFETY: as in `remote`.
        (!self.busy.load(Acquire)).then(|| f(unsafe { &mut *self.value.get() }))
    }
}

/// The two halves of the asymmetric barrier.
mod barrier {
    #[cfg(not(miri))]
    use std::sync::atomic::{Ordering::SeqCst, compiler_fence};

    #[cfg(not(miri))]
    #[inline]
    pub(super) fn light() {
        compiler_fence(SeqCst);
    }

    #[cfg(all(windows, not(miri)))]
    pub(super) fn available() -> bool {
        true
    }

    #[cfg(all(windows, not(miri)))]
    pub(super) fn heavy() {
        // SAFETY: no arguments; it only interrupts the process's processors.
        unsafe { windows_sys::Win32::System::Threading::FlushProcessWriteBuffers() };
    }

    #[cfg(all(any(target_os = "linux", target_os = "android"), not(miri)))]
    pub(super) fn available() -> bool {
        use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
        const REGISTER_PRIVATE_EXPEDITED: libc::c_int = 1 << 4;
        static STATE: AtomicU8 = AtomicU8::new(0);
        match STATE.load(Relaxed) {
            0 => {
                // SAFETY: registers the process for the expedited barrier.
                let ok =
                    unsafe { libc::syscall(libc::SYS_membarrier, REGISTER_PRIVATE_EXPEDITED, 0) }
                        == 0;
                STATE.store(if ok { 1 } else { 2 }, Relaxed);
                ok
            }
            state => state == 1,
        }
    }

    #[cfg(all(any(target_os = "linux", target_os = "android"), not(miri)))]
    pub(super) fn heavy() {
        const PRIVATE_EXPEDITED: libc::c_int = 1 << 3;
        // Registers first: this may be the process's first use. With no
        // barrier every owner takes the mutex, and nobody needs one.
        if !available() {
            return;
        }
        // SAFETY: a barrier on the process's threads, registered before any
        // owner went without the mutex (`available`).
        let failed = unsafe { libc::syscall(libc::SYS_membarrier, PRIVATE_EXPEDITED, 0) };
        // Without the barrier the owner may be in unseen: nothing is safe.
        if failed != 0 {
            std::process::abort();
        }
    }

    // No such barrier: the owners always take the mutex.
    #[cfg(not(any(windows, target_os = "linux", target_os = "android", miri)))]
    pub(super) fn available() -> bool {
        false
    }

    #[cfg(not(any(windows, target_os = "linux", target_os = "android", miri)))]
    pub(super) fn heavy() {}

    // Miri has no process-wide barrier: a full fence on both sides.
    #[cfg(miri)]
    pub(super) fn light() {
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    }

    #[cfg(miri)]
    pub(super) fn heavy() {
        light();
    }

    #[cfg(miri)]
    pub(super) fn available() -> bool {
        true
    }
}
