//! A lock biased to one thread: its owner pays no locked instruction, the
//! others pay for both with a barrier over the whole process.
//!
//! The owner says it is in (`busy`) and then looks whether it must share
//! (`shared`); another thread says it wants to share and then looks whether
//! the owner is in. Each writes before it reads the other's word, which
//! needs a full barrier on both sides: the process-wide one of the other
//! thread stands for both, so the owner's costs nothing.

use std::cell::UnsafeCell;

use crate::barrier;
use crate::lock::{Mutex, Wait, lock, try_lock};
use crate::sync::{
    AtomicBool, AtomicU32,
    Ordering::{Acquire, Relaxed, Release},
};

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
    /// The owner stayed in past a whole wait: from then on it is waited for
    /// only a few spins, until it is seen out.
    stuck: AtomicBool,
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
            stuck: AtomicBool::new(false),
            value: UnsafeCell::new(value),
        }
    }

    /// `f` on the value, by the owner; `None`, `f` not run, if another
    /// thread has the mutex and does not let go.
    ///
    /// # Safety
    /// The calling thread is the only owner now, and `f` does not come back
    /// to this lock.
    #[inline]
    pub(crate) unsafe fn own<R>(&self, f: impl FnOnce(&mut T) -> R) -> Option<R> {
        self.busy.store(true, Relaxed);
        barrier::light();
        if !self.shared.load(Acquire) {
            // SAFETY: whoever else wants in waits for `busy` to fall.
            let out = f(unsafe { &mut *self.value.get() });
            self.busy.store(false, Release);
            return Some(out);
        }
        self.busy.store(false, Release);
        let _held = lock(&self.mutex)?;
        // SAFETY: the mutex is held, and the owner is here.
        let out = f(unsafe { &mut *self.value.get() });
        // Nobody else for a while: the owner is alone again. Whoever comes
        // next takes the mutex first, and so sees it.
        let turns = self.turns.load(Relaxed) + 1;
        self.turns.store(turns, Relaxed);
        if turns >= REBIAS_AFTER && barrier::available() {
            self.shared.store(false, Relaxed);
        }
        Some(out)
    }

    /// A new owner, before its first [`Biased::own`]: alone, whoever came
    /// into the one before it, unless there is no barrier. False if the
    /// mutex is not given back: this thread cannot be the owner.
    pub(crate) fn adopt(&self) -> bool {
        let Some(_held) = lock(&self.mutex) else {
            return false;
        };
        self.stuck.store(false, Relaxed);
        self.shared.store(!barrier::available(), Relaxed);
        true
    }

    /// The mutex held: from now on the owner takes it too.
    fn share(&self) {
        self.turns.store(0, Relaxed);
        if !self.shared.load(Relaxed) {
            self.shared.store(true, Relaxed);
            barrier::heavy();
        }
    }

    /// `f` on the value, by any thread, waiting for it; `None` if whoever
    /// is in does not come out.
    pub(crate) fn remote<R>(&self, f: impl FnOnce(&mut T) -> R) -> Option<R> {
        let _held = lock(&self.mutex)?;
        self.share();
        let mut wait = Wait::new();
        while self.busy.load(Acquire) {
            if (wait.spun() && self.stuck.load(Relaxed)) || !wait.pause() {
                self.stuck.store(true, Relaxed);
                return None;
            }
        }
        self.stuck.store(false, Relaxed);
        // SAFETY: the mutex is held and the owner is not in without it.
        Some(f(unsafe { &mut *self.value.get() }))
    }

    /// [`Biased::remote`] if nobody is in now.
    pub(crate) fn try_remote<R>(&self, f: impl FnOnce(&mut T) -> R) -> Option<R> {
        let _held = try_lock(&self.mutex)?;
        self.share();
        // SAFETY: as in `remote`.
        (!self.busy.load(Acquire)).then(|| f(unsafe { &mut *self.value.get() }))
    }
}
