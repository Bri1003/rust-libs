//! A lock biased to one thread: its owner pays no locked instruction, the
//! others pay for both with a barrier over the whole process.
//!
//! The owner says it is in (`busy`) and then looks whether it must share
//! (`shared`); another thread says it wants to share and then looks whether
//! the owner is in. Each writes before it reads the other's word, which
//! needs a full barrier on both sides: the process-wide one of the other
//! thread stands for both, so the owner's costs nothing.

use std::cell::UnsafeCell;
use std::ops::DerefMut;

use crate::barrier;
use crate::lock::{Mutex, Wait, lock, try_lock};
use crate::sync::{
    AtomicBool,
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
    mutex: Mutex<Seen>,
    value: UnsafeCell<T>,
}

/// What those who take the mutex have seen of each other.
struct Seen {
    /// The owner's turns under the mutex since another thread was in.
    turns: u32,
    /// The owner stayed in past a whole wait: from then on it is waited for
    /// only a few spins, until it is seen out.
    stuck: bool,
}

// SAFETY: the value is reached by one thread at a time (see `own` and
// `remote`).
unsafe impl<T: Send> Sync for Biased<T> {}

impl<T> Biased<T> {
    pub(crate) const fn new(value: T) -> Self {
        Self {
            shared: AtomicBool::new(false),
            busy: AtomicBool::new(false),
            mutex: Mutex::new(Seen {
                turns: 0,
                stuck: false,
            }),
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
        let mut seen = lock(&self.mutex)?;
        // SAFETY: the mutex is held, and the owner is here.
        let out = f(unsafe { &mut *self.value.get() });
        // Nobody else for a while: the owner is alone again. Whoever comes
        // next takes the mutex first, and so sees it.
        seen.turns += 1;
        if seen.turns >= REBIAS_AFTER && barrier::available() {
            self.shared.store(false, Relaxed);
        }
        Some(out)
    }

    /// A new owner, before its first [`Biased::own`]: alone, whoever came
    /// into the one before it, unless there is no barrier. False if the
    /// mutex is not given back: this thread cannot be the owner.
    pub(crate) fn adopt(&self) -> bool {
        let Some(mut seen) = lock(&self.mutex) else {
            return false;
        };
        seen.stuck = false;
        self.shared.store(!barrier::available(), Relaxed);
        true
    }

    /// From now on the owner takes the mutex too.
    fn share(&self, seen: &mut Seen) {
        seen.turns = 0;
        if !self.shared.load(Relaxed) {
            self.shared.store(true, Relaxed);
            barrier::heavy();
        }
    }

    /// The mutex, with the owner out; `None` if whoever is in does not come
    /// out.
    fn enter(&self) -> Option<impl DerefMut<Target = Seen>> {
        let mut seen = lock(&self.mutex)?;
        self.share(&mut seen);
        let mut wait = Wait::new();
        while self.busy.load(Acquire) {
            if (wait.spun() && seen.stuck) || !wait.pause() {
                seen.stuck = true;
                return None;
            }
        }
        seen.stuck = false;
        Some(seen)
    }

    /// `f` on the value, by any thread, waiting for it; `None` if whoever
    /// is in does not come out.
    pub(crate) fn remote<R>(&self, f: impl FnOnce(&mut T) -> R) -> Option<R> {
        let _seen = self.enter()?;
        // SAFETY: the mutex is held and the owner is not in without it.
        Some(f(unsafe { &mut *self.value.get() }))
    }

    /// [`Biased::remote`] if nobody is in now.
    pub(crate) fn try_remote<R>(&self, f: impl FnOnce(&mut T) -> R) -> Option<R> {
        let mut seen = try_lock(&self.mutex)?;
        self.share(&mut seen);
        // SAFETY: as in `remote`.
        (!self.busy.load(Acquire)).then(|| f(unsafe { &mut *self.value.get() }))
    }
}

/// For the time of a `fork`.
#[cfg(all(unix, not(miri)))]
impl<T> Biased<T> {
    /// Waits for whoever is in and keeps everybody out, until
    /// [`Biased::open`].
    pub(crate) fn shut(&self) {
        std::mem::forget(self.enter());
    }

    /// The owner, gone, may have been looking whether it could go in.
    pub(crate) fn forget_owner(&self) {
        self.busy.store(false, Relaxed);
    }

    /// Lets the others in again.
    ///
    /// # Safety
    /// As [`Mutex::open`], after [`Biased::shut`].
    pub(crate) unsafe fn open(&self) {
        // SAFETY: by the caller.
        unsafe { self.mutex.open() };
    }
}
