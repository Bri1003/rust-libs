//! The locks of the allocator: they must not allocate, and no wait on them
//! lasts for ever. A thread can be ended where it is (`TerminateThread`, or
//! `ExitProcess` on the other threads) with one taken, and in the child of a
//! `fork` every thread but one is gone. So `lock` gives up after [`STALL`] and
//! its caller does without: a block is left where it is. That is sound also
//! when the holder was only slow.
//!
//! Nor does a waiter queue to be woken: `WaitOnAddress`, and the locks built
//! on it, keep that queue on the waiters' stacks, and the stack of a thread
//! ended by `TerminateThread` is freed with its entry still in it, so the
//! next wake writes into memory that is gone. A waiter here looks again.

use std::cell::UnsafeCell;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{
    AtomicU32,
    Ordering::{Acquire, Relaxed, Release},
};
use std::time::{Duration, Instant};

/// A holding that lasts this long is taken for one that does not end.
/// Far above what a holder takes (a few instructions, unless the machine sets
/// its thread aside), and paid once for each lock left taken.
pub(crate) const STALL: Duration = Duration::from_millis(500);

/// A waiter yields for this long, then sleeps between one look and the next:
/// a holder of a lower priority may need the processor it yields on.
const YIELDS: Duration = Duration::from_millis(20);
const SLEEP: Duration = Duration::from_millis(1);

/// Whether a thread may be gone with a lock taken: always possible on
/// Windows, elsewhere in the child of a `fork`.
fn threads_vanish() -> bool {
    cfg!(any(windows, miri)) || forks::is_child()
}

pub(crate) use forks::watch as watch_forks;

#[cfg(all(unix, not(miri)))]
mod forks {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

    static CHILD: AtomicBool = AtomicBool::new(false);

    extern "C" fn in_child() {
        CHILD.store(true, Relaxed);
    }

    pub(super) fn is_child() -> bool {
        CHILD.load(Relaxed)
    }

    /// From now on the child of a `fork` knows that it is one. Called before
    /// the first lock is taken.
    pub(crate) fn watch() {
        static WATCHED: AtomicBool = AtomicBool::new(false);
        if !WATCHED.load(Relaxed) && !WATCHED.swap(true, Relaxed) {
            // SAFETY: the handler only writes an atomic. If it cannot be
            // registered, a child waits for a lost lock as long as it takes.
            unsafe { libc::pthread_atfork(None, None, Some(in_child)) };
        }
    }
}

#[cfg(not(all(unix, not(miri))))]
mod forks {
    pub(super) fn is_child() -> bool {
        false
    }

    pub(crate) fn watch() {}
}

/// A wait for something another thread is expected to do shortly, bounded by
/// [`STALL`].
pub(crate) struct Wait {
    spins: u32,
    /// Since when it waits, and since when for the same holding.
    began: Option<Instant>,
    since: Option<Instant>,
}

impl Wait {
    pub(crate) const fn new() -> Self {
        Self {
            spins: 0,
            began: None,
            since: None,
        }
    }

    /// Whether the wait is past its spins: longer than a few instructions of
    /// a running thread.
    pub(crate) fn spun(&self) -> bool {
        self.spins >= 100
    }

    /// What is waited for is another's now: the time to [`STALL`] starts
    /// again, the backing off does not.
    fn again(&mut self) {
        self.since = None;
    }

    /// Waits a moment; false once the wait has lasted [`STALL`], never where
    /// no thread is gone with a lock taken.
    #[cold]
    pub(crate) fn pause(&mut self) -> bool {
        if self.spins < 100 {
            self.spins += 1;
            std::hint::spin_loop();
            return true;
        }
        // The clock is looked at only past the spins.
        let now = Instant::now();
        let since = *self.since.get_or_insert(now);
        if now.duration_since(since) >= STALL && threads_vanish() {
            return false;
        }
        if now.duration_since(*self.began.get_or_insert(now)) < YIELDS {
            std::thread::yield_now();
        } else {
            std::thread::sleep(SLEEP);
        }
        true
    }
}

/// The state: two flags, and above them the number of the holding, so a
/// waiter tells one long holding from many short ones.
const HELD: u32 = 1;
/// This holding lasted [`STALL`]: nobody waits for it any more.
const STALLED: u32 = 2;
const FLAGS: u32 = HELD | STALLED;
const NEXT: u32 = FLAGS + 1;

pub(crate) struct Mutex<T> {
    state: AtomicU32,
    value: UnsafeCell<T>,
}

// SAFETY: the value is reached only with the lock held.
unsafe impl<T: Send> Sync for Mutex<T> {}

impl<T> Mutex<T> {
    pub(crate) const fn new(value: T) -> Self {
        Self {
            state: AtomicU32::new(0),
            value: UnsafeCell::new(value),
        }
    }

    /// Takes the lock seen free as `w`.
    #[inline]
    fn take(&self, w: u32) -> Option<MutexGuard<'_, T>> {
        let number = w.wrapping_add(NEXT);
        self.state
            .compare_exchange(w, number | HELD, Acquire, Relaxed)
            .is_ok()
            // Not `then_some`: a guard made and dropped would unlock.
            .then(|| MutexGuard { lock: self, number })
    }

    #[cold]
    fn lock_slow(&self) -> Option<MutexGuard<'_, T>> {
        let mut wait = Wait::new();
        // The holding waited for.
        let mut seen = self.state.load(Relaxed) & !FLAGS;
        loop {
            let w = self.state.load(Relaxed);
            if w & HELD == 0 {
                match self.take(w) {
                    Some(guard) => return Some(guard),
                    None => continue,
                }
            }
            if w & STALLED != 0 {
                return None;
            }
            if w & !FLAGS != seen {
                seen = w & !FLAGS;
                wait.again();
            }
            if !wait.pause()
                && self
                    .state
                    .compare_exchange(w, w | STALLED, Relaxed, Relaxed)
                    .is_ok()
            {
                return None;
            }
        }
    }
}

pub(crate) struct MutexGuard<'a, T> {
    lock: &'a Mutex<T>,
    number: u32,
}

impl<T> Deref for MutexGuard<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        // SAFETY: the guard holds the lock.
        unsafe { &*self.lock.value.get() }
    }
}

impl<T> DerefMut for MutexGuard<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: the guard holds the lock, and is borrowed mutably.
        unsafe { &mut *self.lock.value.get() }
    }
}

impl<T> Drop for MutexGuard<'_, T> {
    #[inline]
    fn drop(&mut self) {
        // Free, whatever a waiter wrote meanwhile about this holding.
        self.lock.state.store(self.number, Release);
    }
}

/// The lock of `m`, `None` if whoever holds it does not let go.
#[inline]
pub(crate) fn lock<T>(m: &Mutex<T>) -> Option<MutexGuard<'_, T>> {
    match try_lock(m) {
        Some(guard) => Some(guard),
        None => m.lock_slow(),
    }
}

/// The lock of `m` if nobody holds it.
#[inline]
pub(crate) fn try_lock<T>(m: &Mutex<T>) -> Option<MutexGuard<'_, T>> {
    let w = m.state.load(Relaxed);
    if w & HELD != 0 {
        return None;
    }
    m.take(w)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(any(windows, miri))]
    fn a_lock_never_given_back_is_not_waited_for_for_ever() {
        static M: Mutex<u32> = Mutex::new(0);
        let held = lock(&M).unwrap();
        let first = Instant::now();
        assert!(lock(&M).is_none());
        assert!(first.elapsed() >= STALL);
        // Known to be stalled: no second wait.
        let second = Instant::now();
        assert!(lock(&M).is_none());
        assert!(second.elapsed() < STALL / 2);
        drop(held);
        // Only slow after all: the lock is as before.
        *lock(&M).unwrap() += 1;
        assert_eq!(*lock(&M).unwrap(), 1);
    }

    #[test]
    fn many_short_holdings_are_all_waited_for() {
        static M: Mutex<u64> = Mutex::new(0);
        let threads: Vec<_> = (0..8)
            .map(|_| {
                std::thread::spawn(|| {
                    for _ in 0..if cfg!(miri) { 20 } else { 20_000 } {
                        *lock(&M).expect("a holding of a few instructions") += 1;
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(*lock(&M).unwrap(), if cfg!(miri) { 160 } else { 160_000 });
    }

    #[test]
    #[cfg(any(windows, miri))]
    fn an_owner_that_never_comes_out_is_not_waited_for_for_ever() {
        use crate::bias::Biased;
        use std::sync::mpsc::channel;

        static B: Biased<u32> = Biased::new(0);
        let (inside, in_it) = channel();
        let (go, gone) = channel::<()>();
        let owner = std::thread::spawn(move || {
            // SAFETY: the one owner.
            unsafe {
                B.own(|_| {
                    inside.send(()).unwrap();
                    gone.recv().unwrap();
                })
            }
        });
        in_it.recv().unwrap();
        let first = Instant::now();
        assert!(B.remote(|v| *v).is_none());
        assert!(first.elapsed() >= STALL);
        // Known to be stuck: no second wait.
        let second = Instant::now();
        assert!(B.remote(|v| *v).is_none());
        assert!(second.elapsed() < STALL / 2);
        go.send(()).unwrap();
        owner.join().unwrap();
        assert_eq!(B.remote(|v| *v), Some(0));
    }
}
