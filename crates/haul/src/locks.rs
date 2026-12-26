//! Locks that go on after a thread broke with one of them: what is inside is
//! told to be over by whoever broke, and to break too would help nobody.

use std::sync::PoisonError;
#[cfg(any(test, not(windows)))]
use std::time::Duration;

use crate::sync::{Condvar, Mutex, MutexGuard};

pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

pub(crate) fn wait<'a, T>(ready: &Condvar, guard: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
    ready.wait(guard).unwrap_or_else(PoisonError::into_inner)
}

/// The same, for no longer than `most`.
#[cfg(any(test, not(windows)))]
pub(crate) fn wait_for<'a, T>(
    ready: &Condvar,
    guard: MutexGuard<'a, T>,
    most: Duration,
) -> MutexGuard<'a, T> {
    let waited = ready.wait_timeout(guard, most);
    waited.unwrap_or_else(PoisonError::into_inner).0
}
