//! The locks of the allocator: they must not allocate.

#[cfg(not(target_vendor = "apple"))]
mod imp {
    use std::sync::{PoisonError, TryLockError};

    pub(crate) use std::sync::{Mutex, MutexGuard};

    #[inline]
    pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
        m.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The lock of `m` if nobody holds it.
    #[inline]
    pub(crate) fn try_lock<T>(m: &Mutex<T>) -> Option<MutexGuard<'_, T>> {
        match m.try_lock() {
            Ok(guard) => Some(guard),
            Err(TryLockError::Poisoned(p)) => Some(p.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        }
    }
}

// On the targets of Apple `std::sync::Mutex` boxes a pthread mutex through
// the global allocator at its first lock: inside the allocator that would
// recurse. This one holds the pthread mutex in place.
#[cfg(target_vendor = "apple")]
mod imp {
    use std::cell::UnsafeCell;
    use std::ops::{Deref, DerefMut};

    /// A mutex for statics: it must not move once locked.
    pub(crate) struct Mutex<T> {
        raw: UnsafeCell<libc::pthread_mutex_t>,
        value: UnsafeCell<T>,
    }

    // SAFETY: the value is reached only with the lock held.
    unsafe impl<T: Send> Sync for Mutex<T> {}

    impl<T> Mutex<T> {
        pub(crate) const fn new(value: T) -> Self {
            Self {
                raw: UnsafeCell::new(libc::PTHREAD_MUTEX_INITIALIZER),
                value: UnsafeCell::new(value),
            }
        }
    }

    pub(crate) struct MutexGuard<'a, T>(&'a Mutex<T>);

    impl<T> Deref for MutexGuard<'_, T> {
        type Target = T;

        fn deref(&self) -> &T {
            // SAFETY: the guard holds the lock.
            unsafe { &*self.0.value.get() }
        }
    }

    impl<T> DerefMut for MutexGuard<'_, T> {
        fn deref_mut(&mut self) -> &mut T {
            // SAFETY: the guard holds the lock, and is borrowed mutably.
            unsafe { &mut *self.0.value.get() }
        }
    }

    impl<T> Drop for MutexGuard<'_, T> {
        fn drop(&mut self) {
            // SAFETY: locked by this thread when the guard was made.
            unsafe { libc::pthread_mutex_unlock(self.0.raw.get()) };
        }
    }

    #[inline]
    pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
        // SAFETY: a mutex initialised statically, in a static.
        let failed = unsafe { libc::pthread_mutex_lock(m.raw.get()) };
        assert_eq!(failed, 0, "a lock of hold failed");
        MutexGuard(m)
    }

    #[inline]
    pub(crate) fn try_lock<T>(m: &Mutex<T>) -> Option<MutexGuard<'_, T>> {
        // SAFETY: as in `lock`.
        (unsafe { libc::pthread_mutex_trylock(m.raw.get()) } == 0).then(|| MutexGuard(m))
    }
}

pub(crate) use imp::{Mutex, lock, try_lock};
