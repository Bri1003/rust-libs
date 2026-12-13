//! Blocks past [`MAX`](crate::MAX), or aligned past what the others are: made
//! for each take and given back at each free.

use crate::os;

/// Addresses cost nothing: a block takes them up to the next power of two, so
/// one that grows moves once per doubling. Elsewhere they may be limited
/// (`RLIMIT_AS`) or counted as memory (strict overcommit), and Linux moves a
/// block without copying it.
const ROOMY: bool = cfg!(all(
    any(windows, target_vendor = "apple"),
    target_pointer_width = "64"
));

/// The addresses of a block of `size` bytes.
const fn reserved(size: usize) -> usize {
    let size = size.next_multiple_of(os::GRAIN);
    match size.checked_next_power_of_two() {
        Some(room) if ROOMY => room,
        _ => size,
    }
}

/// A block of `size` bytes aligned to `align`, zeroed; null if the system has
/// no memory.
#[cold]
pub(crate) fn alloc(size: usize, align: usize) -> *mut u8 {
    let new = || {
        let at = os::reserve(reserved(size), align);
        // SAFETY: the reservation just made.
        unsafe {
            if !at.is_null() && !os::commit(at, size) {
                os::release(at, reserved(size), align);
                return std::ptr::null_mut();
            }
        }
        at
    };
    let at = new();
    if !at.is_null() {
        return at;
    }
    // Out of memory: what hold keeps free may be what is missing.
    crate::decay::relieve();
    new()
}

/// Gives back the block at `at`.
///
/// # Safety
/// It came from [`alloc`] with these numbers (or got its size by [`resize`])
/// and nothing uses it any more.
#[cold]
pub(crate) unsafe fn free(at: *mut u8, size: usize, align: usize) {
    // SAFETY: by the caller.
    unsafe { os::release(at, reserved(size), align) };
}

/// Makes the block at `at`, of `old` bytes, one of `new`, without copying it,
/// and says where it is now; null, and nothing has changed, if that cannot be.
///
/// # Safety
/// As [`free`], but the block is the caller's and stays so.
#[cold]
pub(crate) unsafe fn resize(at: *mut u8, old: usize, new: usize, align: usize) -> *mut u8 {
    if reserved(old) != reserved(new) {
        #[cfg(all(target_os = "linux", not(miri)))]
        if align <= os::PAGE {
            // SAFETY: by the caller.
            return unsafe { os::remap(at, reserved(old), reserved(new)) };
        }
        let _ = align;
        return std::ptr::null_mut();
    }
    if new > old {
        // SAFETY: inside the reservation.
        let made = unsafe { os::commit(at, new) };
        return if made { at } else { std::ptr::null_mut() };
    }
    let (from, to) = (
        new.next_multiple_of(os::GRAIN),
        old.next_multiple_of(os::GRAIN),
    );
    if from < to {
        // SAFETY: whole grains past the block's new end, in its reservation.
        unsafe { os::decommit(at.add(from), to - from) };
    }
    at
}
