//! The end of a process that ends its threads where they are.

use std::alloc::Layout;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// Set by [`process_exiting`]; never cleared.
static EXITING: AtomicBool = AtomicBool::new(false);

/// Says that the process is ending and that other threads of it are about to
/// be ended where they are (`TerminateThread`). The call is not owed: no wait
/// of hold lasts for ever, so a lock left taken by an ended thread costs half a
/// second once. It avoids that: from this call on hold waits for nothing, a
/// free is ignored, a new block comes from new pages of the system (small ones
/// share them), and nothing is given back or decayed. There is no way back.
/// Call it before the first thread is ended, from the thread that goes on.
pub fn process_exiting() {
    EXITING.store(true, Relaxed);
}

/// Whether [`process_exiting`] was called.
#[inline(always)]
pub(crate) fn exiting() -> bool {
    EXITING.load(Relaxed)
}

/// A block for a process that is ending, zeroed and never given back.
#[cold]
#[inline(never)]
pub(crate) fn block(layout: Layout) -> *mut u8 {
    use crate::os::{self, GRAIN};
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering::{Acquire, Release};
    // The first free byte of the pages small blocks share; at a multiple of
    // `GRAIN` there are none left (as at the start).
    static NEXT: AtomicUsize = AtomicUsize::new(0);

    let pages = |bytes: usize, align| {
        let at = os::reserve(bytes, align);
        // SAFETY: the reservation just made.
        if at.is_null() || !unsafe { os::commit(at, bytes) } {
            return std::ptr::null_mut();
        }
        at
    };
    let (size, align) = (layout.size(), layout.align());
    if size.saturating_add(align) > GRAIN / 4 {
        return pages(size, align);
    }
    let mut at = NEXT.load(Acquire);
    loop {
        let end = at.next_multiple_of(GRAIN);
        let block = at.next_multiple_of(align);
        if at != end && block + size <= end {
            match NEXT.compare_exchange(at, block + size, Release, Acquire) {
                Ok(_) => return block as *mut u8,
                Err(now) => at = now,
            }
            continue;
        }
        let new = pages(GRAIN, GRAIN);
        if new.is_null() {
            return new;
        }
        match NEXT.compare_exchange(at, new.expose_provenance() + size, Release, Acquire) {
            Ok(_) => return new,
            Err(now) => {
                // SAFETY: just made, and nobody's.
                unsafe { os::release(new, GRAIN, GRAIN) };
                at = now;
            }
        }
    }
}
