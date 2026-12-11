//! A global allocator that keeps the large blocks it frees and makes the
//! small ones in pages of its own.
//!
//! [`Hold`] serves a block from a page (4 KiB) to 256 MiB, aligned up to
//! 64, from free lists per size class: a per-thread cache first, then 16
//! shared shards, and only then the system, so the pages of a block freed
//! and taken again are not given back and made again (zeroed) each time.
//! Blocks under a page, aligned up to a page, come from per-thread heaps of
//! 64 KiB pages in 4 MiB segments, on the plan of mimalloc. Anything else
//! goes to [`std::alloc::System`] as it is.
//!
//! What it holds free is bounded ([`hold_limit`]) and decays: every
//! [`DECAY`], or every [`DECAY_TICKS`] of a clock the caller reports with
//! [`advance_ticks`], what a free list kept unused for the whole period
//! goes back to the system; with the limit full, the large blocks nobody
//! took for a hundredth of that period make room for the ones in use.
//! [`held`], [`rounding`], [`misses`], [`walks`] and [`uncached`] say what it
//! holds and how it is doing.
//!
//! No wait of hold lasts for ever, so a process that exits with threads
//! running, or after ending them where they are, is not held up by what they
//! had taken ([`process_exiting`] is not owed).
//!
//! ```no_run
//! #[global_allocator]
//! static ALLOC: hold::Hold = hold::Hold;
//!
//! fn main() {
//!     let scratch = vec![0u8; 1 << 20];
//!     drop(scratch); // held: the next take of its class gets it back
//! }
//! ```
//!
//! `unsafe` stays inside the crate; the API is safe.

#[cfg(all(
    target_family = "unix",
    not(any(
        target_vendor = "apple",
        target_os = "linux",
        target_os = "android",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "dragonfly"
    ))
))]
compile_error!("hold does not support this target: its locks might allocate from itself");

mod bias;
mod hold;
mod lock;
mod slab;

pub use hold::{
    ALIGN, CACHE_SHARE, DECAY, DECAY_TICKS, HOLD_FLOOR, HOLD_LIMIT, HOLD_SHARE, Hold, MAX, MIN,
    STOPPED_PERIODS, advance_ticks, decay, flush_thread, held, held_large, hold_limit, misses,
    process_exiting, release, rounding, set_decay, set_hold_limit, tick, uncached, walks,
};
pub use slab::{PAGE, SEGMENT};

/// Bytes of the machine's physical memory, `None` where the system does
/// not say: what [`hold_limit`] takes its share of.
fn physical_bytes() -> Option<u64> {
    // Miri knows no such `sysconf`.
    if cfg!(miri) {
        return None;
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        // SAFETY: a struct of integers: all zeros is a value.
        let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        status.dwLength = u32::try_from(size_of::<MEMORYSTATUSEX>()).ok()?;
        // SAFETY: `status` is a `MEMORYSTATUSEX` with its length set, which
        // the call fills.
        let ok = unsafe { GlobalMemoryStatusEx(&raw mut status) };
        (ok != 0).then_some(status.ullTotalPhys)
    }
    #[cfg(unix)]
    {
        // SAFETY: `sysconf` reads a value of the system; no memory is touched.
        let (pages, page) = unsafe {
            (
                libc::sysconf(libc::_SC_PHYS_PAGES),
                libc::sysconf(libc::_SC_PAGESIZE),
            )
        };
        let (pages, page) = (u64::try_from(pages).ok()?, u64::try_from(page).ok()?);
        Some(pages * page)
    }
    #[cfg(not(any(windows, unix)))]
    {
        None
    }
}
