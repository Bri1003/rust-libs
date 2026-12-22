//! A global allocator that keeps the blocks it frees, and gives back to the
//! system, a little at a time, those the program no longer uses.
//!
//! [`Hold`] serves a block by its size:
//!
//! - up to 64 KiB, from per-thread heaps of pages of blocks of one size, in
//!   4 MiB segments, on the plan of mimalloc. There are no locks there: a
//!   block freed by another thread goes back by one atomic operation.
//! - up to 256 MiB, from a per-thread cache of free blocks, then from regions
//!   the threads share, and only then from the system, so the pages of a block
//!   freed and taken again are not given back and made again (zeroed) each
//!   time. In the regions a free block is one with the free memory next to it,
//!   and serves blocks of any size; there a block also grows and shrinks where
//!   it is.
//! - past that, from the system each time.
//!
//! No block comes from a heap of the system.
//!
//! What it holds free is bounded ([`hold_limit`]) and decays: every
//! [`DECAY`], or every [`DECAY_TICKS`] of a clock the caller reports with
//! [`advance_ticks`], what was not used for the whole period goes back to the
//! system, in pieces that take some ten microseconds each; with the limit
//! full, the large blocks nobody took for a hundredth of that period make room
//! for the ones in use. If the system runs out of memory, what is held goes
//! back at once and the take is tried again. [`held`], [`rounding`],
//! [`misses`] and [`uncached`] say what it holds and how it is doing.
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
//!     drop(scratch); // held: the next take of that size gets it back
//! }
//! ```
//!
//! `unsafe` stays inside the crate; the API is safe.

mod barrier;
mod bias;
mod class;
mod decay;
mod exit;
#[cfg(all(unix, not(miri)))]
mod fork;
mod hold;
mod huge;
mod large;
mod lock;
mod marks;
mod memory;
mod os;
mod remote;
mod segment;
mod slab;
mod span;
mod sync;

pub use class::{ALIGN, MAX, SLAB_MAX};
pub use decay::{DECAY, DECAY_TICKS, STOPPED_PERIODS, advance_ticks, decay, set_decay, tick};
pub use exit::process_exiting;
pub use hold::{Hold, flush_thread, held, misses, rounding};
pub use large::{
    CACHE_SHARE, HOLD_FLOOR, HOLD_LIMIT, HOLD_SHARE, held_large, hold_limit, release,
    set_hold_limit, uncached,
};
pub use segment::{PAGE, SEGMENT};
