//! Reads files at the speed of the disk, the urgent parts first, into memory
//! made once: for games and programs that stream.

#[cfg(not(any(windows, unix)))]
compile_error!("haul reads files of Windows and of the unixes only");

mod block;
mod engine;
mod error;
#[cfg(test)]
mod fake;
mod gauge;
mod hauler;
mod heap;
mod index;
mod memory;
mod os;
mod outbox;
mod plan;
#[cfg(any(test, not(windows)))]
mod pool;
#[cfg(test)]
mod rng;
mod runs;
mod store;
mod sync;
mod system;
#[cfg(test)]
mod tests;

pub use block::{Arena, Block};
pub use error::Error;
pub use hauler::{Config, Done, FileId, Hauler, Read, Refused, Stats, Window};
pub use plan::{Rank, Ticket};
