//! Reads files at the speed of the disk, the urgent parts first, into memory
//! made once: for games and programs that stream.
//!
//! A [`Hauler`] has a thread, a queue and an arena. The program asks for as many
//! reads as it likes ([`submit`](Hauler::submit)), changes its mind about their
//! order ([`rerank`](Hauler::rerank)) or about wanting them
//! ([`cancel`](Hauler::cancel)), and collects outcomes from any thread
//! ([`next`](Hauler::next)): one for each read, whatever happens.
//!
//! - **Little is on the disk, and what waits is in order.** A disk is at full
//!   speed with a few reads at a time; past those each only waits for the others,
//!   and none can go before them any more. haul measures the disk and keeps there
//!   what it reads in 4 ms. The rest stays in the queue, where the order can still
//!   change. The urgent do not wait for the others: they
//!   have a limit of their own.
//! - **Reads that are near are one**, up to 256 KiB, with up to two pages between
//!   them that nobody asked for.
//! - **The bytes stay where the disk put them.** They come past the system's
//!   cache, where it can be gone around, into the arena, and a [`Block`] is a part
//!   of it: nothing is copied and nothing is allocated. When blocks are not let go
//!   the arena fills and haul stops reading, but for the urgent, which have an
//!   eighth of it to themselves. A graphics API can import the [`Arena`] and copy
//!   from there.
//! - **A file read again and again may stay in the system's cache**:
//!   [`open_cached`](Hauler::open_cached) reads it through that.
//!
//! ```no_run
//! use haul::{Config, Hauler, Rank, Read};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let hauler = Hauler::new(Config::default())?;
//! let file = hauler.open("tiles.bin")?;
//! let read = |tag, urgent| Read {
//!     file,
//!     at: tag * 143_000,
//!     len: 143_000,
//!     rank: Rank { urgent, order: tag },
//!     tag,
//! };
//! let mut tickets = Vec::new();
//! hauler.submit(&[read(0, false), read(1, false), read(2, true)], &mut tickets)?;
//! hauler.cancel(&tickets[..1])?;
//! for _ in 0..3 {
//!     let done = hauler.next().expect("it is not closed");
//!     match done.data {
//!         Ok(bytes) => println!("{}: {} bytes", done.tag, bytes.len()),
//!         Err(error) => println!("{}: {error}", done.tag),
//!     }
//! }
//! # Ok(())
//! # }
//! ```
//!
//! `unsafe` stays inside the crate; the API is safe.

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
mod locks;
mod memory;
mod os;
mod outbox;
mod plan;
#[cfg(any(test, not(windows)))]
mod pool;
#[cfg(test)]
mod rng;
mod runs;
mod shelf;
mod store;
mod sync;
mod system;
#[cfg(test)]
mod tests;

pub use block::{Arena, Block};
pub use error::Error;
pub use hauler::{Config, Done, FileId, Hauler, Read, Refused, Stats, Ticket, Window};
pub use plan::Rank;
