//! What haul asks of a system.

use std::io;
use std::path::Path;

use crate::plan::{Limits, Piece};

/// The part any thread may call.
pub(crate) trait Door: Send + Sync {
    /// Opens a file for reading, and gives its number: they go from 0 up.
    fn open(&self, path: &Path) -> io::Result<u32>;

    /// Has [`System::wait`] return, the one going on or the next.
    fn wake(&self);

    /// Which system it is.
    fn name(&self) -> &'static str;
}

/// The part of the one thread that reads.
///
/// # Safety
/// Each piece started comes out of `wait` once, and only when the system does
/// not touch its pages any more; nor does it after the drop, which waits for
/// what is not out yet.
pub(crate) unsafe trait System {
    fn limits(&self) -> Limits;

    /// Starts some reads, without waiting for them: those not started yet are
    /// at the next `wait`.
    ///
    /// # Safety
    /// The pages of each piece are in the arena, and nobody else touches them
    /// until it ends.
    unsafe fn start(&mut self, pieces: &[Piece]);

    /// Adds to `ended` the reads that have ended, up to what it has room for.
    /// If `block`, waits until there is one, or for [`Door::wake`].
    fn wait(&mut self, ended: &mut Vec<Ended>, block: bool);

    /// Asks for what was started to end early, if it can. It still ends.
    fn abort(&mut self);

    /// Nanoseconds from some time on.
    fn now(&self) -> u64;

    /// Reads that were over as soon as they were started: the time was of the
    /// thread that started them.
    fn at_once(&self) -> u64 {
        0
    }
}

/// A piece the system is done with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Ended {
    pub(crate) id: u32,
    /// The bytes read, fewer than asked where the file ends, or the code of
    /// the error.
    pub(crate) got: Result<u32, i32>,
}
