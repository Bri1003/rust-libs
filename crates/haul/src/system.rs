//! What haul asks of a system.

use std::io;
use std::path::Path;

use crate::plan::{Limits, Piece};

/// The part any thread may call.
pub(crate) trait Door: Send + Sync {
    /// Opens a file for reading, through the cache of the system or past it, and gives
    /// its number: the least that is free.
    fn open(&self, path: &Path, cached: bool) -> io::Result<u32>;

    /// Closes a file: no read of it is on the disk, and none will be.
    fn close(&self, file: u32);

    /// Closes them all.
    fn close_all(&self);

    /// Has [`System::wait`] return, the one going on or the next. It does not
    /// panic: who lets a block go may call it.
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

    /// Adds to `ended` the reads that have ended: all of them, if it has room.
    /// With none it waits until there is one, or for [`Door::wake`], or for so
    /// many nanoseconds, more or less; [`u64::MAX`] is for ever.
    fn wait(&mut self, ended: &mut Vec<Ended>, most: u64);

    /// Asks for what was started to end early, if it can. It still ends.
    fn abort(&mut self);

    /// Nanoseconds from some time on.
    fn now(&self) -> u64;
}

/// A piece the system is done with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Ended {
    pub(crate) id: u32,
    /// The bytes read, fewer than asked where the file ends, or the code of
    /// the error.
    pub(crate) got: Result<u32, i32>,
}
