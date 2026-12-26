//! What the program calls.

use std::fmt;
use std::io;
use std::path::Path;
use std::thread::JoinHandle;
use std::time::Duration;

use crate::block::{Arena, Block};
use crate::engine::{Core, Engine};
use crate::error::Error;
use crate::heap;
use crate::memory::Memory;
use crate::os;
use crate::plan::{self, PAGE, Rank};
use crate::store::Store;
use crate::sync::Arc;
use crate::system::{Door, System};

/// How a [`Hauler`] is made.
///
/// ```
/// # use haul::{Config, Window};
/// let config = Config::new().arena(256 << 20).window(Window::Fixed(4 << 20));
/// assert_eq!(config.queue, Config::default().queue);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Config {
    /// Bytes of the memory the reads go to, and stay in while their
    /// [`Block`]s live. Rounded up to whole pages of 4 KiB, and to
    /// [`Config::LEAST_ARENA`]. An eighth of it is kept for urgent reads.
    pub arena: usize,
    /// Reads there can be between [`submit`](Hauler::submit) and
    /// [`next`](Hauler::next), under 2^29: each costs some 420 bytes, from the
    /// start.
    pub queue: usize,
    /// Bytes on the disk at a time.
    pub window: Window,
}

impl Config {
    /// The smallest arena.
    pub const LEAST_ARENA: usize = 4 << 20;

    /// 64 MiB, 16384 reads, and a window that is measured.
    pub const fn new() -> Self {
        Self {
            arena: 64 << 20,
            queue: 16 << 10,
            window: Window::Measured,
        }
    }

    /// With an [`arena`](Self#structfield.arena) of so many bytes.
    pub const fn arena(self, arena: usize) -> Self {
        Self { arena, ..self }
    }

    /// With a [`queue`](Self#structfield.queue) of so many reads.
    pub const fn queue(self, queue: usize) -> Self {
        Self { queue, ..self }
    }

    /// With another [`window`](Self#structfield.window).
    pub const fn window(self, window: Window) -> Self {
        Self { window, ..self }
    }
}

impl Default for Config {
    fn default() -> Self {
        Self::new()
    }
}

/// How many bytes are on the disk at a time. The urgent reads have as many for
/// themselves: they wait for each other, not for the rest. Whatever it is, there
/// may be one read of each of the two kinds; but the last eighth of the reads the
/// system takes together (4 of 32 with threads) is for the urgent alone.
///
/// A read that has been there while the disk gave four windows of others, and for a
/// second if the window is measured, is late: it does not count any more, since it may
/// never end.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Window {
    /// What the disk reads in 4 ms, measured as it reads, and 256 KiB more: from
    /// 2 MiB to 8 MiB, and half of the arena at most. An urgent read waits about as
    /// long for what is on the disk already; longer on a disk of less than 460 MB/s,
    /// for the 2 MiB: one with heads needs some reads to go to the nearest of.
    ///
    /// For a disk that takes longer than that to answer, as one far away on a network,
    /// it may be too small: with 10 ms it gives some 200 MB/s, whatever the disk could.
    /// [`Stats::window`] tells: it stays near 2 MiB with reads in the queue. For that
    /// fix one.
    #[default]
    Measured,
    /// These: for a disk at full speed twice its bytes per second by the seconds it takes
    /// to answer, or more.
    ///
    /// No clock is read, so what is read, and in which order, depends on the calls and on
    /// when reads end, not on how long they take; but while a place in the arena is kept
    /// for a read, and no other can start. With files [opened through the
    /// cache](Hauler::open_cached) a slow disk may have more than these: what comes from
    /// memory counts as given by it.
    Fixed(usize),
}

/// A file of a [`Hauler`], and of no other.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FileId {
    pub(crate) hauler: u32,
    pub(crate) number: u32,
    /// Which of the files that had this number.
    pub(crate) turn: u32,
}

/// A read asked for, to change it or cancel it. One whose outcome is out does
/// nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Ticket {
    pub(crate) hauler: u32,
    pub(crate) request: plan::Ticket,
}

/// Bytes to read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Read {
    /// From [`Hauler::open`].
    pub file: FileId,
    /// Where they start: anywhere.
    pub at: u64,
    /// How many: any number.
    pub len: u32,
    /// Which go first.
    pub rank: Rank,
    /// Comes back in [`Done`].
    pub tag: u64,
}

/// The outcome of a [`Read`].
#[derive(Debug)]
#[non_exhaustive]
pub struct Done {
    /// Of the read.
    pub tag: u64,
    /// The bytes, or why not.
    pub data: Result<Block, Error>,
}

/// Why nothing of what was asked for was done.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Refused {
    /// There are not so many places in the queue.
    Full,
    /// After [`close`](Hauler::close), or [`Error::Broken`].
    Closed,
    /// A file or a ticket is of another hauler.
    Foreign,
    /// After [`close_file`](Hauler::close_file).
    FileClosed,
}

impl fmt::Display for Refused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Full => "the queue has no room for these reads",
            Self::Closed => "the hauler is closed",
            Self::Foreign => "it is of another hauler",
            Self::FileClosed => "the file is closed",
        })
    }
}

impl std::error::Error for Refused {}

/// What a [`Hauler`] is doing, and what it has done since it was made.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct Stats {
    /// Reads that wait for their turn.
    pub queued: usize,
    /// Reads of the system that are on the disk.
    pub flying: usize,
    /// Their bytes, but for the late ones.
    pub flying_bytes: usize,
    /// Those of them that are late: see [`Window`].
    pub late: usize,
    /// Bytes of the arena nobody has.
    pub free: usize,
    /// Bytes, in a row, the first read waits for because the arena had none for it
    /// when it was looked for last; 0 if it does not. With little on the disk
    /// meanwhile, it is the program that holds the reads up, with the [`Block`]s
    /// it keeps.
    pub wanted: usize,
    /// Bytes there may be on the disk.
    pub window: usize,
    /// Bytes per second of the disk, the last time it had as much to read as there may
    /// be on it, or more if it once gave more and has been idle since: then it could have
    /// given more; 0 before it is known, and with a fixed window. What is read from the
    /// cache of the system counts as of the disk.
    pub bandwidth: u64,
    /// Reads asked for.
    pub asked: u64,
    /// Those of them that went to the disk together with others.
    pub joined: u64,
    /// Those cancelled.
    pub cancelled: u64,
    /// Those that ended in another error.
    pub failed: u64,
    /// Reads of the system.
    pub reads: u64,
    /// Their bytes.
    pub bytes: u64,
    /// Files that are open.
    pub files: usize,
    /// Time in the calls that start them; zero with a fixed window. Past some ten
    /// microseconds for each, the system reads before it lets the thread go on,
    /// as it does with compressed files and on some disks: then there is
    /// little on the disk at a time, whatever the window. On Windows what is in the cache
    /// of the system, for a file [opened through it](Hauler::open_cached), is copied in
    /// them too. With io_uring they only make a list, and all that is in the wait.
    pub starting: Duration,
}

/// Reads files on a thread of its own: the most urgent first, as many at a time
/// as the disk needs to go at full speed and no more, into memory made once.
///
/// Any thread may call it, and collect the outcomes: they come in the order the
/// disk gives them.
///
/// One is enough for a disk, whatever the files and the threads: two do not know
/// of each other, and each reads as if the disk were its own. For another disk
/// another is better, or the quick one waits for the slow one.
///
/// When it is dropped, what waits and what is on the disk is given up, and the
/// drop waits for the system to be done with the memory. The [`Block`]s that are
/// out stay good.
pub struct Hauler {
    core: Arc<Core>,
    thread: Option<JoinHandle<()>>,
}

impl fmt::Debug for Hauler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Hauler").field(&self.stats()).finish()
    }
}

/// Makes the part of a system that is of the thread that reads, on it.
pub(crate) type Make = Box<dyn FnOnce(&Arc<Store>) -> io::Result<Box<dyn System>> + Send>;

/// A system: what any thread may call, and what makes the rest.
pub(crate) type Parts = (std::sync::Arc<dyn Door>, Make);

impl Hauler {
    /// A hauler with its memory and its thread.
    ///
    /// # Errors
    /// The system has no memory or no thread for it, or the numbers are past
    /// what it can count: then it is [`InvalidInput`](io::ErrorKind).
    pub fn new(config: Config) -> io::Result<Self> {
        let bytes = config.arena.max(Config::LEAST_ARENA);
        Self::on_first(config, bytes, os::SYSTEMS)
    }

    /// A hauler on the first of some systems that works here.
    pub(crate) fn on_first(
        config: Config,
        arena: usize,
        systems: &[fn() -> io::Result<Parts>],
    ) -> io::Result<Self> {
        let mut last = io::ErrorKind::Unsupported.into();
        for system in systems {
            match system().and_then(|parts| Self::on(config, arena, parts)) {
                Ok(hauler) => return Ok(hauler),
                Err(error) => last = error,
            }
        }
        Err(last)
    }

    /// A hauler on a system, with an arena of any size.
    pub(crate) fn on(config: Config, arena: usize, (door, make): Parts) -> io::Result<Self> {
        let pages = u32::try_from(arena.div_ceil(PAGE)).map_err(|_| io::ErrorKind::InvalidInput)?;
        if config.queue > heap::MOST {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let wake = {
            let door = door.clone();
            Box::new(move || door.wake())
        };
        let store = Arc::new(Store::new(Memory::new(pages)?, wake));
        let (made, core) = std::sync::mpsc::sync_channel(1);
        let thread = std::thread::Builder::new()
            .name("haul".into())
            .spawn(move || match make(&store) {
                Ok(system) => {
                    #[cfg(windows)]
                    {
                        use windows_sys::Win32::System::Threading::{
                            GetCurrentThread, SetThreadPriority,
                        };
                        let more = std::env::var("HAUL_PRIORITY").map_or(0, |v| v.parse().unwrap());
                        // SAFETY: the handle is of the thread that calls.
                        assert_ne!(unsafe { SetThreadPriority(GetCurrentThread(), more) }, 0);
                    }
                    let mut engine = Engine::new(&config, store, door, system);
                    let _ = made.send(Ok(engine.core().clone()));
                    while engine.turn() {}
                }
                Err(error) => {
                    let _ = made.send(Err(error));
                }
            })?;
        let core = core.recv().map_err(io::Error::other)??;
        Ok(Self {
            core,
            thread: Some(thread),
        })
    }

    /// Opens a file, that stays open as long as the hauler or until
    /// [`close_file`](Self::close_file). The system may take its time, an
    /// antivirus more: files are to be opened once, ahead of when they are needed.
    /// Others may write it, replace it and delete it meanwhile; if they read it
    /// through the cache of the system, reads past that cost more.
    ///
    /// # Errors
    /// Those of the system.
    pub fn open(&self, path: impl AsRef<Path>) -> io::Result<FileId> {
        self.core.open(path.as_ref(), false)
    }

    /// Opens a file as [`open`](Self::open) does, to read it through the cache of the
    /// system: what is there is copied from memory, and what is not comes from the
    /// disk, and stays there.
    ///
    /// It is for files that are read again and again, by the next run of the program
    /// too, and are smaller than the memory that is free. Of larger ones little would
    /// be there when it is needed, and it would push out what is of others.
    ///
    /// Open a file always the same way: on Windows one that nobody has open loses what
    /// is in the cache of it when it is opened past it.
    ///
    /// # Errors
    /// Those of the system.
    pub fn open_cached(&self, path: impl AsRef<Path>) -> io::Result<FileId> {
        self.core.open(path.as_ref(), true)
    }

    /// Takes no more reads of a file, and has it closed when those it has have
    /// ended: this does not wait for it, and [`Stats::files`] tells.
    ///
    /// # Errors
    /// [`Refused::FileClosed`] the second time, [`Refused::Foreign`] with a file
    /// of another hauler.
    pub fn close_file(&self, file: FileId) -> Result<(), Refused> {
        self.core.close_file(file)
    }

    /// Asks for some reads, all of them or none, and adds a ticket for each to
    /// `tickets`. Each has one outcome, whatever happens: see
    /// [`next`](Self::next).
    ///
    /// # Errors
    /// [`Refused::Full`] with less room in the queue than reads: it never waits
    /// for some. [`Refused::Closed`] after [`close`](Self::close).
    /// [`Refused::Foreign`] and [`Refused::FileClosed`] if a file is so.
    pub fn submit(&self, reads: &[Read], tickets: &mut Vec<Ticket>) -> Result<(), Refused> {
        self.core.submit(reads, tickets)
    }

    /// Gives other ranks to reads. Those that are on the disk stay as they are.
    ///
    /// # Errors
    /// [`Refused::Foreign`] with a ticket of another hauler: then none is
    /// changed.
    pub fn rerank(&self, changes: &[(Ticket, Rank)]) -> Result<(), Refused> {
        self.core.rerank(changes)
    }

    /// Gives reads up: their outcome is [`Error::Cancelled`], at once. Those
    /// that wait never go to the disk; the memory of those that are there is
    /// free when they end. Nothing happens to those that have an outcome.
    ///
    /// # Errors
    /// [`Refused::Foreign`] with a ticket of another hauler: then none is
    /// cancelled.
    pub fn cancel(&self, tickets: &[Ticket]) -> Result<(), Refused> {
        self.core.cancel(tickets)
    }

    /// The next outcome, waited for; `None` after [`close`](Self::close), once
    /// every read has had its own and all are collected.
    ///
    /// A read needs memory in a row for all its bytes. While the [`Block`]s the
    /// program keeps leave none to the first read, shorter ones go before it, as
    /// far as there is for them; then nothing is read, and this waits: a thread
    /// that keeps blocks and waits here for others may wait for ever.
    /// [`Stats::wanted`] tells. For the first of those that wait a place is kept,
    /// after an eighth of the arena went to others, or at once if it is urgent, and it
    /// goes when the blocks that were there are gone. The urgent go before it: while
    /// there are always tens of them in the queue and no memory is left, a long one
    /// that is not urgent does not go.
    pub fn next(&self) -> Option<Done> {
        self.core.next()
    }

    /// The next outcome, if there is one.
    pub fn try_next(&self) -> Option<Done> {
        self.core.try_next()
    }

    /// The memory the blocks are in.
    pub fn arena(&self) -> Arena {
        Arena(self.core.store().clone())
    }

    /// How the system reads for it: by `"completion port"`, `"io_uring"` or,
    /// where there is nothing better or it is forbidden, `"threads"` that wait.
    pub fn system(&self) -> &'static str {
        self.core.system()
    }

    /// What it is doing.
    pub fn stats(&self) -> Stats {
        self.core.stats()
    }

    /// Takes no more reads and cancels those that wait; those on the disk end as
    /// they would. The threads in [`next`](Self::next) come to an end once every
    /// read has its outcome: not to wait for one the disk may never end, that is
    /// to be cancelled too. The files stay open until it is dropped.
    pub fn close(&self) {
        self.core.close(false);
    }
}

impl Drop for Hauler {
    fn drop(&mut self) {
        self.core.close(true);
        if let Some(thread) = self.thread.take() {
            // It has nothing to say: a panic of its own was printed.
            let _ = thread.join();
        }
        self.core.close_files();
    }
}
