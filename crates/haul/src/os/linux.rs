//! Reads by io_uring: one call to the system starts all the reads of a turn and
//! waits for the ones that end.

use std::fs::File;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::path::Path;
use std::sync::{Arc, RwLock};
use std::time::Instant;

use io_uring::types::{CancelBuilder, Fd};
use io_uring::{IoUring, Probe, opcode, squeue};

use crate::hauler::{Make, Parts};
use crate::plan::{Limits, PAGE, Piece};
use crate::store::Store;
use crate::system::{Door, Ended, System};

/// Reads the ring has at a time: enough for small ones on the quickest disks.
const DEPTH: u32 = 512;

/// The most the system registers as one buffer.
const CHUNK: usize = 1 << 30;

/// What is not a read: a call from another thread, and the request to end
/// early.
const BELL: u64 = u64::MAX;
const ABORT: u64 = u64::MAX - 1;

pub(crate) struct Files {
    files: RwLock<Vec<File>>,
    /// Counts the calls the thread that reads has not seen.
    bell: OwnedFd,
}

impl Door for Files {
    fn open(&self, path: &Path) -> io::Result<u32> {
        let file = super::open(path)?;
        let mut files = self.files.write().unwrap();
        files.push(file);
        Ok(files.len() as u32 - 1)
    }

    fn wake(&self) {
        let one = 1u64;
        // SAFETY: eight bytes, as an event wants. It fails only when the count
        // is at its end, and then it wakes all the same.
        unsafe { libc::write(self.bell.as_raw_fd(), (&raw const one).cast(), 8) };
    }

    fn shut(&self) {
        self.files.write().unwrap().clear();
    }

    fn name(&self) -> &'static str {
        "io_uring"
    }
}

#[derive(Clone, Copy)]
struct Flight {
    piece: Piece,
    fd: Fd,
    /// Bytes that are there already: the system may give a read in parts.
    got: u32,
}

struct Ring {
    ring: IoUring,
    files: Arc<Files>,
    store: Arc<Store>,
    /// By the number of the piece.
    flights: Vec<Option<Flight>>,
    out: u32,
    /// The arena is registered: its pages are not looked up at each read.
    fixed: bool,
    /// The ring looks at the bell.
    armed: bool,
    aborted: bool,
    epoch: Instant,
}

/// The ring, where the system has it and lets it be used: in many containers,
/// and on machines set so, it does not.
pub(super) fn system() -> io::Result<Parts> {
    // What one thread asks for and waits for costs less, since Linux 6.1; the
    // thread is the one that enables it.
    let entries = 2 * DEPTH;
    let ring = IoUring::builder()
        .setup_single_issuer()
        .setup_defer_taskrun()
        .setup_taskrun_flag()
        .setup_r_disabled()
        .build(entries);
    let (ring, disabled) = match ring {
        Ok(ring) => (ring, true),
        Err(_) => (IoUring::new(entries)?, false),
    };
    let mut probe = Probe::new();
    ring.submitter().register_probe(&mut probe)?;
    if !probe.is_supported(opcode::Read::CODE) {
        return Err(io::ErrorKind::Unsupported.into());
    }
    // SAFETY: the call makes a new file, which is of nobody else.
    let bell = unsafe {
        let bell = libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK);
        if bell < 0 {
            return Err(io::Error::last_os_error());
        }
        OwnedFd::from_raw_fd(bell)
    };
    let files = Arc::new(Files {
        files: RwLock::default(),
        bell,
    });
    let door = files.clone();
    let make: Make = Box::new(move |store| {
        if disabled {
            ring.submitter().register_enable_rings()?;
        }
        Ok(Box::new(Ring::new(ring, files, store.clone())))
    });
    Ok((door, make))
}

impl Ring {
    fn new(ring: IoUring, files: Arc<Files>, store: Arc<Store>) -> Self {
        let at = store.as_ptr().as_ptr();
        let chunks: Vec<libc::iovec> = (0..store.len())
            .step_by(CHUNK)
            .map(|from| libc::iovec {
                iov_base: at.wrapping_add(from).cast(),
                iov_len: CHUNK.min(store.len() - from),
            })
            .collect();
        // SAFETY: the memory of the store, which is there as long as the ring.
        let fixed = unsafe { ring.submitter().register_buffers(&chunks) };
        Self {
            ring,
            files,
            store,
            flights: vec![None; DEPTH as usize],
            out: 0,
            // Not with more than the program may lock in memory: then it is as
            // without.
            fixed: fixed.is_ok(),
            armed: false,
            aborted: false,
            epoch: Instant::now(),
        }
    }

    /// Puts something in the ring, for the next call to the system.
    fn push(&mut self, entry: &squeue::Entry) {
        // SAFETY: a read has its pages until it ends, by the caller of
        // `start`; nothing else has memory.
        let pushed = unsafe { self.ring.submission().push(entry) };
        pushed.expect("there is room for every read, the bell and the abort");
    }

    /// Asks for what is not there yet of a piece.
    fn read(&mut self, Flight { piece, fd, got }: Flight) {
        let at = piece.page as usize * PAGE + got as usize;
        let len = piece.len - got;
        let to = self.store.as_ptr().as_ptr().wrapping_add(at);
        let from = piece.at + u64::from(got);
        let chunk = at / CHUNK;
        let entry = if self.fixed && (at + len as usize - 1) / CHUNK == chunk {
            opcode::ReadFixed::new(fd, to, len, chunk as u16)
                .offset(from)
                .build()
        } else {
            opcode::Read::new(fd, to, len).offset(from).build()
        };
        self.push(&entry.user_data(piece.id.into()));
    }

    /// Starts what was put in the ring, and waits for `count` things to end.
    fn enter(&mut self, count: usize) {
        if let Err(error) = self.ring.submit_and_wait(count) {
            match error.raw_os_error() {
                // A signal, or the system out of memory for now: whoever called
                // looks at what has ended and comes back.
                Some(libc::EINTR | libc::EAGAIN | libc::EBUSY | libc::ENOMEM) => {
                    std::thread::yield_now();
                }
                _ => panic!("io_uring: {error}"),
            }
        }
    }

    /// Adds to `ended` what has ended; true if somebody called.
    fn reap(&mut self, ended: &mut Vec<Ended>) -> bool {
        let mut called = false;
        while ended.len() < ended.capacity() {
            let Some(entry) = self.ring.completion().next() else {
                break;
            };
            let id = match entry.user_data() {
                BELL => {
                    let mut count = 0u64;
                    let bell = self.files.bell.as_raw_fd();
                    // SAFETY: eight bytes, as an event gives. With none it
                    // fails, and does not wait.
                    unsafe { libc::read(bell, (&raw mut count).cast(), 8) };
                    self.armed = false;
                    called = true;
                    continue;
                }
                ABORT => continue,
                id => id as u32,
            };
            let mut flight = self.flights[id as usize].take().expect("it was started");
            let got = match entry.result() {
                error if error < 0 => {
                    if -error == libc::EINTR && !self.aborted {
                        self.again(flight);
                        continue;
                    }
                    Err(-error)
                }
                more => {
                    flight.got += more as u32;
                    // Less than asked, and not where only the end of the file
                    // can be: there may be more.
                    let whole = (flight.got as usize).is_multiple_of(PAGE);
                    if more > 0 && flight.got < flight.piece.len && whole && !self.aborted {
                        self.again(flight);
                        continue;
                    }
                    Ok(flight.got)
                }
            };
            self.out -= 1;
            ended.push(Ended { id, got });
        }
        called
    }

    fn again(&mut self, flight: Flight) {
        self.flights[flight.piece.id as usize] = Some(flight);
        self.read(flight);
    }
}

// SAFETY: a piece is in `ended` once the ring says it is over and no part of it
// was asked for again; the drop waits for all.
unsafe impl System for Ring {
    /// Longer reads are given to threads of the system, and cost more.
    fn limits(&self) -> Limits {
        Limits {
            gap: 2,
            most: (256 << 10) / PAGE as u32,
            depth: DEPTH,
        }
    }

    unsafe fn start(&mut self, pieces: &[Piece]) {
        for piece in pieces {
            let fd = Fd(self.files.files.read().unwrap()[piece.file as usize].as_raw_fd());
            self.out += 1;
            self.again(Flight {
                piece: *piece,
                fd,
                got: 0,
            });
        }
    }

    fn wait(&mut self, ended: &mut Vec<Ended>, block: bool) {
        loop {
            if !self.armed {
                let bell = Fd(self.files.bell.as_raw_fd());
                let look = opcode::PollAdd::new(bell, libc::POLLIN as u32).build();
                self.push(&look.user_data(BELL));
                self.armed = true;
            }
            self.enter(block.into());
            let called = self.reap(ended);
            if called || !ended.is_empty() || !block {
                return;
            }
        }
    }

    /// It reaches those that wait for a thread of the system or for a network;
    /// before Linux 5.19 none.
    fn abort(&mut self) {
        self.aborted = true;
        let all = opcode::AsyncCancel2::new(CancelBuilder::any()).build();
        self.push(&all.user_data(ABORT));
    }

    fn now(&self) -> u64 {
        self.epoch.elapsed().as_nanos() as u64
    }
}

impl Drop for Ring {
    /// Closing a ring does not wait for the reads in it.
    fn drop(&mut self) {
        let or_abort = super::OrAbort;
        if self.out > 0 && !self.aborted {
            self.abort();
        }
        let mut ended = Vec::with_capacity(DEPTH as usize);
        while self.out > 0 {
            self.enter(1);
            self.reap(&mut ended);
            ended.clear();
        }
        std::mem::forget(or_abort);
    }
}
