//! Reads by io_uring: one call to the system starts all the reads of a turn and
//! waits for the ones that end.

use std::fs::File;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use io_uring::types::{CancelBuilder, Fd, SubmitArgs, Timespec};
use io_uring::{IoUring, Probe, opcode, squeue};

use crate::hauler::{Make, Parts};
use crate::plan::{Limits, PAGE, Piece};
use crate::shelf::Shelf;
use crate::store::Store;
use crate::system::{Door, Ended, System};

/// Reads the ring has at a time: enough for small ones on the quickest disks.
const DEPTH: u32 = 512;

/// Places in the ring: for those, the bell and the request to end early.
const ENTRIES: u32 = 2 * DEPTH;

/// With so many told by one call there may be more to tell.
const SOME: usize = 16;

/// The most the system registers as one buffer.
const CHUNK: usize = 1 << 30;

/// What is not a read: a call from another thread, and the request to end
/// early.
const BELL: u64 = u64::MAX;
const ABORT: u64 = u64::MAX - 1;

pub(crate) struct Files {
    files: Shelf<File>,
    /// Counts the calls the thread that reads has not seen.
    bell: OwnedFd,
}

impl Door for Files {
    fn open(&self, path: &Path, cached: bool) -> io::Result<u32> {
        super::open(path, cached).map(|file| self.files.put(file))
    }

    fn close(&self, file: u32) {
        self.files.close(file);
    }

    fn close_all(&self) {
        self.files.close_all();
    }

    fn wake(&self) {
        let one = 1u64;
        // SAFETY: eight bytes, as an event wants. It fails only when the count
        // is at its end, and then it wakes all the same.
        unsafe { libc::write(self.bell.as_raw_fd(), (&raw const one).cast(), 8) };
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
    /// The file system refused it past the cache.
    refused: bool,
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
    on(ring()?)
}

/// The same with the ring of the systems before Linux 6.1.
#[cfg(test)]
pub(super) fn plain() -> io::Result<Parts> {
    on((IoUring::new(ENTRIES)?, false))
}

fn on((ring, disabled): (IoUring, bool)) -> io::Result<Parts> {
    let mut probe = Probe::new();
    ring.submitter().register_probe(&mut probe)?;
    // Without the second a wait would not end when it is to.
    if !probe.is_supported(opcode::Read::CODE) || !ring.params().is_feature_ext_arg() {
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
        files: Shelf::default(),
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

/// A ring, and whether the thread that is to use it has to enable it.
fn ring() -> io::Result<(IoUring, bool)> {
    // What one thread asks for and waits for costs less, since Linux 6.1; the
    // thread is the one that enables it.
    let ring = IoUring::builder()
        .setup_single_issuer()
        .setup_defer_taskrun()
        .setup_taskrun_flag()
        .setup_r_disabled()
        .build(ENTRIES);
    match ring {
        Ok(ring) => Ok((ring, true)),
        Err(_) => Ok((IoUring::new(ENTRIES)?, false)),
    }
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
    fn read(&mut self, Flight { piece, fd, got, .. }: Flight) {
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

    /// Starts what was put in the ring, and waits for something to end, for so
    /// many nanoseconds.
    fn enter(&mut self, most: u64) {
        let entered = if most == 0 || most == u64::MAX {
            self.ring.submit_and_wait((most > 0).into())
        } else {
            let most = Timespec::from(Duration::from_nanos(most));
            let args = SubmitArgs::new().timespec(&most);
            self.ring.submitter().submit_with_args(1, &args)
        };
        if let Err(error) = entered {
            match error.raw_os_error() {
                Some(libc::ETIME) => {}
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
                    if -error == libc::EINVAL && !flight.refused && !self.aborted {
                        super::through_cache(&flight.fd.0);
                        flight.refused = true;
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
                    if more > 0
                        && flight.got < flight.piece.len
                        && !self.aborted
                        && (whole || !super::is_direct(&flight.fd.0))
                    {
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
            let fd = Fd(self.files.files.open().get(piece.file).as_raw_fd());
            self.out += 1;
            self.again(Flight {
                piece: *piece,
                fd,
                got: 0,
                refused: false,
            });
        }
    }

    fn wait(&mut self, ended: &mut Vec<Ended>, most: u64) {
        let from = self.now();
        loop {
            if !self.armed {
                let bell = Fd(self.files.bell.as_raw_fd());
                let look = opcode::PollAdd::new(bell, libc::POLLIN as u32).build();
                self.push(&look.user_data(BELL));
                self.armed = true;
            }
            let passed = if most == u64::MAX {
                0
            } else {
                self.now() - from
            };
            self.enter(most.saturating_sub(passed));
            let mut before = ended.len();
            let called = self.reap(ended);
            // The system tells of some, 20 on Linux 6.18, and then of more if asked.
            while ended.len() - before >= SOME && self.out > 0 {
                before = ended.len();
                self.enter(0);
                self.reap(ended);
            }
            if called || !ended.is_empty() || passed >= most {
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
            self.enter(u64::MAX);
            self.reap(&mut ended);
            ended.clear();
        }
        std::mem::forget(or_abort);
    }
}

#[cfg(test)]
mod tests {
    use std::io::{PipeReader, PipeWriter, Write};
    use std::os::fd::OwnedFd;

    use super::*;
    use crate::memory::Memory;
    use crate::tests::soon;

    /// The ring there is, and the plainer one of older systems; none where they are
    /// forbidden.
    fn rings() -> impl Iterator<Item = (IoUring, bool)> {
        let plain = IoUring::new(ENTRIES).map(|ring| (ring, false));
        [ring(), plain].into_iter().flatten()
    }

    /// The reads of a pipe end only when something is written, and give what is
    /// there.
    fn pending((ring, disabled): (IoUring, bool)) -> (PipeWriter, Box<dyn System>) {
        let (out, into): (PipeReader, PipeWriter) = std::io::pipe().unwrap();
        let store = Arc::new(Store::new(Memory::new(1).unwrap(), Box::new(|| ())));
        if disabled {
            ring.submitter().register_enable_rings().unwrap();
        }
        // SAFETY: the call makes a new file, which is of nobody else.
        let bell = unsafe { OwnedFd::from_raw_fd(libc::eventfd(0, libc::EFD_NONBLOCK)) };
        let files = Shelf::default();
        let file = files.put(File::from(OwnedFd::from(out)));
        let files = Arc::new(Files { files, bell });
        let mut ring = Ring::new(ring, files, store);
        let piece = Piece {
            id: 0,
            file,
            at: 0,
            len: PAGE as u32,
            page: 0,
        };
        // SAFETY: the page is in the memory, and nobody else has it.
        unsafe { ring.start(&[piece]) };
        (into, Box::new(ring))
    }

    /// Requirement: the ring that costs less is used where there is one, and the
    /// other can be. Where `HAUL_RING` is set there is one.
    #[test]
    fn the_ring_is_the_one_there_should_be() {
        let ring = ring();
        if let Ok(known) = std::env::var("HAUL_RING") {
            assert_eq!(known, if ring.unwrap().1 { "deferred" } else { "plain" });
            assert!(plain().is_ok());
        }
    }

    /// Requirement: a read that comes in parts, wherever they end, is one read,
    /// up to the end of what there is.
    #[test]
    fn a_read_in_parts_is_one_read() {
        soon(|| {
            for (mut into, mut ring) in rings().map(pending) {
                let mut ended = Vec::with_capacity(1);
                for part in [100, 250] {
                    into.write_all(&vec![7; part]).unwrap();
                    ring.wait(&mut ended, 20_000_000);
                    assert!(ended.is_empty());
                }
                drop(into);
                ring.wait(&mut ended, u64::MAX);
                let got = Ok(350);
                assert_eq!(ended, [Ended { id: 0, got }]);
            }
        });
    }

    /// Requirement: what is called back ends, though the system would not have
    /// ended it.
    #[test]
    fn a_read_called_back_ends() {
        soon(|| {
            for (_into, mut ring) in rings().map(pending) {
                let mut ended = Vec::with_capacity(1);
                ring.wait(&mut ended, 0);
                assert!(ended.is_empty());
                ring.abort();
                // The bell is called back too, and may be heard before.
                while ended.is_empty() {
                    ring.wait(&mut ended, u64::MAX);
                }
                let got = Err(libc::ECANCELED);
                assert_eq!(ended, [Ended { id: 0, got }]);
            }
        });
    }

    /// Requirement: the drop of the ring calls back the reads it waits for.
    #[test]
    fn a_drop_does_not_wait_for_who_never_ends() {
        soon(|| {
            // Were it gone, the read would end.
            for (_into, ring) in rings().map(pending) {
                drop(ring);
            }
        });
    }
}
