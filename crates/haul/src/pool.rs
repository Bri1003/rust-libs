//! Reads by threads that wait for them, one each: for the systems with nothing
//! better, and where that is forbidden.

use std::collections::VecDeque;
use std::fs::File;
use std::io;
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::JoinHandle;
use std::time::Instant;

use crate::hauler::Make;
use crate::plan::{Limits, PAGE, Piece};
use crate::store::Store;
use crate::system::{Door, Ended, System};

/// As many reads at a time: small ones need some thirty for the disk to go at
/// full speed, and a thread that waits costs only its stack.
const THREADS: u32 = 32;

const STACK: usize = 64 << 10;

#[derive(Debug, Default)]
pub(crate) struct Files {
    files: RwLock<Vec<Arc<File>>>,
    work: Mutex<Work>,
    /// There is a read to do, or no other ever.
    some: Condvar,
    /// A read has ended, or somebody called.
    ready: Condvar,
}

#[derive(Debug, Default)]
struct Work {
    pieces: VecDeque<Piece>,
    ended: VecDeque<Ended>,
    /// Pieces started that are not out of `wait` yet.
    out: usize,
    woken: bool,
    over: bool,
}

pub(crate) struct Pool {
    files: Arc<Files>,
    threads: Vec<JoinHandle<()>>,
    epoch: Instant,
}

impl Door for Files {
    fn open(&self, path: &Path) -> io::Result<u32> {
        let file = open(path)?;
        let mut files = self.files.write().unwrap();
        files.push(Arc::new(file));
        Ok(files.len() as u32 - 1)
    }

    fn wake(&self) {
        self.work.lock().unwrap().woken = true;
        self.ready.notify_one();
    }

    fn name(&self) -> &'static str {
        "threads"
    }
}

pub(crate) fn system() -> io::Result<(Arc<dyn Door>, Make)> {
    let files = Arc::new(Files::default());
    let door = files.clone();
    let make: Make = Box::new(move |store| Ok(Box::new(Pool::new(files, store)?)));
    Ok((door, make))
}

impl Pool {
    fn new(files: Arc<Files>, store: &Arc<Store>) -> io::Result<Self> {
        {
            let mut work = files.work.lock().unwrap();
            work.pieces.reserve(THREADS as usize);
            work.ended.reserve(THREADS as usize);
        }
        let mut pool = Self {
            files,
            threads: Vec::new(),
            epoch: Instant::now(),
        };
        for _ in 0..THREADS {
            let (files, store) = (pool.files.clone(), store.clone());
            let thread = std::thread::Builder::new()
                .name("haul pool".into())
                .stack_size(STACK)
                .spawn(move || files.serve(&store));
            match thread {
                Ok(thread) => pool.threads.push(thread),
                // With some it works, only less well.
                Err(_) if !pool.threads.is_empty() => break,
                Err(error) => return Err(error),
            }
        }
        Ok(pool)
    }
}

impl Files {
    fn serve(&self, store: &Store) {
        let mut work = self.work.lock().unwrap();
        loop {
            let Some(piece) = work.pieces.pop_front() else {
                if work.over {
                    return;
                }
                work = self.some.wait(work).unwrap();
                continue;
            };
            drop(work);
            let file = self.files.read().unwrap()[piece.file as usize].clone();
            // SAFETY: the pages are in the arena and of this piece alone, by
            // the caller of `start`; the memory was zeroed when it was made.
            let into = unsafe {
                let at = store.as_ptr().as_ptr().add(piece.page as usize * PAGE);
                std::slice::from_raw_parts_mut(at, piece.len as usize)
            };
            let got = fill(&file, piece.at, into);
            work = self.work.lock().unwrap();
            work.ended.push_back(Ended {
                id: piece.id,
                got: got.map_err(|error| error.raw_os_error().unwrap_or(0)),
            });
            self.ready.notify_one();
        }
    }
}

/// Reads until `into` is full or the file ends.
fn fill(file: &File, at: u64, into: &mut [u8]) -> io::Result<u32> {
    let mut got = 0;
    while got < into.len() {
        match read_at(file, at + got as u64, &mut into[got..]) {
            Ok(0) => break,
            Ok(n) => {
                got += n;
                // Only the end of the file is not on a page: a read from there
                // would be refused.
                if !got.is_multiple_of(PAGE) {
                    break;
                }
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(got as u32)
}

// SAFETY: a thread puts a piece in `ended` once it has let its pages go, and
// the drop waits for the threads.
unsafe impl System for Pool {
    fn limits(&self) -> Limits {
        Limits {
            gap: 2,
            most: (256 << 10) / PAGE as u32,
            depth: self.threads.len() as u32,
        }
    }

    unsafe fn start(&mut self, pieces: &[Piece]) {
        if pieces.is_empty() {
            return;
        }
        let mut work = self.files.work.lock().unwrap();
        work.pieces.extend(pieces);
        work.out += pieces.len();
        drop(work);
        for _ in pieces {
            self.files.some.notify_one();
        }
    }

    fn wait(&mut self, ended: &mut Vec<Ended>, block: bool) {
        let mut work = self.files.work.lock().unwrap();
        while block && !work.woken && work.ended.is_empty() {
            work = self.files.ready.wait(work).unwrap();
        }
        work.woken = false;
        let room = ended.capacity() - ended.len();
        let count = work.ended.len().min(room);
        ended.extend(work.ended.drain(..count));
        work.out -= count;
    }

    /// A read a thread is in cannot be called back; one that waits for a
    /// thread can.
    fn abort(&mut self) {
        let mut work = self.files.work.lock().unwrap();
        while let Some(piece) = work.pieces.pop_front() {
            work.ended.push_back(Ended {
                id: piece.id,
                got: Err(CANCELLED),
            });
        }
    }

    fn now(&self) -> u64 {
        self.epoch.elapsed().as_nanos() as u64
    }
}

#[cfg(unix)]
const CANCELLED: i32 = libc::ECANCELED;
#[cfg(windows)]
const CANCELLED: i32 = windows_sys::Win32::Foundation::ERROR_OPERATION_ABORTED as i32;

impl Drop for Pool {
    fn drop(&mut self) {
        // What is started is read to the end: its pages are given to it.
        if let Ok(mut work) = self.files.work.lock() {
            work.over = true;
        }
        self.files.some.notify_all();
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

#[cfg(unix)]
fn read_at(file: &File, at: u64, into: &mut [u8]) -> io::Result<usize> {
    std::os::unix::fs::FileExt::read_at(file, into, at)
}

/// Of one handle Windows does one read at a time: here it is only for the
/// tests.
#[cfg(windows)]
fn read_at(file: &File, at: u64, into: &mut [u8]) -> io::Result<usize> {
    match std::os::windows::fs::FileExt::seek_read(file, into, at) {
        // From the end of the file on.
        Err(error) if error.raw_os_error() == Some(38) => Ok(0),
        other => other,
    }
}

#[cfg(all(unix, not(miri)))]
use crate::os::open;

#[cfg(any(windows, miri))]
fn open(path: &Path) -> io::Result<File> {
    File::open(path)
}
