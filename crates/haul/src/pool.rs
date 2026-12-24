//! Reads by threads that wait for them, one each: for the systems with nothing
//! better, and where that is forbidden.

use std::collections::VecDeque;
use std::fs::File;
use std::io;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use crate::hauler::{Make, Parts};
use crate::plan::{Limits, PAGE, Piece};
use crate::store::Store;
use crate::sync::{self, Builder, Condvar, JoinHandle, Mutex, RwLock};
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

    fn shut(&self) {
        self.files.write().unwrap().clear();
    }

    fn name(&self) -> &'static str {
        "threads"
    }
}

pub(crate) fn system() -> io::Result<Parts> {
    Ok(threads(THREADS))
}

pub(crate) fn threads(count: u32) -> Parts {
    let files = Arc::new(Files::default());
    let door = files.clone();
    let make: Make = Box::new(move |store| Ok(Box::new(Pool::new(files, store, count)?)));
    (door, make)
}

impl Pool {
    fn new(files: Arc<Files>, store: &sync::Arc<Store>, count: u32) -> io::Result<Self> {
        {
            let mut work = files.work.lock().unwrap();
            work.pieces.reserve(count as usize);
            work.ended.reserve(count as usize);
        }
        let mut pool = Self {
            files,
            threads: Vec::new(),
            epoch: Instant::now(),
        };
        for _ in 0..count {
            let (files, store) = (pool.files.clone(), store.clone());
            let thread = Builder::new()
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
            let got = fill(into, |from, into| {
                read_at(&file, piece.at + from as u64, into)
            });
            work = self.work.lock().unwrap();
            work.ended.push_back(Ended {
                id: piece.id,
                got: got.map_err(|error| error.raw_os_error().unwrap_or(0)),
            });
            self.ready.notify_one();
        }
    }
}

/// Reads until `into` is full or the file ends: the system may give a read in
/// parts.
fn fill(
    into: &mut [u8],
    mut read: impl FnMut(usize, &mut [u8]) -> io::Result<usize>,
) -> io::Result<u32> {
    let mut got = 0;
    while got < into.len() {
        match read(got, &mut into[got..]) {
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
pub(crate) const CANCELLED: i32 = libc::ECANCELED;
#[cfg(windows)]
pub(crate) const CANCELLED: i32 = windows_sys::Win32::Foundation::ERROR_OPERATION_ABORTED as i32;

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

#[cfg(test)]
mod tests {
    use super::*;

    /// Requirement: a read given in parts, or stopped by a signal, goes on from
    /// where it is, and ends with the file or with the error.
    #[test]
    fn a_read_in_parts_is_one_read() {
        let file: Vec<u8> = (0..3 * PAGE + 100).map(|i| (i / 7) as u8).collect();
        for refused in [None, Some(2 * PAGE)] {
            let mut calls = 0;
            let mut into = vec![0; 5 * PAGE];
            let got = fill(&mut into, |from, into| {
                calls += 1;
                assert!(from.is_multiple_of(PAGE), "the disk refuses it");
                if calls % 2 == 1 {
                    return Err(io::ErrorKind::Interrupted.into());
                }
                if refused == Some(from) {
                    return Err(io::Error::from_raw_os_error(5));
                }
                let part = &file[from..file.len().min(from + PAGE)];
                into[..part.len()].copy_from_slice(part);
                Ok(part.len())
            });
            if refused.is_some() {
                assert_eq!(got.unwrap_err().raw_os_error(), Some(5));
            } else {
                assert_eq!(got.unwrap() as usize, file.len());
                assert_eq!(into[..file.len()], file);
            }
        }
    }

    /// Requirement: a file that ends with a page ends the read.
    #[test]
    fn a_read_ends_with_the_file() {
        let mut parts = [PAGE, 0].into_iter();
        let got = fill(&mut [0; 2 * PAGE], |_, _| Ok(parts.next().unwrap()));
        assert_eq!(got.unwrap() as usize, PAGE);
    }
}
