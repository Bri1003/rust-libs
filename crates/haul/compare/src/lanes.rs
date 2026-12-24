//! What the ways that have no queue of their own share: one, and memory a read
//! past the cache can go to.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::collections::VecDeque;
use std::fs::File;
use std::io;
use std::ops::{Deref, DerefMut};
use std::path::Path;
use std::ptr::NonNull;
use std::sync::{Condvar, Mutex};

use crate::harness::{Job, PAGE};

/// Jobs in, bytes out. The urgent first, or all in the order they came.
pub struct Lanes<B> {
    urgent_first: bool,
    jobs: Mutex<[VecDeque<Job>; 2]>,
    some_jobs: Condvar,
    ended: Mutex<VecDeque<(u64, B)>>,
    some_ended: Condvar,
}

impl<B> Lanes<B> {
    pub fn new(urgent_first: bool) -> Self {
        Self {
            urgent_first,
            jobs: Mutex::default(),
            some_jobs: Condvar::new(),
            ended: Mutex::default(),
            some_ended: Condvar::new(),
        }
    }

    pub fn submit(&self, jobs: &[Job]) {
        let mut lanes = self.jobs.lock().unwrap();
        for job in jobs {
            lanes[usize::from(!(job.urgent && self.urgent_first))].push_back(*job);
        }
        drop(lanes);
        if jobs.len() == 1 {
            self.some_jobs.notify_one();
        } else {
            self.some_jobs.notify_all();
        }
    }

    pub fn try_job(&self) -> Option<Job> {
        let mut lanes = self.jobs.lock().unwrap();
        lanes.iter_mut().find_map(VecDeque::pop_front)
    }

    pub fn job(&self) -> Job {
        let mut lanes = self.jobs.lock().unwrap();
        loop {
            if let Some(job) = lanes.iter_mut().find_map(VecDeque::pop_front) {
                return job;
            }
            lanes = self.some_jobs.wait(lanes).unwrap();
        }
    }

    pub fn end(&self, job: &Job, bytes: B) {
        self.ended.lock().unwrap().push_back((job.tag(), bytes));
        self.some_ended.notify_one();
    }

    pub fn next(&self) -> (u64, B) {
        let mut ended = self.ended.lock().unwrap();
        loop {
            if let Some(one) = ended.pop_front() {
                return one;
            }
            ended = self.some_ended.wait(ended).unwrap();
        }
    }
}

/// Pages of memory, used again.
pub struct Pages {
    at: NonNull<u8>,
    layout: Layout,
}

// SAFETY: it owns its memory.
unsafe impl Send for Pages {}
// SAFETY: as above.
unsafe impl Sync for Pages {}

impl Pages {
    pub fn new(bytes: usize) -> Self {
        let bytes = bytes.next_multiple_of(PAGE as usize);
        let layout = Layout::from_size_align(bytes, PAGE as usize).unwrap();
        // SAFETY: the length is not 0.
        let at = NonNull::new(unsafe { alloc_zeroed(layout) }).unwrap();
        Self { at, layout }
    }
}

impl Deref for Pages {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        // SAFETY: its own memory, zeroed at first.
        unsafe { std::slice::from_raw_parts(self.at.as_ptr(), self.layout.size()) }
    }
}

impl DerefMut for Pages {
    fn deref_mut(&mut self) -> &mut [u8] {
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts_mut(self.at.as_ptr(), self.layout.size()) }
    }
}

impl Drop for Pages {
    fn drop(&mut self) {
        // SAFETY: allocated with this layout.
        unsafe { dealloc(self.at.as_ptr(), self.layout) };
    }
}

/// Buffers nobody is using.
#[derive(Default)]
pub struct Spare(Mutex<Vec<Pages>>);

impl Spare {
    pub fn take(&self, bytes: u32) -> Pages {
        let one = self.0.lock().unwrap().pop();
        one.unwrap_or_else(|| Pages::new(bytes as usize))
    }

    pub fn give(&self, pages: Pages) {
        self.0.lock().unwrap().push(pages);
    }
}

/// Opens a file past the cache of the system.
pub fn open_direct(path: &Path) -> io::Result<File> {
    let mut how = File::options();
    how.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        use windows_sys::Win32::Storage::FileSystem::FILE_FLAG_NO_BUFFERING;
        how.custom_flags(FILE_FLAG_NO_BUFFERING);
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        how.custom_flags(libc::O_DIRECT);
    }
    how.open(path)
}

/// Has the system keep the start of a file.
pub fn remember(path: &Path, bytes: u64) {
    let file = File::open(path).unwrap();
    let mut part = vec![0; 1 << 20];
    for at in (0..bytes).step_by(part.len()) {
        read_at(&file, at, &mut part).unwrap();
    }
}

/// Has the system forget what it keeps of a file: on Windows it does when a file
/// is opened past the cache, and nobody has it open otherwise.
pub fn forget(path: &Path) -> io::Result<()> {
    let file = open_direct(path)?;
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: it takes numbers.
        unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
    }
    drop(file);
    Ok(())
}

pub fn read_at(file: &File, at: u64, into: &mut [u8]) -> io::Result<()> {
    #[cfg(windows)]
    let got = std::os::windows::fs::FileExt::seek_read(file, into, at)?;
    #[cfg(unix)]
    let got = std::os::unix::fs::FileExt::read_at(file, into, at)?;
    assert_eq!(got, into.len());
    Ok(())
}
