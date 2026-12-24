//! A completion port and nothing else: one thread, so many reads at a time.

use std::fs::File;
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::path::Path;
use std::ptr;
use std::sync::Mutex;

use windows_sys::Win32::Foundation::{ERROR_IO_PENDING, GetLastError};
use windows_sys::Win32::Storage::FileSystem::{
    FILE_FLAG_NO_BUFFERING, FILE_FLAG_OVERLAPPED, ReadFile,
};
use windows_sys::Win32::System::IO::{
    CreateIoCompletionPort, GetQueuedCompletionStatusEx, OVERLAPPED, OVERLAPPED_ENTRY,
};
use windows_sys::Win32::System::Threading::INFINITE;

use crate::harness::{Job, Reader};
use crate::lanes::{Lanes, Pages};

pub struct Port {
    lanes: Lanes<()>,
    file: File,
    port: OwnedHandle,
    reads: Mutex<Reads>,
}

struct Reads {
    /// Where each is stays the same: the system writes there.
    all: Vec<One>,
    free: Vec<usize>,
    ended: Vec<usize>,
}

struct One {
    system: OVERLAPPED,
    job: Job,
    pages: Pages,
}

// SAFETY: the pointers in it are the system's, which has no thread for them.
unsafe impl Send for Reads {}

impl Port {
    pub fn new(path: &Path, depth: usize, len: u32) -> Self {
        let file = File::options()
            .read(true)
            .custom_flags(FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED)
            .open(path)
            .unwrap();
        // SAFETY: an open file; the port is new, and of nobody else.
        let port = unsafe {
            let port = CreateIoCompletionPort(file.as_raw_handle(), ptr::null_mut(), 0, 1);
            assert!(!port.is_null());
            OwnedHandle::from_raw_handle(port)
        };
        let one = |_| {
            let job = Job {
                at: 0,
                len,
                urgent: false,
            };
            One {
                system: OVERLAPPED::default(),
                job,
                pages: Pages::new(len as usize),
            }
        };
        Self {
            lanes: Lanes::new(true),
            file,
            port,
            reads: Mutex::new(Reads {
                all: (0..depth).map(one).collect(),
                free: (0..depth).collect(),
                ended: Vec::new(),
            }),
        }
    }

    fn start(&self, reads: &mut Reads, job: Job) {
        let id = reads.free.pop().unwrap();
        let one = &mut reads.all[id];
        one.job = job;
        one.system = OVERLAPPED::default();
        one.system.Anonymous.Anonymous.Offset = job.at as u32;
        one.system.Anonymous.Anonymous.OffsetHigh = (job.at >> 32) as u32;
        // SAFETY: what it writes to stays where it is until the process ends.
        unsafe {
            let to = one.pages.as_mut_ptr();
            let system = &raw mut one.system;
            let done = ReadFile(
                self.file.as_raw_handle(),
                to,
                job.len,
                ptr::null_mut(),
                system,
            );
            assert!(done != 0 || GetLastError() == ERROR_IO_PENDING);
        }
    }
}

impl Reader for Port {
    fn submit(&self, jobs: &[Job]) {
        self.lanes.submit(jobs);
    }

    fn next(&self, look: &mut dyn FnMut(&[u8])) -> u64 {
        let mut reads = self.reads.lock().unwrap();
        loop {
            while !reads.free.is_empty()
                && let Some(job) = self.lanes.try_job()
            {
                self.start(&mut reads, job);
            }
            if let Some(id) = reads.ended.pop() {
                reads.free.push(id);
                let one = &reads.all[id];
                look(&one.pages[..one.job.len as usize]);
                return one.job.tag();
            }
            if reads.free.len() == reads.all.len() {
                let job = self.lanes.job();
                self.start(&mut reads, job);
            }
            let mut entries = [OVERLAPPED_ENTRY::default(); 64];
            let mut count = 0;
            // SAFETY: there is room for so many entries.
            let some = unsafe {
                GetQueuedCompletionStatusEx(
                    self.port.as_raw_handle(),
                    entries.as_mut_ptr(),
                    entries.len() as u32,
                    &raw mut count,
                    INFINITE,
                    0,
                )
            };
            assert_ne!(some, 0);
            for entry in &entries[..count as usize] {
                assert_eq!(entry.Internal, 0, "a read failed");
                let first = reads.all.as_ptr().addr();
                let id = (entry.lpOverlapped.addr() - first) / size_of::<One>();
                reads.ended.push(id);
            }
        }
    }
}
