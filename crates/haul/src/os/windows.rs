//! Reads past the system's cache whose end comes to a completion port.

use std::cell::UnsafeCell;
use std::fs::{File, OpenOptions};
use std::io;
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::path::Path;
use std::ptr;
use std::sync::{Arc, RwLock};
use std::time::Instant;

use windows_sys::Win32::Foundation::{
    ERROR_HANDLE_EOF, ERROR_INVALID_PARAMETER, ERROR_IO_PENDING, INVALID_HANDLE_VALUE,
    RtlNtStatusToDosError, STATUS_SUCCESS,
};
use windows_sys::Win32::Storage::FileSystem::{
    FILE_FLAG_NO_BUFFERING, FILE_FLAG_OVERLAPPED, ReadFile, SetFileCompletionNotificationModes,
};
use windows_sys::Win32::System::IO::{
    CancelIoEx, CreateIoCompletionPort, GetQueuedCompletionStatusEx, OVERLAPPED, OVERLAPPED_0,
    OVERLAPPED_0_0, OVERLAPPED_ENTRY, PostQueuedCompletionStatus,
};
use windows_sys::Win32::System::Threading::INFINITE;
use windows_sys::Win32::System::WindowsProgramming::{
    FILE_SKIP_COMPLETION_PORT_ON_SUCCESS, FILE_SKIP_SET_EVENT_ON_HANDLE,
};

use crate::hauler::{Make, Parts};
use crate::plan::{Limits, PAGE, Piece};
use crate::store::Store;
use crate::system::{Door, Ended, System};

/// Reads the system has at a time: enough for small ones on the quickest disks.
const DEPTH: u32 = 512;

/// Ends told by one call.
const TAKEN: usize = 64;

pub(crate) struct Files {
    files: RwLock<Vec<File>>,
    port: OwnedHandle,
}

impl Door for Files {
    fn open(&self, path: &Path) -> io::Result<u32> {
        let with = |flags| {
            OpenOptions::new()
                .read(true)
                .custom_flags(FILE_FLAG_OVERLAPPED | flags)
                .open(path)
        };
        let file = match with(FILE_FLAG_NO_BUFFERING) {
            // Some disks of a network cannot do without the cache.
            Err(error) if error.raw_os_error() == Some(ERROR_INVALID_PARAMETER as i32) => with(0),
            other => other,
        }?;
        // A read that is over within its own call sends nothing to the port, and
        // none sets the event of the file.
        let quiet = FILE_SKIP_COMPLETION_PORT_ON_SUCCESS | FILE_SKIP_SET_EVENT_ON_HANDLE;
        let handle = file.as_raw_handle();
        // SAFETY: both handles are open.
        unsafe {
            if CreateIoCompletionPort(handle, self.port.as_raw_handle(), 0, 0).is_null()
                || SetFileCompletionNotificationModes(handle, quiet as u8) == 0
            {
                return Err(io::Error::last_os_error());
            }
        }
        let mut files = self.files.write().unwrap();
        files.push(file);
        Ok(files.len() as u32 - 1)
    }

    fn wake(&self) {
        // SAFETY: the port is open, and nothing names any memory. It fails only
        // when the system has no memory for it.
        let sent =
            unsafe { PostQueuedCompletionStatus(self.port.as_raw_handle(), 0, 0, ptr::null_mut()) };
        assert_ne!(sent, 0, "{}", io::Error::last_os_error());
    }

    fn shut(&self) {
        self.files.write().unwrap().clear();
    }

    fn name(&self) -> &'static str {
        "completion port"
    }
}

struct Port {
    files: Arc<Files>,
    store: Arc<Store>,
    /// By the number of the piece: the system writes in one until its read ends.
    reads: Box<[UnsafeCell<OVERLAPPED>]>,
    /// Reads whose end the port has still to tell.
    out: u32,
    /// Those that were over within their own call.
    over: Vec<Ended>,
    epoch: Instant,
}

pub(crate) fn system() -> io::Result<Parts> {
    // SAFETY: the call makes a new port, which is of nobody else.
    let port = unsafe {
        let port = CreateIoCompletionPort(INVALID_HANDLE_VALUE, ptr::null_mut(), 0, 1);
        if port.is_null() {
            return Err(io::Error::last_os_error());
        }
        OwnedHandle::from_raw_handle(port)
    };
    let files = Arc::new(Files {
        files: RwLock::default(),
        port,
    });
    let door = files.clone();
    let make: Make = Box::new(move |store| {
        Ok(Box::new(Port {
            files,
            store: store.clone(),
            reads: (0..DEPTH).map(|_| UnsafeCell::default()).collect(),
            out: 0,
            over: Vec::with_capacity(DEPTH as usize),
            epoch: Instant::now(),
        }))
    });
    Ok((door, make))
}

/// What a read gave. Past the end of the file there is nothing, which is not an
/// error here.
fn outcome(code: u32) -> Result<u32, i32> {
    if code == ERROR_HANDLE_EOF {
        Ok(0)
    } else {
        Err(code as i32)
    }
}

impl Port {
    /// Adds to `ended` what the port has to tell, as far as there is room; waits
    /// for something if `block`.
    fn take(&mut self, ended: &mut Vec<Ended>, block: bool) {
        let mut entries = [OVERLAPPED_ENTRY::default(); TAKEN];
        let room = (ended.capacity() - ended.len()).min(TAKEN);
        let mut count = 0;
        // SAFETY: there is room for so many entries.
        let some = unsafe {
            GetQueuedCompletionStatusEx(
                self.files.port.as_raw_handle(),
                entries.as_mut_ptr(),
                room as u32,
                &raw mut count,
                if block { INFINITE } else { 0 },
                0,
            )
        };
        // Without waiting there may be nothing; with it, only a port that is
        // broken gives none.
        assert!(some != 0 || !block, "{}", io::Error::last_os_error());
        for entry in &entries[..if some == 0 { 0 } else { count as usize }] {
            let read = entry
                .lpOverlapped
                .cast_const()
                .cast::<UnsafeCell<OVERLAPPED>>();
            if read.is_null() {
                // Somebody called.
                continue;
            }
            // SAFETY: the system gives back what it was given: one of these.
            let id = unsafe { read.offset_from(self.reads.as_ptr()) } as u32;
            // SAFETY: the read has ended, and the system is done with it.
            let status = unsafe { (*entry.lpOverlapped).Internal } as i32;
            let got = if status == STATUS_SUCCESS {
                Ok(entry.dwNumberOfBytesTransferred)
            } else {
                // SAFETY: a number for another.
                outcome(unsafe { RtlNtStatusToDosError(status) })
            };
            self.out -= 1;
            ended.push(Ended { id, got });
        }
    }
}

// SAFETY: a piece is in `ended` once the port has told its end, or its call
// ended it; the drop waits for all.
unsafe impl System for Port {
    fn limits(&self) -> Limits {
        Limits {
            gap: 2,
            most: (256 << 10) / PAGE as u32,
            depth: DEPTH,
        }
    }

    unsafe fn start(&mut self, pieces: &[Piece]) {
        if pieces.is_empty() {
            return;
        }
        let files = self.files.files.read().unwrap();
        for piece in pieces {
            let read = self.reads[piece.id as usize].get();
            let at = OVERLAPPED_0_0 {
                Offset: piece.at as u32,
                OffsetHigh: (piece.at >> 32) as u32,
            };
            // SAFETY: no read has this number now, so the system does not look
            // at it. The pages are of the piece until it ends, by the caller;
            // they and what tells of the read are there until then, since the
            // drop waits.
            let done = unsafe {
                *read = OVERLAPPED {
                    Anonymous: OVERLAPPED_0 { Anonymous: at },
                    ..OVERLAPPED::default()
                };
                let to = self.store.as_ptr().as_ptr();
                ReadFile(
                    files[piece.file as usize].as_raw_handle(),
                    to.add(piece.page as usize * PAGE),
                    piece.len,
                    ptr::null_mut(),
                    read,
                )
            };
            let got = if done != 0 {
                // SAFETY: the read is over, and the port will say nothing of it.
                Ok(unsafe { (*read).InternalHigh } as u32)
            } else {
                let error = io::Error::last_os_error().raw_os_error().unwrap_or(0);
                if error == ERROR_IO_PENDING as i32 {
                    self.out += 1;
                    continue;
                }
                // Refused: the port will say nothing of it either.
                outcome(error as u32)
            };
            self.over.push(Ended { id: piece.id, got });
        }
    }

    fn wait(&mut self, ended: &mut Vec<Ended>, block: bool) {
        let room = ended.capacity() - ended.len();
        ended.extend(self.over.drain(..room.min(self.over.len())));
        if ended.len() < ended.capacity() {
            self.take(ended, block && ended.is_empty());
        }
    }

    fn abort(&mut self) {
        for file in &*self.files.files.read().unwrap() {
            // SAFETY: an open handle; without a read, all those of the file. If
            // there are none it fails, and nothing is to be done.
            unsafe { CancelIoEx(file.as_raw_handle(), ptr::null()) };
        }
    }

    fn now(&self) -> u64 {
        self.epoch.elapsed().as_nanos() as u64
    }
}

impl Drop for Port {
    fn drop(&mut self) {
        let or_abort = super::OrAbort;
        if self.out > 0 {
            self.abort();
        }
        let mut ended = Vec::with_capacity(TAKEN);
        while self.out > 0 {
            self.take(&mut ended, true);
            ended.clear();
        }
        std::mem::forget(or_abort);
    }
}
