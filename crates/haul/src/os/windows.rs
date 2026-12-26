//! Reads past the system's cache whose end comes to a completion port.

use std::cell::UnsafeCell;
use std::fs::{File, OpenOptions};
use std::io;
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::path::Path;
use std::ptr;
use std::sync::Arc;
use std::time::{Duration, Instant};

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
use windows_sys::Win32::System::Threading::{
    GetCurrentThread, INFINITE, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
};
use windows_sys::Win32::System::WindowsProgramming::{
    FILE_SKIP_COMPLETION_PORT_ON_SUCCESS, FILE_SKIP_SET_EVENT_ON_HANDLE,
};

use crate::hauler::{Make, Parts};
use crate::plan::{Limits, PAGE, Piece};
use crate::shelf::Shelf;
use crate::store::Store;
use crate::system::{Door, Ended, System};

/// Reads the system has at a time: enough for small ones on the quickest disks.
const DEPTH: u32 = 512;

/// Ends told by one call.
const TAKEN: usize = 64;

pub(crate) struct Files {
    files: Shelf<File>,
    port: OwnedHandle,
}

fn open(path: &Path, flags: u32) -> io::Result<File> {
    OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_OVERLAPPED | flags)
        .open(path)
}

/// What `open` gives with the flag to go past the cache, or without where that
/// is refused: some disks of a network cannot do it.
fn past_cache<T>(mut open: impl FnMut(u32) -> io::Result<T>) -> io::Result<T> {
    match open(FILE_FLAG_NO_BUFFERING) {
        Err(error) if error.raw_os_error() == Some(ERROR_INVALID_PARAMETER as i32) => open(0),
        other => other,
    }
}

/// Calls until it is done: what the system has no memory for now it may have
/// in a while.
fn insist(mut call: impl FnMut() -> bool) {
    while !call() {
        std::thread::sleep(Duration::from_millis(1));
    }
}

impl Files {
    fn new() -> io::Result<Arc<Self>> {
        // SAFETY: the call makes a new port, which is of nobody else.
        let port = unsafe {
            let port = CreateIoCompletionPort(INVALID_HANDLE_VALUE, ptr::null_mut(), 0, 1);
            if port.is_null() {
                return Err(io::Error::last_os_error());
            }
            OwnedHandle::from_raw_handle(port)
        };
        let files = Shelf::default();
        Ok(Arc::new(Self { files, port }))
    }

    fn add(&self, file: File) -> io::Result<u32> {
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
        Ok(self.files.put(file))
    }
}

impl Door for Files {
    fn open(&self, path: &Path, cached: bool) -> io::Result<u32> {
        self.add(if cached {
            open(path, 0)?
        } else {
            past_cache(|flags| open(path, flags))?
        })
    }

    fn close(&self, file: u32) {
        self.files.close(file);
    }

    fn close_all(&self) {
        self.files.close_all();
    }

    fn wake(&self) {
        let port = self.port.as_raw_handle();
        // SAFETY: the port is open, and nothing names any memory: it fails only
        // when the system has none for it.
        insist(|| unsafe { PostQueuedCompletionStatus(port, 0, 0, ptr::null_mut()) } != 0);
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
    let files = Files::new()?;
    let door = files.clone();
    let make: Make = Box::new(move |store| {
        go_before_others();
        Ok(Box::new(Port::new(files, store.clone())))
    });
    Ok((door, make))
}

/// Has this thread, the only one that starts reads, run as soon as there is something
/// for it. Else, where every processor is busy, it waits for the turn of another thread
/// to end at each wake, and all that is read waits with it: with 4 of them busy, 400
/// reads of 140 KiB from the cache took 45 ms, and 22 like this. It takes little from
/// the others with what comes from the disk; what is in the cache of the system it copies
/// within the call, and it may have a processor for as long as there is some to read. If
/// it is refused nothing breaks.
fn go_before_others() {
    // SAFETY: the handle is always the one of the thread that calls.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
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
    fn new(files: Arc<Files>, store: Arc<Store>) -> Self {
        Self {
            files,
            store,
            reads: (0..DEPTH).map(|_| UnsafeCell::default()).collect(),
            out: 0,
            over: Vec::with_capacity(DEPTH as usize),
            epoch: Instant::now(),
        }
    }

    /// Adds to `ended` what the port has to tell, as far as there is room; waits
    /// for something so many nanoseconds. True if there may be more.
    fn take(&mut self, ended: &mut Vec<Ended>, most: u64) -> bool {
        let millis = if most == u64::MAX {
            INFINITE
        } else {
            // Less than one is one, not none.
            most.div_ceil(1_000_000).min(u64::from(INFINITE - 1)) as u32
        };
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
                millis,
                0,
            )
        };
        // In some time nothing may happen; for ever, only a port that is broken
        // gives nothing.
        let broken = some == 0 && millis == INFINITE;
        assert!(!broken, "{}", io::Error::last_os_error());
        let count = if some == 0 { 0 } else { count as usize };
        for entry in &entries[..count] {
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
        count == room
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
        let files = self.files.files.open();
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
                    files.get(piece.file).as_raw_handle(),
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

    fn wait(&mut self, ended: &mut Vec<Ended>, most: u64) {
        let room = ended.capacity() - ended.len();
        ended.extend(self.over.drain(..room.min(self.over.len())));
        let mut most = if ended.is_empty() { most } else { 0 };
        while ended.len() < ended.capacity() && self.take(ended, most) {
            most = 0;
        }
    }

    fn abort(&mut self) {
        for file in self.files.files.open().iter() {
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
            self.take(&mut ended, u64::MAX);
            ended.clear();
        }
        std::mem::forget(or_abort);
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use windows_sys::Win32::Foundation::ERROR_OPERATION_ABORTED;
    use windows_sys::Win32::Storage::FileSystem::PIPE_ACCESS_OUTBOUND;
    use windows_sys::Win32::System::Pipes::{CreateNamedPipeW, PIPE_TYPE_BYTE};
    use windows_sys::Win32::System::Threading::GetThreadPriority;

    use super::*;
    use crate::memory::Memory;
    use crate::tests::soon;

    static PIPES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

    /// Both ends of a pipe: of the files a test can make, the one whose reads
    /// are over at once, if there is something in it.
    fn pipe() -> (File, File) {
        let one = PIPES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let name = format!(r"\\.\pipe\haul-test-{}-{one}", std::process::id());
        let wide: Vec<u16> = name.encode_utf16().chain([0]).collect();
        let (ends, room) = (1, 1 << 16);
        // SAFETY: the name ends with a zero, and the pipe is of nobody else.
        let into = unsafe {
            let how = PIPE_ACCESS_OUTBOUND;
            let pipe = CreateNamedPipeW(
                wide.as_ptr(),
                how,
                PIPE_TYPE_BYTE,
                ends,
                room,
                room,
                0,
                ptr::null(),
            );
            assert_ne!(pipe, INVALID_HANDLE_VALUE);
            File::from_raw_handle(pipe)
        };
        (into, open(name.as_ref(), 0).unwrap())
    }

    /// A port with a read that nothing will end but a call back, and the other end
    /// of its pipe.
    fn pending() -> (File, Port) {
        let files = Files::new().unwrap();
        let (into, out) = pipe();
        let file = files.add(out).unwrap();
        let store = Arc::new(Store::new(Memory::new(1).unwrap(), Box::new(|| ())));
        let mut port = Port::new(files, store);
        let piece = Piece {
            id: 0,
            file,
            at: 0,
            len: PAGE as u32,
            page: 0,
        };
        // SAFETY: the page is in the memory, and nobody else has it.
        unsafe { port.start(&[piece]) };
        assert_eq!((port.out, port.over.len()), (1, 0));
        (into, port)
    }

    /// Requirement: where all processors are busy the thread that reads does not wait for
    /// its turn after those that are only at work, whoever made the hauler.
    #[test]
    fn the_thread_that_reads_goes_before_the_others() {
        // SAFETY: the handle is always the one of the thread that calls.
        let priority = || unsafe { GetThreadPriority(GetCurrentThread()) };
        let before = priority();
        let (_door, make) = system().unwrap();
        let reads = std::thread::spawn(move || {
            let store = Arc::new(Store::new(Memory::new(1).unwrap(), Box::new(|| ())));
            let _port = make(&store).unwrap();
            priority()
        });
        assert_eq!(reads.join().unwrap(), THREAD_PRIORITY_ABOVE_NORMAL);
        assert_eq!(priority(), before);
    }

    /// Requirement: what is called back ends, though the system would not have
    /// ended it; and until then a wait ends when it said.
    #[test]
    fn a_read_called_back_ends() {
        soon(|| {
            let (_into, mut port) = pending();
            let mut ended = Vec::with_capacity(1);
            port.wait(&mut ended, 0);
            port.wait(&mut ended, 20_000_000);
            assert!(ended.is_empty());
            port.abort();
            port.wait(&mut ended, u64::MAX);
            let got = Err(ERROR_OPERATION_ABORTED as i32);
            assert_eq!(ended, [Ended { id: 0, got }]);
        });
    }

    /// Requirement: the drop of the port calls back the reads it waits for.
    #[test]
    fn a_drop_does_not_wait_for_who_never_ends() {
        soon(|| {
            // Were it gone, the read would end.
            let (_into, port) = pending();
            drop(port);
        });
    }

    /// Requirement: a file that cannot be read past the cache is read through it,
    /// and any other error is told.
    #[test]
    fn where_the_cache_is_needed_it_is_used() {
        for (code, whole) in [(ERROR_INVALID_PARAMETER, Ok(0)), (5, Err(Some(5)))] {
            let got = past_cache(|flags| match flags {
                0 => Ok(flags),
                _ => Err(io::Error::from_raw_os_error(code as i32)),
            });
            assert_eq!(got.map_err(|error| error.raw_os_error()), whole);
        }
        assert_eq!(past_cache(Ok).unwrap(), FILE_FLAG_NO_BUFFERING);
    }

    /// Requirement: a file is read past the cache, which asks for whole sectors, or
    /// through it if it was opened for that.
    #[test]
    fn a_file_is_read_as_it_was_opened() {
        let path = std::env::temp_dir().join(format!("haul-ways-{}", std::process::id()));
        std::fs::write(&path, [3; PAGE]).unwrap();
        let files = Files::new().unwrap();
        let opened = [false, true].map(|cached| files.open(&path, cached).unwrap());
        let store = Arc::new(Store::new(Memory::new(2).unwrap(), Box::new(|| ())));
        let mut port = Port::new(files, store);
        let piece = |id: u32| Piece {
            id,
            file: opened[id as usize],
            at: 1,
            len: PAGE as u32,
            page: id,
        };
        // SAFETY: the pages are in the memory, and nobody else has them.
        unsafe { port.start(&[piece(0), piece(1)]) };
        let mut ended = Vec::with_capacity(2);
        while ended.len() < 2 {
            port.wait(&mut ended, u64::MAX);
        }
        ended.sort_unstable_by_key(|ended| ended.id);
        let got = [ended[0].got, ended[1].got];
        let refused = Err(ERROR_INVALID_PARAMETER as i32);
        assert_eq!(got, [refused, Ok(PAGE as u32 - 1)]);
        std::fs::remove_file(&path).unwrap();
    }

    /// Requirement: a call the system has no memory for is made again.
    #[test]
    fn a_call_is_not_lost() {
        let mut left = 3;
        insist(|| {
            left -= 1;
            left == 0
        });
        assert_eq!(left, 0);
    }

    /// Requirement: reads that are over within their own call, with their bytes
    /// or refused, are told like the others.
    #[test]
    fn reads_over_within_their_call_are_told() {
        let path = std::env::temp_dir().join(format!("haul-over-{}", std::process::id()));
        std::fs::write(&path, [3; PAGE]).unwrap();
        let files = Files::new().unwrap();
        let (mut into, out) = pipe();
        into.write_all(&[[1; PAGE], [2; PAGE]].concat()).unwrap();
        let (out, file) = (files.add(out).unwrap(), files.open(&path, false).unwrap());
        let store = Arc::new(Store::new(Memory::new(4).unwrap(), Box::new(|| ())));
        let mut port = Port::new(files, store.clone());
        // Past the cache a read starts where a sector does.
        let pieces = [(out, 0), (out, 0), (file, 1), (file, 0)];
        let pieces: Vec<Piece> = (0..)
            .zip(pieces)
            .map(|(id, (file, at))| Piece {
                id,
                file,
                at,
                len: PAGE as u32,
                page: id,
            })
            .collect();
        // SAFETY: the pages are in the memory, and nobody else has them.
        unsafe { port.start(&pieces) };
        assert!(port.over.len() >= 3);

        let mut got = [None; 4];
        for _ in 0..4 {
            let mut ended = Vec::with_capacity(1);
            port.wait(&mut ended, u64::MAX);
            let ended = ended[0];
            assert_eq!(got[ended.id as usize].replace(ended.got), None);
        }
        let whole = Some(Ok(PAGE as u32));
        let refused = Some(Err(ERROR_INVALID_PARAMETER as i32));
        assert_eq!(got, [whole, whole, refused, whole]);
        drop(port);
        // SAFETY: the memory of the store, which nobody has now.
        let bytes = unsafe { std::slice::from_raw_parts(store.as_ptr().as_ptr(), store.len()) };
        assert!(bytes == [[1; PAGE], [2; PAGE], [0; PAGE], [3; PAGE]].concat());
        std::fs::remove_file(&path).unwrap();
    }
}
