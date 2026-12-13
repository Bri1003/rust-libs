//! What the tests that end threads where they are have in common.

use std::alloc::{GlobalAlloc, Layout};
use std::os::windows::io::AsRawHandle;
use std::thread::JoinHandle;

use hold::Hold;
use windows_sys::Win32::System::Threading::{INFINITE, TerminateThread, WaitForSingleObject};

/// Takes a block, grows it to three times the size and gives it back.
pub fn keeps_its_bytes(size: usize, align: usize) {
    let layout = Layout::from_size_align(size, align).unwrap();
    let grown = Layout::from_size_align(size * 3, align).unwrap();
    // SAFETY: non-zero sizes; the block is resized and given back with the
    // layout it has then.
    unsafe {
        let at = Hold.alloc_zeroed(layout);
        assert!(!at.is_null() && (at as usize).is_multiple_of(align));
        assert_eq!(at.add(size - 1).read(), 0);
        at.write_bytes(7, size);
        let at = Hold.realloc(at, layout, grown.size());
        assert!(!at.is_null() && (at as usize).is_multiple_of(align));
        assert_eq!(at.add(size - 1).read(), 7);
        Hold.dealloc(at, grown);
    }
}

/// Ends the threads where they are.
pub fn end(threads: &[JoinHandle<()>]) {
    for t in threads {
        let handle = t.as_raw_handle().cast();
        // SAFETY: a thread of the test, which runs only the test's code;
        // ending it where it is is what is being tried.
        unsafe {
            TerminateThread(handle, 0);
            WaitForSingleObject(handle, INFINITE);
        }
    }
}
