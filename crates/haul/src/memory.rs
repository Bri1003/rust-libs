//! The memory of the arena, from the system: whole pages, zeroed, that no heap
//! of the process is in.

use std::io;
use std::ptr::NonNull;

use crate::plan::PAGE;

#[derive(Debug)]
pub(crate) struct Memory {
    at: NonNull<u8>,
    bytes: usize,
}

// SAFETY: it is an address and a length; who may touch what is there is up to
// whoever has the memory.
unsafe impl Send for Memory {}
// SAFETY: as above.
unsafe impl Sync for Memory {}

impl Memory {
    pub(crate) fn new(pages: u32) -> io::Result<Self> {
        let bytes = (pages as usize)
            .checked_mul(PAGE)
            .filter(|bytes| *bytes > 0 && isize::try_from(*bytes).is_ok())
            .ok_or(io::ErrorKind::InvalidInput)?;
        let at = NonNull::new(imp::take(bytes)).ok_or_else(imp::why)?;
        Ok(Self { at, bytes })
    }

    pub(crate) fn as_ptr(&self) -> NonNull<u8> {
        self.at
    }

    pub(crate) fn len(&self) -> usize {
        self.bytes
    }

    #[cfg(test)]
    pub(crate) fn guard(&self) -> Guard {
        Guard(self.at)
    }
}

/// Shuts pages of a [`Memory`] in the tests, to the process and to the system
/// that would write there for it.
#[cfg(test)]
pub(crate) struct Guard(NonNull<u8>);

// SAFETY: an address; see `shut`.
#[cfg(test)]
unsafe impl Send for Guard {}

#[cfg(test)]
impl Guard {
    /// # Safety
    /// Pages of the memory, which is still there, that nobody uses.
    pub(crate) unsafe fn shut(&self, first: u32, pages: u32, shut: bool) {
        // SAFETY: by the caller.
        unsafe {
            let at = self.0.as_ptr().add(first as usize * PAGE);
            imp::shut(at, pages as usize * PAGE, shut);
        }
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        // SAFETY: taken with this length, and given back once.
        unsafe { imp::give(self.at.as_ptr(), self.bytes) };
    }
}

#[cfg(all(windows, not(miri)))]
mod imp {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };

    pub(super) fn take(bytes: usize) -> *mut u8 {
        // SAFETY: new memory, nothing of the process is touched.
        unsafe {
            VirtualAlloc(
                std::ptr::null(),
                bytes,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        }
        .cast()
    }

    pub(super) fn why() -> std::io::Error {
        std::io::Error::last_os_error()
    }

    /// # Safety
    /// `at` came from [`take`], and nothing uses it.
    pub(super) unsafe fn give(at: *mut u8, _bytes: usize) {
        // SAFETY: by the caller.
        unsafe { VirtualFree(at.cast(), 0, MEM_RELEASE) };
    }

    /// # Safety
    /// As [`super::Guard::shut`].
    #[cfg(test)]
    pub(super) unsafe fn shut(at: *mut u8, bytes: usize, shut: bool) {
        use windows_sys::Win32::System::Memory::{PAGE_NOACCESS, VirtualProtect};
        let how = if shut { PAGE_NOACCESS } else { PAGE_READWRITE };
        let mut was = 0;
        // SAFETY: by the caller.
        let done = unsafe { VirtualProtect(at.cast(), bytes, how, &raw mut was) };
        assert_ne!(done, 0, "{}", std::io::Error::last_os_error());
    }
}

#[cfg(all(unix, not(miri)))]
mod imp {
    use libc::{MAP_ANON, MAP_FAILED, MAP_PRIVATE, PROT_READ, PROT_WRITE};

    pub(super) fn take(bytes: usize) -> *mut u8 {
        // SAFETY: new memory, nothing of the process is touched.
        let at = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                bytes,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANON,
                -1,
                0,
            )
        };
        if at == MAP_FAILED {
            return std::ptr::null_mut();
        }
        at.cast()
    }

    pub(super) fn why() -> std::io::Error {
        std::io::Error::last_os_error()
    }

    /// # Safety
    /// `at` came from [`take`] with this length, and nothing uses it.
    pub(super) unsafe fn give(at: *mut u8, bytes: usize) {
        // SAFETY: by the caller.
        unsafe { libc::munmap(at.cast(), bytes) };
    }

    /// # Safety
    /// As [`super::Guard::shut`].
    #[cfg(test)]
    pub(super) unsafe fn shut(at: *mut u8, bytes: usize, shut: bool) {
        // Pages of the system longer than ours are left as they are.
        // SAFETY: `sysconf` has no conditions.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        if page != super::PAGE {
            return;
        }
        let how = if shut { 0 } else { PROT_READ | PROT_WRITE };
        // SAFETY: by the caller.
        let done = unsafe { libc::mprotect(at.cast(), bytes, how) };
        assert_eq!(done, 0, "{}", std::io::Error::last_os_error());
    }
}

/// Miri knows no system call for it.
#[cfg(miri)]
mod imp {
    use std::alloc::{Layout, alloc_zeroed, dealloc};

    fn layout(bytes: usize) -> Layout {
        Layout::from_size_align(bytes, super::PAGE).expect("checked by the caller")
    }

    pub(super) fn take(bytes: usize) -> *mut u8 {
        // SAFETY: the length is not 0.
        unsafe { alloc_zeroed(layout(bytes)) }
    }

    pub(super) fn why() -> std::io::Error {
        std::io::ErrorKind::OutOfMemory.into()
    }

    /// # Safety
    /// `at` came from [`take`] with this length, and nothing uses it.
    pub(super) unsafe fn give(at: *mut u8, bytes: usize) {
        // SAFETY: by the caller.
        unsafe { dealloc(at, layout(bytes)) };
    }

    /// # Safety
    /// As [`super::Guard::shut`].
    #[cfg(test)]
    pub(super) unsafe fn shut(_at: *mut u8, _bytes: usize, _shut: bool) {}
}
