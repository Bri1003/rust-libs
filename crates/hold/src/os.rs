//! Memory from the system: address space reserved, memory made in it, taken
//! back and the whole given up. Nothing here goes by a heap of the process,
//! whose locks a thread ended where it is would leave taken.

/// The page the memory is counted and made by.
pub(crate) const PAGE: usize = 4 << 10;

/// Every reservation starts at a multiple of this and is as long as one, and
/// so is the memory taken back: the granularity of Windows, and at least a
/// page of every other system.
pub(crate) const GRAIN: usize = 64 << 10;

/// What is reserved has memory at once, and none of it can be taken back: see
/// the last of the modules below.
pub(crate) const RESERVED_IS_MADE: bool = cfg!(any(miri, not(any(windows, unix))));

#[cfg(all(target_os = "linux", not(miri)))]
pub(crate) use imp::remap;
pub(crate) use imp::{commit, decommit, release, renew, reserve};

/// Where memory made up to `end` had better end: with the grain, if most of it
/// is in there. Windows makes the 16 pages of a whole grain when the first is
/// written, and those of one with less memory one by one, at twice the cost.
pub(crate) const fn whole_grain(end: usize) -> usize {
    if cfg!(windows) && end % GRAIN >= WHOLE_FROM {
        end.next_multiple_of(GRAIN)
    } else {
        end
    }
}

pub(crate) const WHOLE_FROM: usize = GRAIN / 2;

/// A reservation ([`reserve`]) whose first `made` bytes have memory; null if
/// the system has not so much.
pub(crate) fn reserve_made(bytes: usize, made: usize, align: usize) -> *mut u8 {
    let at = reserve(bytes, align);
    // SAFETY: the reservation just made.
    unsafe {
        if !at.is_null() && !commit(at, made) {
            release(at, bytes, align);
            return std::ptr::null_mut();
        }
    }
    at
}

#[cfg(all(windows, not(miri)))]
mod imp {
    use super::GRAIN;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION,
        PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualQuery,
    };

    /// Address space of `bytes` at a multiple of `align`, zeroed where it is
    /// made ([`commit`]); null if there is none.
    pub(crate) fn reserve(bytes: usize, align: usize) -> *mut u8 {
        let room = if align > GRAIN { align } else { 0 };
        let Some(bytes) = bytes.checked_add(room) else {
            return std::ptr::null_mut();
        };
        // SAFETY: fresh address space, nothing of the process is touched.
        let at = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE, PAGE_READWRITE) };
        at.cast::<u8>()
            .map_addr(|a| a.next_multiple_of(align.max(1)))
    }

    /// Makes the memory of `at .. at + bytes`; what is made already stays as
    /// it is. False if the system has none.
    ///
    /// # Safety
    /// The range is inside a reservation.
    pub(crate) unsafe fn commit(at: *mut u8, bytes: usize) -> bool {
        // SAFETY: by the caller.
        !unsafe { VirtualAlloc(at.cast(), bytes, MEM_COMMIT, PAGE_READWRITE) }.is_null()
    }

    /// Takes the memory back, the addresses kept; false if the system cannot.
    ///
    /// # Safety
    /// The range is inside a reservation, of whole [`GRAIN`]s, and nothing in
    /// it is used any more.
    pub(crate) unsafe fn decommit(at: *mut u8, bytes: usize) -> bool {
        // SAFETY: by the caller.
        unsafe { VirtualFree(at.cast(), bytes, MEM_DECOMMIT) != 0 }
    }

    /// [`decommit`], and what is made there again is zeroed.
    ///
    /// # Safety
    /// As [`decommit`].
    pub(crate) unsafe fn renew(at: *mut u8, bytes: usize) -> bool {
        // SAFETY: by the caller.
        unsafe { decommit(at, bytes) }
    }

    /// Gives a reservation up, with its memory.
    ///
    /// # Safety
    /// `at` came from [`reserve`] with these numbers, and nothing uses it.
    pub(crate) unsafe fn release(at: *mut u8, _bytes: usize, align: usize) {
        let mut base = at.cast();
        if align > GRAIN {
            // Aligned inside a wider reservation: the system knows its start.
            // SAFETY: a struct of integers and pointers, filled by the call.
            unsafe {
                let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
                if VirtualQuery(base, &raw mut info, size_of_val(&info)) != 0 {
                    base = info.AllocationBase;
                }
            }
        }
        // SAFETY: by the caller.
        unsafe { VirtualFree(base, 0, MEM_RELEASE) };
    }
}

#[cfg(all(unix, not(miri)))]
mod imp {
    use super::GRAIN;

    /// Where a system has it: what is only reserved is not to be counted as
    /// used. The others do not count it.
    #[cfg(any(target_os = "linux", target_os = "android", target_vendor = "apple"))]
    const NORESERVE: libc::c_int = libc::MAP_NORESERVE;
    #[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
    const NORESERVE: libc::c_int = 0;

    /// As `MADV_DONTNEED`, of memory locked in place too (Linux 5.18).
    #[cfg(any(target_os = "linux", target_os = "android"))]
    const MADV_DONTNEED_LOCKED: libc::c_int = 24;

    /// New memory of `bytes`, zeroed, at `at` if `how` is `MAP_FIXED`; null if
    /// there is none.
    ///
    /// # Safety
    /// What is there already in that case is the caller's, and not used.
    unsafe fn map(at: *mut u8, bytes: usize, how: libc::c_int) -> *mut u8 {
        // SAFETY: by the caller; else nothing of the process is touched.
        let at = unsafe {
            libc::mmap(
                at.cast(),
                bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON | NORESERVE | how,
                -1,
                0,
            )
        };
        if at == libc::MAP_FAILED {
            std::ptr::null_mut()
        } else {
            at.cast()
        }
    }

    /// Address space of `bytes` at a multiple of `align`, zeroed, whose
    /// memory the system makes as it is touched; null if there is none.
    pub(crate) fn reserve(bytes: usize, align: usize) -> *mut u8 {
        let align = align.max(GRAIN);
        let Some(bytes) = bytes.checked_next_multiple_of(GRAIN) else {
            return std::ptr::null_mut();
        };
        // SAFETY: anywhere.
        let at = unsafe { map(std::ptr::null_mut(), bytes, 0) };
        if at.is_null() || at.addr().is_multiple_of(align) {
            return at;
        }
        // Not aligned by luck: a wider one, its ends given back.
        // SAFETY: the mapping just made; then the parts of the wider one
        // before and after what is handed out.
        unsafe {
            libc::munmap(at.cast(), bytes);
            let Some(wide) = bytes.checked_add(align) else {
                return std::ptr::null_mut();
            };
            let at = map(std::ptr::null_mut(), wide, 0);
            if at.is_null() {
                return at;
            }
            let before = at.addr().next_multiple_of(align) - at.addr();
            let start = at.add(before);
            if before > 0 {
                libc::munmap(at.cast(), before);
            }
            if before < align {
                libc::munmap(start.add(bytes).cast(), align - before);
            }
            start
        }
    }

    /// The system makes memory as it is touched: nothing to do.
    ///
    /// # Safety
    /// None of its own: as on Windows.
    pub(crate) unsafe fn commit(_at: *mut u8, _bytes: usize) -> bool {
        true
    }

    /// Takes the memory back, the addresses kept; false if the system cannot.
    ///
    /// # Safety
    /// The range is inside a reservation, of whole [`GRAIN`]s, and nothing in
    /// it is used any more.
    pub(crate) unsafe fn decommit(at: *mut u8, bytes: usize) -> bool {
        // SAFETY: by the caller.
        let takes = |advice| unsafe { libc::madvise(at.cast(), bytes, advice) == 0 };
        // Linux frees at once; the others take the pages when they need them.
        #[cfg(any(target_os = "linux", target_os = "android"))]
        return takes(libc::MADV_DONTNEED) || takes(MADV_DONTNEED_LOCKED);
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        takes(libc::MADV_FREE)
    }

    /// [`decommit`], and what is made there again is zeroed.
    ///
    /// # Safety
    /// As [`decommit`].
    pub(crate) unsafe fn renew(at: *mut u8, bytes: usize) -> bool {
        // SAFETY: by the caller.
        #[cfg(any(target_os = "linux", target_os = "android"))]
        return unsafe { decommit(at, bytes) };
        // The others may leave what was there: a new mapping in its place.
        // SAFETY: by the caller the range is its own, inside a mapping.
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        if unsafe { map(at, bytes, libc::MAP_FIXED) } == at {
            return true;
        }
        // Refused before or after the old one went?
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        if is_mapped(at, bytes) {
            false
        } else {
            // To go on would be to hand out a hole.
            std::process::abort()
        }
    }

    /// Whether there is a mapping in all of `at .. at + bytes`.
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    pub(super) fn is_mapped(at: *mut u8, bytes: usize) -> bool {
        // SAFETY: memory of no file is left as it is.
        unsafe { libc::msync(at.cast(), bytes, libc::MS_ASYNC) == 0 }
    }

    /// Makes the reservation of `old` bytes at `at` one of `new`, with what is
    /// in it and aligned to a page, and says where it is now: the system moves
    /// it without copying. Null, and nothing has changed, if it cannot.
    ///
    /// # Safety
    /// `at` came from [`reserve`] with `old`, and is the caller's.
    #[cfg(target_os = "linux")]
    pub(crate) unsafe fn remap(at: *mut u8, old: usize, new: usize) -> *mut u8 {
        let (old, new) = (old.next_multiple_of(GRAIN), new.next_multiple_of(GRAIN));
        // SAFETY: by the caller.
        let at = unsafe { libc::mremap(at.cast(), old, new, libc::MREMAP_MAYMOVE) };
        if at == libc::MAP_FAILED {
            std::ptr::null_mut()
        } else {
            at.cast()
        }
    }

    /// Gives a reservation up, with its memory.
    ///
    /// # Safety
    /// `at` came from [`reserve`] with these numbers, and nothing uses it.
    pub(crate) unsafe fn release(at: *mut u8, bytes: usize, _align: usize) {
        // SAFETY: by the caller.
        unsafe { libc::munmap(at.cast(), bytes.next_multiple_of(GRAIN)) };
    }
}

// Miri, and the systems with neither: the system's allocator, which cannot
// take back a part.
#[cfg(any(miri, not(any(windows, unix))))]
mod imp {
    use super::GRAIN;
    use std::alloc::{GlobalAlloc, Layout, System};

    fn layout(bytes: usize, align: usize) -> Option<Layout> {
        Layout::from_size_align(bytes, align.max(GRAIN)).ok()
    }

    /// `bytes` zeroed at a multiple of `align`; null if there are none.
    pub(crate) fn reserve(bytes: usize, align: usize) -> *mut u8 {
        // SAFETY: nobody reserves nothing.
        layout(bytes, align).map_or(std::ptr::null_mut(), |l| unsafe { System.alloc_zeroed(l) })
    }

    /// # Safety
    /// None of its own: as on Windows.
    pub(crate) unsafe fn commit(_at: *mut u8, _bytes: usize) -> bool {
        true
    }

    /// # Safety
    /// None of its own: as on Windows.
    pub(crate) unsafe fn decommit(_at: *mut u8, _bytes: usize) -> bool {
        false
    }

    /// Under Miri as a system that takes it back; elsewhere false.
    ///
    /// # Safety
    /// The range is inside a reservation, and nothing in it is used any more.
    pub(crate) unsafe fn renew(at: *mut u8, bytes: usize) -> bool {
        if cfg!(miri) {
            // SAFETY: by the caller.
            unsafe { at.write_bytes(0, bytes) };
        }
        cfg!(miri)
    }

    /// # Safety
    /// `at` came from [`reserve`] with these numbers, and nothing uses it.
    pub(crate) unsafe fn release(at: *mut u8, bytes: usize, align: usize) {
        if let Some(l) = layout(bytes, align) {
            // SAFETY: by the caller, the layout `reserve` asked for.
            unsafe { System.dealloc(at, l) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Requirement: what is reserved is aligned as asked, zeroed and good to
    /// write to its last byte, also past the alignment of the system.
    #[test]
    fn a_reservation_is_aligned_zeroed_and_writable() {
        for align in [GRAIN, 4 * GRAIN, 4 << 20] {
            for bytes in [GRAIN, 3 * GRAIN] {
                let at = reserve(bytes, align);
                assert!(!at.is_null() && at.addr().is_multiple_of(align));
                // SAFETY: the range just reserved, used only here.
                unsafe {
                    assert!(commit(at, bytes));
                    assert_eq!((at.read(), at.add(bytes - 1).read()), (0, 0));
                    at.write(1);
                    at.add(bytes - 1).write(1);
                    if decommit(at, bytes) {
                        assert!(commit(at, bytes));
                        at.write(2);
                    }
                    at.add(bytes - 1).write(3);
                    if renew(at, bytes) {
                        assert!(commit(at, bytes));
                        assert_eq!((at.read(), at.add(bytes - 1).read()), (0, 0));
                        at.write(4);
                    }
                    release(at, bytes, align);
                }
            }
        }
    }

    /// Requirement: a hole in a mapping is seen.
    #[test]
    #[cfg(all(unix, not(any(miri, target_os = "linux", target_os = "android"))))]
    fn a_hole_is_seen() {
        let at = reserve(9 * GRAIN, GRAIN);
        assert!(imp::is_mapped(at, 9 * GRAIN));
        // SAFETY: the range just reserved, used only here.
        unsafe { release(at.add(4 * GRAIN), GRAIN, GRAIN) };
        assert!(!imp::is_mapped(at, 9 * GRAIN));
        for part in [0, 5] {
            // SAFETY: as above.
            unsafe { release(at.add(part * GRAIN), 4 * GRAIN, GRAIN) };
        }
    }

    /// Requirement: memory a program has locked in place goes back too.
    #[test]
    #[cfg(all(target_os = "linux", not(miri)))]
    fn locked_memory_goes_back() {
        let at = reserve(GRAIN, GRAIN);
        // SAFETY: the range just reserved, used only here.
        unsafe {
            at.write(1);
            assert_eq!(libc::mlock(at.cast(), GRAIN), 0);
            assert!(renew(at, GRAIN));
            let mut there = 1;
            assert_eq!(libc::mincore(at.cast(), PAGE, &raw mut there), 0);
            assert_eq!((there & 1, at.read()), (0, 0));
            release(at, GRAIN, GRAIN);
        }
    }
}
