//! The allocator: each block by its [`Class`].

use std::alloc::{GlobalAlloc, Layout};

use crate::class::{Class, plain};
use crate::{exit, huge, large, slab};

/// The allocator: `#[global_allocator] static ALLOC: Hold = Hold;`.
#[derive(Debug)]
pub struct Hold;

// SAFETY: the class depends only on the layout, the same at alloc and at
// dealloc, and says which of the three modules a block came from. Each hands a
// block out to one caller until it is given back, at least as large as asked
// and as aligned: in the slab to 16, to 64 for the medium classes and to its
// size for those of a power of two (their blocks start at its multiples in
// an aligned page), which are the classes of the layouts that ask for it; a
// large block starts at a multiple of 64, or of its alignment; a huge one at
// the start of a reservation as aligned as asked.
unsafe impl GlobalAlloc for Hold {
    // Where a thread-local takes a call in a library and none in a program, it
    // is to be compiled in the program. On Windows it is the other way round.
    #[cfg_attr(not(windows), inline)]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        match plain(layout.size(), layout.align()) {
            Some(class) if !exit::exiting() => slab::alloc(class, layout.size()),
            _ => alloc_other(layout),
        }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // Blocks of the system are zeroed already.
        if exit::exiting() {
            return exit::block(layout);
        }
        let size = layout.size();
        match Class::of(size, layout.align()) {
            Class::Slab(class) => {
                let block = slab::alloc(class, size);
                if !block.is_null() {
                    // SAFETY: a block just taken, of `size` bytes at least.
                    unsafe { block.write_bytes(0, size) };
                }
                block
            }
            Class::Large(class) => large::alloc(class, size, layout.align(), true),
            Class::Huge => huge::alloc(size, layout.align()),
        }
    }

    #[cfg_attr(not(windows), inline)]
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: by the caller, `ptr` came from `alloc` (or `realloc`) with
        // `layout`, and so from the module of its class; nothing uses it.
        unsafe {
            match plain(layout.size(), layout.align()) {
                Some(class) if !exit::exiting() => slab::free(ptr, class, layout.size()),
                _ => dealloc_other(ptr, layout),
            }
        }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let Ok(new) = Layout::from_size_align(new_size, layout.align()) else {
            return std::ptr::null_mut();
        };
        let (old_size, align) = (layout.size(), layout.align());
        // After `process_exiting` every resize moves: `alloc` and `dealloc`
        // know what to do then.
        if !exit::exiting() {
            match (Class::of(old_size, align), Class::of(new_size, align)) {
                (Class::Slab(old), Class::Slab(class)) if old == class => {
                    slab::note_rounding(old_size as i64 - new_size as i64);
                    return ptr;
                }
                (Class::Large(old), Class::Large(class)) if old == class => {
                    // SAFETY: by the caller the block is its own, of this
                    // class both ways.
                    if unsafe { large::resize(ptr, old_size, new_size) } {
                        return ptr;
                    }
                }
                (Class::Huge, Class::Huge) => {
                    // SAFETY: as above.
                    let at = unsafe { huge::resize(ptr, old_size, new_size, align) };
                    if !at.is_null() {
                        return at;
                    }
                }
                _ => {}
            }
        }
        // SAFETY: `new` has a non-zero size (it is the caller's `new_size`,
        // which `GlobalAlloc::realloc` asks to be so).
        let moved = unsafe { self.alloc(new) };
        if !moved.is_null() {
            // SAFETY: both blocks hold the smaller of the two sizes and do not
            // overlap (`ptr` is still in use).
            unsafe {
                std::ptr::copy_nonoverlapping(ptr, moved, old_size.min(new_size));
                self.dealloc(ptr, layout);
            }
        }
        moved
    }
}

/// [`Hold::alloc`] of what is not plain. Apart, so that what is plain saves no
/// register for it.
#[inline(never)]
fn alloc_other(layout: Layout) -> *mut u8 {
    if exit::exiting() {
        return exit::block(layout);
    }
    let size = layout.size();
    match Class::of(size, layout.align()) {
        Class::Slab(class) => slab::alloc(class, size),
        Class::Large(class) => large::alloc(class, size, layout.align(), false),
        Class::Huge => huge::alloc(size, layout.align()),
    }
}

/// [`Hold::dealloc`] of what is not plain.
///
/// # Safety
/// As `dealloc`.
#[inline(never)]
unsafe fn dealloc_other(ptr: *mut u8, layout: Layout) {
    if exit::exiting() {
        return;
    }
    let size = layout.size();
    // SAFETY: by the caller.
    unsafe {
        match Class::of(size, layout.align()) {
            Class::Slab(class) => slab::free(ptr, class, size),
            Class::Large(class) => large::free(ptr, class, size),
            Class::Huge => huge::free(ptr, size, layout.align()),
        }
    }
}

/// What the allocator could not serve from what it holds so far: large
/// takes the system made, and pages of smaller blocks made (anew, or again
/// after a decay gave their memory back). A diagnostic: in a burst that
/// recurs, both should stay still.
#[must_use]
pub fn misses() -> (u64, u64) {
    (large::made_anew(), slab::pages_made())
}

/// Bytes the allocator holds that no live block uses: the free large
/// blocks, and in the pages of the smaller ones the free blocks, the free
/// pages and the descriptors. Read while other threads run, it is about right.
#[must_use]
pub fn held() -> u64 {
    large::held_large() + slab::held()
}

/// Bytes the live blocks have past what was asked for, their classes being
/// larger: what the program pays for them besides [`held`]. The threads count
/// on their own and add to it now and then, so it is about right.
#[must_use]
pub fn rounding() -> u64 {
    u64::try_from(slab::rounding()).unwrap_or(0)
}

/// The calling thread gives up its pages of small blocks and its cache of
/// large ones now, instead of when it ends: what is free in them becomes
/// the other threads'. From then on its large blocks go by the shared lists.
pub fn flush_thread() {
    if exit::exiting() {
        return;
    }
    slab::abandon();
    large::leave_cache();
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Requirement: a block of any size and alignment is aligned, holds its
    /// bytes, comes zeroed when asked to, and keeps what it holds through a
    /// resize to any other size.
    #[test]
    fn a_block_of_any_layout_keeps_its_bytes() {
        // Large ones of classes the tests of `large` do not take.
        const SIZES: [usize; 14] = [
            1,
            24,
            100,
            1000,
            4096,
            4112,
            4113,
            20_000,
            32_832,
            32_833,
            70_000,
            600_000,
            3 << 20,
            17 << 20,
        ];
        const HUGE: [usize; 3] = [(256 << 20) + 1, 300 << 20, 600 << 20];
        let aligns = (0..=if cfg!(miri) { 17 } else { 22 }).map(|k| 1usize << k);
        let byte = |i: usize| (i % 251) as u8 + 1;
        let layout = |size, align| Layout::from_size_align(size, align).unwrap();
        // Its ends, and a few bytes between.
        let places = |n: usize| (0..n).step_by(n / 50 + 1).chain([n - 1]);
        for align in aligns {
            let mut sizes: Vec<usize> = SIZES.to_vec();
            if cfg!(miri) {
                sizes.retain(|s| *s < 100_000);
            } else if align <= 16 || align == 1 << 22 {
                sizes.extend(HUGE);
            }
            for &size in &sizes {
                for &other in &sizes {
                    // SAFETY: nonzero sizes; every byte read or written is of
                    // the block, which is given back as it was last resized.
                    unsafe {
                        let dirty = Hold.alloc(layout(size, align));
                        places(size).for_each(|i| dirty.add(i).write(0xFF));
                        Hold.dealloc(dirty, layout(size, align));
                        let at = Hold.alloc_zeroed(layout(size, align));
                        assert!(!at.is_null() && at.addr().is_multiple_of(align));
                        assert!(places(size).all(|i| at.add(i).read() == 0));
                        places(size).for_each(|i| at.add(i).write(byte(i)));
                        let at = Hold.realloc(at, layout(size, align), other);
                        assert!(!at.is_null() && at.addr().is_multiple_of(align));
                        let kept = places(size).filter(|i| *i < other);
                        assert!(
                            kept.map(|i| (i, at.add(i).read()))
                                .all(|(i, b)| b == byte(i))
                        );
                        at.add(other - 1).write(1);
                        Hold.dealloc(at, layout(other, align));
                    }
                }
            }
        }
    }
}
