//! Decoding allocates nothing, whatever the sizes: its memory is on the stack.

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};

use bcrans::{Format, Path, Tables};
use fast_bcpack::{encode, format::Mode};

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

struct Counting;

// SAFETY: it is the system's allocator.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.set(ALLOCATIONS.get() + 1);
        // SAFETY: the caller's.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        // SAFETY: the caller's.
        unsafe { System.dealloc(at, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

#[test]
fn a_chunk_is_decoded_without_allocating() {
    let bytes = encode::synthetic_tables(1);
    let theirs = fast_bcpack::Tables::parse(&bytes).expect("their tables");
    let tables = Tables::parse(&bytes).expect("our tables");
    for (mode, format) in [(Mode::Bc1, Format::Bc1), (Mode::Bc7, Format::Bc7)] {
        for blocks in [1, 20_000] {
            let (stream, _) = encode::synthetic(mode, 2, blocks, 4_000, &theirs);
            let mut out = vec![0; blocks * format.block_bytes()];
            for path in Path::all() {
                let before = ALLOCATIONS.get();
                let end = bcrans::decode_on(path, format, &stream, &mut out, &tables);
                assert_eq!(ALLOCATIONS.get(), before, "{path:?}");
                assert_eq!(end, Ok(stream.len()));
            }
        }
    }
    assert_ne!(ALLOCATIONS.get(), 0, "the counter counts");
}
