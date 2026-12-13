//! Requirement: no block comes from the heap of the process, whose lock a
//! thread ended where it is leaves taken for ever: with that lock held by
//! another thread, takes, resizes and frees of every kind go on.

#![cfg(windows)]

use std::alloc::{GlobalAlloc, Layout};
use std::sync::atomic::{AtomicU32, Ordering::SeqCst};
use std::time::{Duration, Instant};

use hold::Hold;
use windows_sys::Win32::System::Memory::{GetProcessHeap, HeapLock, HeapUnlock};

/// 1: the thread is ready; 2: the heap is locked; 3: the thread is done.
static STAGE: AtomicU32 = AtomicU32::new(0);

fn wait_for(stage: u32) -> bool {
    let start = Instant::now();
    while STAGE.load(SeqCst) != stage {
        if start.elapsed() > Duration::from_secs(20) {
            return false;
        }
        std::hint::spin_loop();
    }
    true
}

#[test]
fn a_locked_process_heap_stops_nothing() {
    // Nothing here but hold may ask the heap for memory once it is locked.
    let user = std::thread::spawn(|| {
        // The first blocks of a thread have the standard library note, on the
        // heap, what to do when the thread ends.
        for size in [24, 1 << 20] {
            let layout = Layout::from_size_align(size, 8).unwrap();
            // SAFETY: a non-zero size; given back as taken.
            unsafe { Hold.dealloc(Hold.alloc(layout), layout) };
        }
        STAGE.store(1, SeqCst);
        assert!(wait_for(2));
        for _ in 0..3 {
            for (size, align) in [
                (24, 8),
                (900, 64),
                (6000, 8),
                (6000, 4096),
                (40_000, 8),
                (5 << 20, 8),
                (300 << 20, 8),
                (100, 128 << 10),
            ] {
                let layout = Layout::from_size_align(size, align).unwrap();
                let grown = Layout::from_size_align(size * 3, align).unwrap();
                // SAFETY: non-zero sizes; each block is resized and given back
                // with the layout it has then.
                unsafe {
                    let at = Hold.alloc_zeroed(layout);
                    at.add(size - 1).write(7);
                    let at = Hold.realloc(at, layout, grown.size());
                    if at.is_null() || at.add(size - 1).read() != 7 {
                        std::process::abort();
                    }
                    Hold.dealloc(at, grown);
                }
            }
        }
        hold::decay();
        hold::release();
        STAGE.store(3, SeqCst);
    });
    assert!(wait_for(1));
    // SAFETY: the heap of the process, unlocked by the thread that locked it.
    let done = unsafe {
        let heap = GetProcessHeap();
        assert_ne!(HeapLock(heap), 0);
        STAGE.store(2, SeqCst);
        let done = wait_for(3);
        HeapUnlock(heap);
        done
    };
    assert!(done, "hold waits for the heap of the process");
    user.join().unwrap();
}
