//! Requirement: a host that ends the other threads where they are
//! (`TerminateThread`) on its way out, and said so with `process_exiting`,
//! never waits in the allocator for what a dead thread holds, and hold
//! leaves what it holds as it is. Its own binary: the state is the
//! process's and there is no way back.

#![cfg(windows)]

mod common;

use std::alloc::{GlobalAlloc, Layout};
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::mpsc::{channel, sync_channel};
use std::thread::JoinHandle;
use std::time::Duration;

use hold::Hold;

#[global_allocator]
static ALLOC: Hold = Hold;

static DONE: AtomicBool = AtomicBool::new(false);

/// Threads that spend their time where hold takes its locks and passes pages
/// and blocks from one thread to another.
fn busy_threads() -> Vec<JoinHandle<()>> {
    let (tx, rx) = sync_channel::<Vec<Box<[u8; 64]>>>(2);
    vec![
        // A walk of every segment.
        std::thread::spawn(|| {
            loop {
                black_box(hold::held());
            }
        }),
        // Its cache of large blocks.
        std::thread::spawn(|| {
            loop {
                black_box(vec![1u8; 1 << 20]);
            }
        }),
        // The locks of the parts: no cache.
        std::thread::spawn(|| {
            hold::flush_thread();
            loop {
                black_box(vec![1u8; 2 << 20]);
            }
        }),
        // Small blocks freed by another thread: full pages taken on.
        std::thread::spawn(move || {
            loop {
                let batch = (0..400).map(|_| Box::new([1u8; 64])).collect();
                if tx.send(batch).is_err() {
                    break;
                }
            }
        }),
        std::thread::spawn(move || {
            for batch in rx {
                drop(batch);
            }
        }),
    ]
}

/// Takes, resizes and frees one block of each kind, and calls what locks.
fn use_everything() {
    for (size, align) in [
        (24, 8),
        (900, 64),
        (40_000, 8),
        (5 << 20, 8),
        (5000, 4096),
        (100, 128 << 10),
    ] {
        let layout = Layout::from_size_align(size, align).unwrap();
        // SAFETY: a non-zero size; given back as taken.
        unsafe {
            let plain = ALLOC.alloc(layout);
            assert!(!plain.is_null() && (plain as usize).is_multiple_of(align));
            plain.write_bytes(1, size);
            ALLOC.dealloc(plain, layout);
        }
        common::keeps_its_bytes(size, align);
    }
    black_box(hold::held());
    hold::release();
    hold::decay();
    hold::flush_thread();
}

#[test]
fn a_process_ending_with_dead_threads_does_not_wait_for_them() {
    // Enough segments that a walk of them all takes long.
    let kept: Vec<Box<[u8; 1024]>> = (0..64 << 10).map(|_| Box::new([1u8; 1024])).collect();
    std::thread::spawn(|| {
        std::thread::sleep(Duration::from_secs(20));
        if !DONE.load(SeqCst) {
            // The process, not a panic: whoever waits holds this test up.
            std::process::abort();
        }
    });

    // A thread that ends after the call, with a heap and a cache of its own.
    let (ready_tx, ready) = channel::<()>();
    let (go, go_rx) = channel::<()>();
    let ending = std::thread::spawn(move || {
        let small = Box::new([1u8; 17]);
        black_box(vec![1u8; 3 << 20]);
        ready_tx.send(()).unwrap();
        go_rx.recv().unwrap();
        drop(small);
    });
    ready.recv().unwrap();

    let threads = busy_threads();
    std::thread::sleep(Duration::from_millis(200));
    // A block held in this thread's cache, of a class nobody else takes.
    black_box(vec![1u8; 5 << 20]);

    hold::process_exiting();
    common::end(&threads);
    let held = hold::held_large();
    let (rounding, misses) = (hold::rounding(), hold::misses());
    assert!(held >= 5 << 20, "nothing held to look at: {held}");

    // A cache given up past the limit goes back to the system: with room
    // for nothing, the ending thread's would show.
    hold::set_hold_limit(1);
    go.send(()).unwrap();
    ending.join().unwrap();
    // Nothing is given back from here: a few turns only.
    for _ in 0..3 {
        use_everything();
    }
    let small = Layout::from_size_align(24, 8).unwrap();
    // SAFETY: a non-zero size; the blocks are left to the process.
    let (a, b) = unsafe { (ALLOC.alloc(small), ALLOC.alloc(small)) };
    assert!(
        (a as usize).abs_diff(b as usize) < 4096,
        "a page for each small block"
    );
    // A block of now has its own size and no more: it grows by moving, also
    // within one of hold's classes.
    // SAFETY: the block has this layout; the new size is not 0.
    let grown = unsafe { ALLOC.realloc(a, small, 32) };
    assert_ne!(grown, a, "grown where it was");
    drop(kept);

    assert_eq!(hold::held_large(), held, "a held block moved after the end");
    assert_eq!(hold::rounding(), rounding, "counted after the end");
    assert_eq!(
        hold::misses(),
        misses,
        "made as a block of hold after the end"
    );
    DONE.store(true, SeqCst);
}
