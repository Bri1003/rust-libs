//! Requirement: the child of a `fork`, whose other threads are gone with what
//! they had taken, goes on using hold: no wait lasts for ever, and the blocks
//! of the parent are good in it.

#![cfg(unix)]

use std::hint::black_box;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::{Duration, Instant};

use hold::Hold;

#[global_allocator]
static ALLOC: Hold = Hold;

const FORKS: usize = 200;

static DONE: AtomicBool = AtomicBool::new(false);

/// Threads that are in hold most of the time, where it takes its locks.
fn busy(thread: usize) {
    if thread.is_multiple_of(2) {
        // By the shared lists.
        hold::flush_thread();
    }
    while !DONE.load(Relaxed) {
        let blocks: Vec<Vec<u8>> = (0..4).map(|k| vec![1; 40_000 << k]).collect();
        black_box(&blocks);
        drop(blocks);
        if thread == 0 {
            hold::decay();
        }
    }
}

/// Whether a block is still full of one byte, a byte a line.
fn same(block: &[u8]) -> bool {
    block.iter().step_by(64).all(|x| *x == block[0])
}

fn use_everything() {
    for _ in 0..3 {
        let blocks: Vec<Vec<u8>> = (4..24).map(|k| vec![k as u8; (1 << k) + 5]).collect();
        assert!(blocks.iter().all(|b| same(b)));
        let small: Vec<Box<[u8; 200]>> = (0..5000).map(|_| Box::new([1; 200])).collect();
        black_box((blocks, small));
        hold::decay();
        hold::release();
        hold::flush_thread();
    }
}

#[test]
fn a_child_goes_on() {
    let threads: Vec<_> = (0..6)
        .map(|t| std::thread::spawn(move || busy(t)))
        .collect();
    let mine: Vec<Vec<u8>> = (4..22).map(|k| vec![k as u8; 1 << k]).collect();
    for run in 0..FORKS {
        std::thread::sleep(Duration::from_micros(300 + run as u64 * 37 % 1000));
        // SAFETY: the child uses nothing that another thread of the parent may
        // have locked, but hold, which is what is being tried, and ends
        // without running what is the parent's to run.
        let child = unsafe { libc::fork() };
        assert!(child >= 0);
        if child == 0 {
            let good = std::panic::catch_unwind(|| {
                use_everything();
                assert!(mine.iter().all(|b| same(b)));
            });
            // SAFETY: as above.
            unsafe { libc::_exit(i32::from(good.is_err())) };
        }
        let started = Instant::now();
        let mut status = 0;
        // SAFETY: the child just made, waited for once.
        while unsafe { libc::waitpid(child, &raw mut status, libc::WNOHANG) } == 0 {
            if started.elapsed() > Duration::from_secs(30) {
                // SAFETY: as above.
                unsafe { libc::kill(child, libc::SIGKILL) };
                panic!("child {run} did not end");
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(status, 0, "child {run}");
    }
    DONE.store(true, Relaxed);
    for t in threads {
        t.join().unwrap();
    }
}
