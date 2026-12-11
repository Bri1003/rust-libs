//! Requirement: a host that ends its other threads where they are
//! (`TerminateThread`, or an exit with them running) saying nothing still
//! exits: no wait of hold lasts for ever, and hold writes nothing into the
//! stack of a thread that is gone. The test runs itself as a child process, many
//! times, and each child has to end in time.

#![cfg(windows)]

use std::alloc::{GlobalAlloc, Layout};
use std::hint::black_box;
use std::os::windows::io::AsRawHandle;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering::SeqCst};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use hold::Hold;
use windows_sys::Win32::System::Threading::{INFINITE, TerminateThread, WaitForSingleObject};

#[global_allocator]
static ALLOC: Hold = Hold;

const CHILD: &str = "HOLD_KILLED_CHILD";

/// Children run, and how long one may take.
const RUNS: usize = 100;
const IN_TIME: Duration = Duration::from_secs(20);

/// Busy threads past their start.
static STARTED: AtomicUsize = AtomicUsize::new(0);

fn started() {
    STARTED.fetch_add(1, SeqCst);
}

/// Where one thread leaves blocks for another to free. Not a channel: the
/// standard library's waits with `WaitOnAddress`, whose queue is on the
/// stacks of the waiters, so waking one that was ended writes into freed
/// memory.
// Each a block of its own: they are what the other thread frees.
#[expect(clippy::vec_box)]
struct Batch {
    _blocks: Vec<Box<[u8; 64]>>,
}

static BATCH: AtomicPtr<Batch> = AtomicPtr::new(std::ptr::null_mut());

fn free_batch(batch: *mut Batch) {
    if !batch.is_null() {
        // SAFETY: from `Box::into_raw`, and swapped out of `BATCH` once.
        drop(unsafe { Box::from_raw(batch) });
    }
}

/// Threads that spend their time where hold takes its locks and marks.
fn busy_threads() -> Vec<JoinHandle<()>> {
    vec![
        // The lock of every segment.
        std::thread::spawn(|| {
            started();
            loop {
                black_box(hold::held());
            }
        }),
        // The lists of free and orphaned pages, and every part.
        std::thread::spawn(|| {
            started();
            loop {
                hold::decay();
                hold::release();
            }
        }),
        // Its cache of large blocks.
        std::thread::spawn(|| {
            started();
            loop {
                black_box(vec![1u8; 1 << 20]);
            }
        }),
        // The locks of the parts: no cache.
        std::thread::spawn(|| {
            started();
            hold::flush_thread();
            loop {
                black_box(vec![1u8; 2 << 20]);
            }
        }),
        // Segments given up and adopted.
        std::thread::spawn(|| {
            started();
            loop {
                let kept: Vec<Box<[u8; 2000]>> = (0..100).map(|_| Box::new([1u8; 2000])).collect();
                hold::flush_thread();
                drop(black_box(kept));
            }
        }),
        // Small blocks freed by another thread: marks and lists of orphans.
        std::thread::spawn(|| {
            started();
            loop {
                let _blocks = (0..400).map(|_| Box::new([1u8; 64])).collect();
                let old = BATCH.swap(Box::into_raw(Box::new(Batch { _blocks })), SeqCst);
                free_batch(old);
            }
        }),
        std::thread::spawn(|| {
            started();
            loop {
                free_batch(BATCH.swap(std::ptr::null_mut(), SeqCst));
            }
        }),
    ]
}

/// Takes, resizes and frees blocks of hold's kinds, and calls what locks.
fn use_everything() {
    for (size, align) in [(24, 8), (900, 64), (2000, 8), (1 << 20, 8), (2 << 20, 8)] {
        let layout = Layout::from_size_align(size, align).unwrap();
        let grown = Layout::from_size_align(size * 3, align).unwrap();
        // SAFETY: non-zero sizes; each block resized and given back with
        // the layout it has then.
        unsafe {
            let at = ALLOC.alloc_zeroed(layout);
            assert!(!at.is_null());
            at.write_bytes(7, size);
            let at = ALLOC.realloc(at, layout, grown.size());
            assert!(!at.is_null());
            assert_eq!(at.add(size - 1).read(), 7);
            ALLOC.dealloc(at, grown);
        }
    }
    // Enough small blocks to need new pages and segments.
    let many: Vec<Box<[u8; 1024]>> = (0..8 << 10).map(|_| Box::new([1u8; 1024])).collect();
    drop(black_box(many));
    black_box(hold::held());
    hold::release();
    hold::decay();
    hold::flush_thread();
}

fn child(run: u64) {
    // Enough segments that a walk of them all holds its lock for long.
    let kept: Vec<Box<[u8; 1024]>> = (0..32 << 10).map(|_| Box::new([1u8; 1024])).collect();
    let threads = busy_threads();
    // Ended only past their start, where a thread has locks of the system's
    // that hold cannot answer for, and at a different moment each run.
    while STARTED.load(SeqCst) < threads.len() {
        std::thread::yield_now();
    }
    std::thread::sleep(Duration::from_micros(500 + run * 37 % 5000));
    // One run in three leaves them to `ExitProcess`, as a return from
    // `main`, a handler of Ctrl+C or an exit on an error does.
    if run.is_multiple_of(3) {
        std::mem::forget(kept);
        use_everything();
        std::process::exit(0);
    }
    for t in &threads {
        let handle = t.as_raw_handle().cast();
        // SAFETY: a thread of this test, which runs only the code above;
        // ending it where it is is what is being tried.
        unsafe {
            TerminateThread(handle, 0);
            WaitForSingleObject(handle, INFINITE);
        }
    }
    drop(kept);
    for _ in 0..3 {
        use_everything();
    }
}

#[test]
fn a_process_that_kills_its_threads_without_a_word_still_ends() {
    if let Ok(run) = std::env::var(CHILD) {
        child(run.parse().unwrap());
        std::process::exit(0);
    }
    let exe = std::env::current_exe().unwrap();
    let next = AtomicUsize::new(0);
    // Several at once: most of a run is waiting, and on a busy machine the
    // threads are ended at more different moments.
    let at_once = std::thread::available_parallelism().map_or(4, |n| n.get().min(8));
    std::thread::scope(|s| {
        for _ in 0..at_once {
            s.spawn(|| {
                loop {
                    let run = next.fetch_add(1, SeqCst);
                    if run >= RUNS {
                        break;
                    }
                    one_run(&exe, run);
                }
            });
        }
    });
}

/// One child, which has to end well and in time.
fn one_run(exe: &Path, run: usize) {
    let started = Instant::now();
    let mut one = Command::new(exe)
        .arg("--nocapture")
        .env(CHILD, run.to_string())
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    let status = loop {
        if let Some(status) = one.try_wait().unwrap() {
            break status;
        }
        if started.elapsed() >= IN_TIME {
            one.kill().unwrap();
            one.wait().unwrap();
            panic!("run {run} did not end within {IN_TIME:?}");
        }
        std::thread::sleep(Duration::from_millis(2));
    };
    assert!(status.success(), "run {run}: {status}");
}
