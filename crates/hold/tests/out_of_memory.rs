//! Requirement: when the system has no memory left, what hold keeps free is
//! given back and the take goes on: a program gets nearly all the memory it
//! may have, whatever the sizes it used before. The test runs itself as a
//! child process that may have only so much.

#![cfg(any(windows, target_os = "linux"))]

use std::alloc::{GlobalAlloc, Layout};
use std::process::Command;

use hold::{Hold, held_large, set_hold_limit};

#[global_allocator]
static ALLOC: Hold = Hold;

const CHILD: &str = "HOLD_OUT_OF_MEMORY_CHILD";

/// What each child takes in turn, every size of a kind the one before holds
/// nothing for: blocks of a class, of another, in small pages, in medium ones,
/// and one huge. Where it is the addresses that are limited a child ends with
/// the first in pages: hold gives back their memory, not their addresses.
const RUNS: &[&[usize]] = if cfg!(windows) {
    &[&[1 << 20, 3 << 20, 1000, 12_000, ENOUGH, 225_000]]
} else {
    &[
        &[1 << 20, 3 << 20, 1000],
        &[225_000, ENOUGH, 1 << 20, 12_000],
    ]
};

/// Threads of a child that each keep a block while the others run: what they
/// keep is little, and so must be what is taken for it.
const KEEPERS: usize = 8;

/// What the child may have, and how much of it it has to get: the rest is the
/// program, its stacks and what a block has past its size.
const ROOM: usize = 600 << 20;
const ENOUGH: usize = 450 << 20;

/// Blocks of `size` until there is no memory, or `ROOM` of them; all freed
/// again. The bytes they were.
fn fill(size: usize) -> usize {
    let layout = Layout::from_size_align(size, 8).unwrap();
    let mut first: *mut u8 = std::ptr::null_mut();
    let mut n = 0;
    // SAFETY: non-zero sizes; every block links to the one before, and is
    // given back once.
    unsafe {
        while n * size < ROOM {
            let at = ALLOC.alloc(layout);
            if at.is_null() {
                break;
            }
            for i in (0..size).step_by(4096) {
                at.add(i).write(1);
            }
            at.cast::<*mut u8>().write(first);
            first = at;
            n += 1;
        }
        while !first.is_null() {
            let next = first.cast::<*mut u8>().read();
            ALLOC.dealloc(first, layout);
            first = next;
        }
    }
    n * size
}

#[test]
fn what_is_held_is_not_missing() {
    if let Ok(run) = std::env::var(CHILD) {
        // As much as the process may have: only a refusal makes it give back.
        set_hold_limit(ROOM as u64);
        // What the system takes for threads it takes now, once.
        std::thread::spawn(|| ()).join().unwrap();
        limit_memory();
        let _kept: Vec<Vec<u8>> = (0..KEEPERS)
            .map(|_| std::thread::spawn(|| vec![1; 70_000]).join().unwrap())
            .collect();
        for &size in RUNS[run.parse::<usize>().unwrap()] {
            let got = fill(size);
            assert!(
                got >= ENOUGH,
                "{} MiB in blocks of {size}, {} MiB held",
                got >> 20,
                held_large() >> 20
            );
        }
        return;
    }
    for run in 0..RUNS.len() {
        let child = Command::new(std::env::current_exe().unwrap())
            .arg("--nocapture")
            .env(CHILD, run.to_string())
            .status()
            .unwrap();
        assert!(child.success(), "run {run}");
    }
}

/// From the first call on the process may have `ROOM` bytes.
#[cfg(windows)]
fn limit_memory() {
    use std::sync::Once;
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_PROCESS_MEMORY,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
        SetInformationJobObject,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    static ONCE: Once = Once::new();
    // SAFETY: a job of this process alone, told its limit by a struct of
    // integers.
    ONCE.call_once(|| unsafe {
        let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
        let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY;
        limits.ProcessMemoryLimit = ROOM;
        let set = SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            (&raw const limits).cast(),
            size_of_val(&limits) as u32,
        );
        assert!(set != 0 && AssignProcessToJobObject(job, GetCurrentProcess()) != 0);
    });
}

/// On Linux a process is limited in addresses: those it has now and `ROOM`.
#[cfg(target_os = "linux")]
fn limit_memory() {
    use std::sync::Once;

    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let status = std::fs::read_to_string("/proc/self/statm").unwrap();
        let pages: usize = status.split_whitespace().next().unwrap().parse().unwrap();
        let most = (pages * 4096 + ROOM) as libc::rlim_t;
        let limit = libc::rlimit {
            rlim_cur: most,
            rlim_max: most,
        };
        // SAFETY: only a limit of this process is set.
        let set = unsafe { libc::setrlimit(libc::RLIMIT_AS, &raw const limit) };
        assert_eq!(set, 0);
    });
}
