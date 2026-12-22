//! Requirement: whatever instruction of hold a thread is ended at
//! (`TerminateThread`), the threads that go on wait for it a bounded time and
//! are served. The thread runs an instruction at a time, and each child process
//! ends it after one more of them: also inside what happens once in a process,
//! which a thread ended at a random moment never meets. Hold is not the global
//! allocator here, so the process starts without it.

#![cfg(all(windows, target_arch = "x86_64"))]

use std::alloc::{GlobalAlloc, Layout};
use std::arch::asm;
use std::os::windows::io::AsRawHandle;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::SeqCst};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use hold::Hold;
use windows_sys::Win32::Foundation::EXCEPTION_SINGLE_STEP;
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
    EXCEPTION_POINTERS,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentThread, INFINITE, TerminateThread, WaitForSingleObject,
};

const CHILD: &str = "HOLD_STEPPED_CHILD";
/// Set to a number, each of so many first instructions is tried.
const EACH: &str = "HOLD_STEPPED_EACH";
/// Else one in so many of the first ones, where what happens once is, and so
/// many of the others.
const FIRST: u64 = 3000;
const STRIDE: usize = 17;
const OTHERS: u64 = 64;

/// How long the threads that go on may take: a few waits of half a second, and
/// whatever else the machine does.
const IN_TIME: Duration = Duration::from_secs(60);

/// The flag that stops a thread after each instruction.
const TRAP: u32 = 1 << 8;

static STEPS: AtomicU64 = AtomicU64::new(0);
static LAST: AtomicU64 = AtomicU64::new(0);
/// The thread is past hold: what follows is the system's end of a thread, which
/// ended half way leaves the loader's lock taken, whatever the allocator.
static PAST: AtomicBool = AtomicBool::new(false);

/// Where the thread goes instead of its next instruction.
extern "system" fn gone() -> ! {
    // SAFETY: the calling thread, which owes nothing to the test.
    unsafe { TerminateThread(GetCurrentThread(), 0) };
    unreachable!()
}

unsafe extern "system" fn step(info: *mut EXCEPTION_POINTERS) -> i32 {
    // SAFETY: what the system passes to a handler.
    let (record, context) = unsafe { (&*(*info).ExceptionRecord, &mut *(*info).ContextRecord) };
    if record.ExceptionCode != EXCEPTION_SINGLE_STEP {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    if PAST.load(SeqCst) {
        context.EFlags &= !TRAP;
    } else if STEPS.fetch_add(1, SeqCst) == LAST.load(SeqCst) {
        // On a stack as a call leaves it, below what the code there uses.
        context.Rsp = ((context.Rsp - 256) & !15) - 8;
        context.Rip = gone as *const () as u64;
    } else {
        context.EFlags |= TRAP;
    }
    EXCEPTION_CONTINUE_EXECUTION
}

/// Takes and gives back a block of each kind that hold has a path for, and
/// calls what a thread's end and the decay do.
fn use_hold() {
    for size in [100, 20_000, 200_000] {
        let layout = Layout::from_size_align(size, 8).unwrap();
        // SAFETY: a non-zero size; written in its bounds, given back as taken.
        unsafe {
            let at = Hold.alloc(layout);
            assert!(!at.is_null());
            at.add(size - 1).write(1);
            Hold.dealloc(at, layout);
        }
    }
    assert!(hold::held() > 0);
    hold::decay();
    hold::flush_thread();
}

/// Runs [`use_hold`] first in the process on a thread that ends after `last`
/// instructions, then on two that go on. Says how many it ran.
fn child(last: u64) -> ! {
    LAST.store(last, SeqCst);
    // SAFETY: `step` is a handler, and lasts as the process.
    unsafe { AddVectoredExceptionHandler(1, Some(step)) };
    let stepped = std::thread::spawn(|| {
        thread_local!(static ENDS: Ends = const { Ends });
        // The standard library's list of destructors is made here, of the
        // process's heap: ended there, the thread would leave that locked.
        ENDS.with(|_| ());
        // SAFETY: sets the flag, which the handler clears.
        unsafe { asm!("pushfq", "or qword ptr [rsp], 0x100", "popfq") };
        use_hold();
        PAST.store(true, SeqCst);
    });
    wait_for(&stepped);
    let other = std::thread::spawn(use_hold);
    use_hold();
    hold::release();
    wait_for(&other);
    println!("steps {}", STEPS.load(SeqCst));
    std::process::exit(0);
}

struct Ends;

impl Drop for Ends {
    fn drop(&mut self) {}
}

/// Waits for the end of a thread, whichever it is: `join` would want what it
/// returned.
fn wait_for(thread: &JoinHandle<()>) {
    // SAFETY: the thread's handle, open as long as `thread`.
    unsafe { WaitForSingleObject(thread.as_raw_handle().cast(), INFINITE) };
}

#[test]
fn a_thread_ended_at_any_instruction_leaves_no_endless_wait() {
    if let Ok(last) = std::env::var(CHILD) {
        child(last.parse().unwrap());
    }
    let steps = one_run(u64::MAX).expect("the thread that is not ended");
    assert!(steps > FIRST, "only {steps} instructions");
    let tried: Vec<u64> = if let Ok(each) = std::env::var(EACH) {
        (0..steps.min(each.parse().unwrap())).collect()
    } else {
        let stride = ((steps - FIRST) / OTHERS).max(1) as usize;
        let others = (FIRST..steps).step_by(stride);
        (0..FIRST).step_by(STRIDE).chain(others).collect()
    };
    let next = AtomicUsize::new(0);
    let failed = AtomicUsize::new(0);
    let at_once = std::thread::available_parallelism().map_or(4, |n| n.get().min(8));
    std::thread::scope(|s| {
        for _ in 0..at_once {
            s.spawn(|| {
                while let Some(&last) = tried.get(next.fetch_add(1, SeqCst)) {
                    if let Err(how) = one_run(last) {
                        println!("ended at {last}: {how}");
                        failed.fetch_add(1, SeqCst);
                    }
                }
            });
        }
    });
    assert_eq!(failed.into_inner(), 0, "children did not end well");
}

/// A child whose thread ends at `last`: how many instructions it ran.
fn one_run(last: u64) -> Result<u64, String> {
    let started = Instant::now();
    let mut one = Command::new(std::env::current_exe().unwrap())
        .arg("--nocapture")
        .env(CHILD, last.to_string())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    while one.try_wait().unwrap().is_none() {
        if started.elapsed() >= IN_TIME {
            one.kill().unwrap();
            one.wait().unwrap();
            return Err(format!("not over within {IN_TIME:?}"));
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    let out = one.wait_with_output().unwrap();
    let said = String::from_utf8_lossy(&out.stdout).into_owned();
    said.lines()
        .find_map(|l| l.split("steps ").nth(1)?.parse().ok())
        .ok_or(format!("{}: {said}", out.status))
}
