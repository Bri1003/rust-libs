//! Hold against mimalloc and the system allocator, one process per case so
//! that neither time nor memory of one leaks into the next.
//!
//! `cargo bench -p hold` runs every case of every allocator; `cargo bench
//! -p hold -- <case>` only the cases whose name contains it.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::sync_channel;
use std::time::{Duration, Instant};

const ALLOCATORS: [&str; 3] = ["hold", "mimalloc", "system"];

const CASES: [&str; 29] = [
    "small-pair",
    "small-churn",
    "aligned-small",
    "medium-churn",
    "large-reuse",
    "large-staggered",
    "large-vary",
    "big-vary",
    "aligned",
    "realloc-large",
    "mt-churn",
    "cross-thread",
    "larson",
    "thread-turnover",
    "realloc-grow",
    "burst",
    "mt-burst",
    "mt-large-pair",
    "mt-large-churn",
    "mt-large-grow",
    "cross-large",
    "mt-cross-medium",
    "mt-cross-large",
    "first-large",
    "live-medium",
    "live-large",
    "arrays",
    "tail-phases",
    "tail-event",
];

#[derive(Clone, Copy)]
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 as usize
    }

    /// A size in `lo .. hi`, each doubling as likely as the next.
    fn size(&mut self, lo: usize, hi: usize) -> usize {
        let doublings = (hi / lo).ilog2() as usize;
        let base = lo << (self.next() % doublings);
        base + self.next() % base
    }
}

#[derive(Clone, Copy)]
struct Block {
    at: usize,
    size: usize,
}

const NONE: Block = Block { at: 0, size: 0 };

fn layout(size: usize) -> Layout {
    Layout::from_size_align(size, 8).unwrap()
}

/// One byte written every 4 KiB of `at + from .. at + to`. Not inlined, so
/// every allocator pays the same code for it.
///
/// # Safety
/// The range is inside a block.
#[inline(never)]
unsafe fn touch(at: *mut u8, from: usize, to: usize) {
    for i in (from..to).step_by(4096) {
        // SAFETY: by the caller.
        unsafe { at.add(i).write(1) };
    }
}

/// A block, one byte written every 4 KiB as a user of it would.
fn take<A: GlobalAlloc>(a: &A, size: usize) -> Block {
    // SAFETY: a non-zero size.
    let at = unsafe { a.alloc(layout(size)) };
    assert!(!at.is_null());
    // SAFETY: the block has `size` bytes.
    unsafe { touch(at, 0, size) };
    Block {
        at: black_box(at) as usize,
        size,
    }
}

fn give<A: GlobalAlloc>(a: &A, b: Block) {
    if b.at != 0 {
        // SAFETY: taken with this layout and given back once.
        unsafe { a.dealloc(b.at as *mut u8, layout(b.size)) };
    }
}

/// `ops` replacements of a random block of a working set of `live`.
fn churn<A: GlobalAlloc>(
    a: &A,
    set: &mut [Block],
    ops: usize,
    lo: usize,
    hi: usize,
    rng: &mut Rng,
) {
    for _ in 0..ops {
        let i = rng.next() % set.len();
        give(a, set[i]);
        set[i] = take(a, rng.size(lo, hi));
    }
}

/// `f` on every thread, each told its number.
fn on_all(threads: usize, f: impl Fn(usize) + Sync) {
    std::thread::scope(|s| {
        for t in 0..threads {
            let f = &f;
            s.spawn(move || f(t));
        }
    });
}

/// The longest take or give so far, in nanoseconds: of the cases that time
/// each of them.
static WORST: AtomicU64 = AtomicU64::new(0);

/// The time of the part of a case that counts, if not all of it does.
static CHURN: AtomicU64 = AtomicU64::new(0);

fn timed<R>(f: impl FnOnce() -> R) -> R {
    let start = Instant::now();
    let out = f();
    WORST.fetch_max(start.elapsed().as_nanos() as u64, Relaxed);
    out
}

/// Another block in the place of this one, its bytes left alone: the system's
/// time to give them is not the allocator's.
fn timed_turn<A: GlobalAlloc>(a: &A, b: &mut Block, size: usize) {
    timed(|| give(a, *b));
    // SAFETY: a non-zero size.
    let at = timed(|| unsafe { a.alloc(layout(size)) });
    assert!(!at.is_null());
    *b = Block {
        at: at as usize,
        size,
    };
}

/// Runs the case and says how many operations it did.
fn run<A: GlobalAlloc + Sync>(a: &A, case: &str) -> usize {
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    match case {
        "small-pair" => {
            let n = 20_000_000;
            for _ in 0..n {
                give(a, take(a, black_box(64)));
            }
            n
        }
        "small-churn" => {
            let mut set = vec![NONE; 10_000];
            churn(a, &mut set, 10_000_000, 16, 1024, &mut rng);
            set.into_iter().for_each(|b| give(a, b));
            10_000_000
        }
        "aligned-small" => {
            // Blocks of 128 bytes aligned to a line of the cache.
            let layout = Layout::from_size_align(128, 64).unwrap();
            let mut set = vec![0usize; 300];
            let n = 10_000_000;
            for _ in 0..n {
                let i = rng.next() % set.len();
                // SAFETY: a non-zero size; each block is given back once.
                unsafe {
                    if set[i] != 0 {
                        a.dealloc(set[i] as *mut u8, layout);
                    }
                    let at = a.alloc(layout);
                    assert!(!at.is_null());
                    at.write(1);
                    set[i] = at as usize;
                }
            }
            for at in set.into_iter().filter(|at| *at != 0) {
                // SAFETY: as above.
                unsafe { a.dealloc(at as *mut u8, layout) };
            }
            n
        }
        "medium-churn" => {
            let mut set = vec![NONE; 500];
            churn(a, &mut set, 1_000_000, 4096, 128 << 10, &mut rng);
            set.into_iter().for_each(|b| give(a, b));
            1_000_000
        }
        "large-reuse" => {
            let n = 2_000_000;
            for i in 0..n {
                give(a, take(a, (192 << 10) + (i % 7) * 1000));
            }
            n
        }
        "large-staggered" => {
            // As large-reuse, a line further on at each write: writes
            // exactly 4 KiB apart all fall in one set of the cache.
            let n = 2_000_000;
            for i in 0..n {
                let size = (192 << 10) + (i % 7) * 1000;
                // SAFETY: a non-zero size; the writes are inside the block,
                // which is given back once.
                unsafe {
                    let at = black_box(a.alloc(layout(size)));
                    assert!(!at.is_null());
                    for k in 0..47 {
                        at.add(k * 4160).write(1);
                    }
                    a.dealloc(at, layout(size));
                }
            }
            n
        }
        "large-vary" => {
            // A block of one class asked each time for another size.
            let n = 20_000;
            for i in 0..n {
                give(a, take(a, (1 << 20) + (i % 5) * 40_000));
            }
            n
        }
        "big-vary" => {
            // Blocks of 32 to 68 MiB, one at a time.
            let n = 300;
            for i in 0..n {
                give(a, take(a, (32 << 20) + (i % 13) * (3 << 20)));
            }
            n
        }
        "aligned" => {
            // Blocks of 128 KiB aligned to 64, as a graphics card asks for.
            let layout = Layout::from_size_align(128 << 10, 64 << 10).unwrap();
            let mut set = vec![0usize; 300];
            let n = 100_000;
            for _ in 0..n {
                let i = rng.next() % set.len();
                // SAFETY: a non-zero size; each block is given back once.
                unsafe {
                    if set[i] != 0 {
                        a.dealloc(set[i] as *mut u8, layout);
                    }
                    let at = a.alloc(layout);
                    assert!(!at.is_null());
                    at.write(1);
                    set[i] = at as usize;
                }
            }
            for at in set.into_iter().filter(|at| *at != 0) {
                // SAFETY: as above.
                unsafe { a.dealloc(at as *mut u8, layout) };
            }
            n
        }
        "realloc-large" => {
            // A buffer growing from 256 KiB to 4 MiB by a tenth at a time.
            let n = 300;
            let mut ops = 0;
            for _ in 0..n {
                let mut b = take(a, 256 << 10);
                while b.size < 4 << 20 {
                    let size = b.size + b.size / 10;
                    // SAFETY: the block has this layout; the new size is not 0.
                    let at = unsafe { a.realloc(b.at as *mut u8, layout(b.size), size) };
                    assert!(!at.is_null());
                    // SAFETY: the block has grown from `b.size` to `size`.
                    unsafe { touch(at, b.size, size) };
                    b = Block {
                        at: at as usize,
                        size,
                    };
                    ops += 1;
                }
                give(a, b);
            }
            ops
        }
        "mt-churn" => {
            on_all(threads, |t| {
                let mut rng = Rng(t as u64 * 7919 + 1);
                let mut set = vec![NONE; 2000];
                churn(a, &mut set, 2_000_000, 16, 2048, &mut rng);
                set.into_iter().for_each(|b| give(a, b));
            });
            2_000_000 * threads
        }
        "cross-thread" => {
            let pairs = (threads / 2).max(1);
            std::thread::scope(|s| {
                for t in 0..pairs {
                    let (tx, rx) = sync_channel::<Vec<Block>>(4);
                    s.spawn(move || {
                        let mut rng = Rng(t as u64 * 7919 + 1);
                        for _ in 0..1000 {
                            let batch = (0..1000).map(|_| take(a, rng.size(16, 1024))).collect();
                            tx.send(batch).unwrap();
                        }
                    });
                    s.spawn(move || {
                        for batch in rx {
                            batch.into_iter().for_each(|b| give(a, b));
                        }
                    });
                }
            });
            1_000_000 * pairs
        }
        "larson" => {
            // A working set handed from a thread that ends to the next one.
            on_all(threads, |t| {
                let mut set = vec![NONE; 1000];
                for generation in 0..20 {
                    set = std::thread::scope(|g| {
                        g.spawn(move || {
                            let mut rng = Rng((t * 31 + generation) as u64 + 1);
                            churn(a, &mut set, 50_000, 16, 2048, &mut rng);
                            set
                        })
                        .join()
                        .unwrap()
                    });
                }
                set.into_iter().for_each(|b| give(a, b));
            });
            1_000_000 * threads
        }
        "thread-turnover" => {
            let n = 2000;
            for _ in 0..n {
                std::thread::scope(|s| {
                    s.spawn(|| {
                        let set: Vec<Block> = (0..100).map(|i| take(a, 32 << (i % 8))).collect();
                        set.into_iter().for_each(|b| give(a, b));
                    });
                });
            }
            n * 100
        }
        "realloc-grow" => {
            let n = 3000;
            for _ in 0..n {
                let mut size = 16;
                let mut b = take(a, size);
                while size < 1 << 20 {
                    // SAFETY: the block has this layout; the new size is not 0.
                    let at = unsafe { a.realloc(b.at as *mut u8, layout(size), size * 2) };
                    assert!(!at.is_null());
                    // SAFETY: the block has grown to twice `size`.
                    unsafe { touch(at, size, size * 2) };
                    size *= 2;
                    b = Block {
                        at: at as usize,
                        size,
                    };
                }
                give(a, b);
            }
            n * 16
        }
        "burst" => {
            let rounds = 200;
            let mut set = Vec::with_capacity(5000);
            for _ in 0..rounds {
                let mut rng = Rng(42);
                for i in 0..5000 {
                    let size = if i % 50 == 0 {
                        rng.size(4096, 512 << 10)
                    } else {
                        rng.size(16, 2048)
                    };
                    set.push(take(a, size));
                }
                set.drain(..).for_each(|b| give(a, b));
            }
            rounds * 5000
        }
        "mt-burst" => {
            // Every thread fills pages and empties them again.
            on_all(threads, |_| {
                let mut set = Vec::with_capacity(1000);
                for _ in 0..1000 {
                    set.extend((0..1000).map(|_| take(a, 3000)));
                    set.drain(..).for_each(|b| give(a, b));
                }
            });
            1_000_000 * threads
        }
        "mt-large-pair" => {
            on_all(threads, |_| {
                for _ in 0..100_000 {
                    // SAFETY: a non-zero size; the block is given back once.
                    unsafe {
                        let at = black_box(a.alloc(layout(1 << 20)));
                        assert!(!at.is_null());
                        at.write(1);
                        a.dealloc(at, layout(1 << 20));
                    }
                }
            });
            100_000 * threads
        }
        "mt-large-churn" => {
            on_all(threads, |t| {
                let mut rng = Rng(t as u64 * 7919 + 1);
                let mut set = vec![NONE; 4];
                churn(a, &mut set, 50_000, 64 << 10, 2 << 20, &mut rng);
                set.into_iter().for_each(|b| give(a, b));
            });
            50_000 * threads
        }
        "mt-large-grow" => {
            // Jobs of different sizes side by side, each with buffers that
            // double up to 1-16 MiB among blocks that last less: what one job
            // leaves free is in pieces of the wrong size, or with another thread.
            const JOBS: usize = 300;
            let ops = AtomicU64::new(0);
            on_all(8, |t| {
                let mut rng = Rng(t as u64 * 7919 + 1);
                let mut set = vec![NONE; 8];
                let mut buffers = Vec::new();
                for _ in 0..JOBS {
                    for _ in 0..1 + rng.next() % 10 {
                        let most = (1 << 20) << (rng.next() % 5);
                        let mut b = take(a, 128 << 10);
                        while b.size < most {
                            let size = b.size * 2;
                            // SAFETY: the block has this layout; the new size
                            // is not 0.
                            let at = unsafe { a.realloc(b.at as *mut u8, layout(b.size), size) };
                            assert!(!at.is_null());
                            // SAFETY: the block has grown from `b.size` to `size`.
                            unsafe { touch(at, b.size, size) };
                            b = Block {
                                at: at as usize,
                                size,
                            };
                            churn(a, &mut set, 4, 64 << 10, 2 << 20, &mut rng);
                            ops.fetch_add(5, Relaxed);
                        }
                        buffers.push(b);
                    }
                    buffers.drain(..).for_each(|b| give(a, b));
                }
                set.into_iter().for_each(|b| give(a, b));
            });
            ops.into_inner() as usize
        }
        "cross-large" => {
            // A thread fills blocks, another gives them back.
            let n = 20_000;
            let (tx, rx) = sync_channel::<Block>(8);
            std::thread::scope(|s| {
                s.spawn(|| rx.into_iter().for_each(|b| give(a, b)));
                for _ in 0..n {
                    tx.send(take(a, 1 << 20)).unwrap();
                }
                drop(tx);
            });
            n
        }
        "mt-cross-medium" | "mt-cross-large" => {
            // As cross-large, of many sizes and with eight pairs side by side:
            // half of the threads have all they gave back in hand, and the others
            // need it.
            const ROUNDS: usize = 3000;
            const BATCH: usize = 20;
            let (lo, hi) = if case == "mt-cross-large" {
                (64 << 10, 512 << 10)
            } else {
                (32 << 10, 64 << 10)
            };
            on_all(8, |t| {
                let (tx, rx) = sync_channel::<Vec<Block>>(4);
                std::thread::scope(|s| {
                    s.spawn(|| rx.into_iter().flatten().for_each(|b| give(a, b)));
                    let mut rng = Rng(t as u64 * 7919 + 1);
                    for _ in 0..ROUNDS {
                        let batch = (0..BATCH).map(|_| take(a, rng.size(lo, hi)));
                        tx.send(batch.collect()).unwrap();
                    }
                    drop(tx);
                });
            });
            8 * ROUNDS * BATCH
        }
        "first-large" => {
            // Memory never used before: a gigabyte of blocks nobody gives back.
            let set: Vec<Block> = (0..4000)
                .map(|_| take(a, rng.size(64 << 10, 512 << 10)))
                .collect();
            set.len()
        }
        "live-medium" | "live-large" => {
            // Half a gigabyte or more of live blocks, replaced at random.
            let (live, lo, hi) = if case == "live-large" {
                (6000, 64 << 10, 256 << 10)
            } else {
                (11_000, 32 << 10, 64 << 10)
            };
            let mut set: Vec<Block> = (0..live).map(|_| take(a, rng.size(lo, hi))).collect();
            let start = Instant::now();
            churn(a, &mut set, 500_000, lo, hi, &mut rng);
            CHURN.store(start.elapsed().as_nanos() as u64, Relaxed);
            set.into_iter().for_each(|b| give(a, b));
            500_000
        }
        "arrays" => {
            // Reads of the same index of 32 arrays, one after the other, all
            // of them in the second cache: what each read costs is up to where
            // the arrays begin.
            let arrays: Vec<Block> = (0..32).map(|_| take(a, 300 << 10)).collect();
            for b in &arrays {
                // SAFETY: the block has `b.size` bytes.
                unsafe { (b.at as *mut u8).write_bytes(1, b.size) };
            }
            let words = (16 << 10) / 8;
            let rounds = 2000;
            let mut sum = 0u64;
            for _ in 0..rounds {
                for i in 0..words {
                    for b in &arrays {
                        // SAFETY: inside the block, whose bytes have all been
                        // given a value.
                        sum = sum.wrapping_add(unsafe { (b.at as *const u64).add(i).read() });
                    }
                }
            }
            black_box(sum);
            arrays.into_iter().for_each(|b| give(a, b));
            rounds * words * 32
        }
        "tail-phases" => {
            // Phases that take turns, each with 100 MiB of blocks of its own
            // sizes.
            let mut ops = 0;
            for phase in 0..24 {
                let lo = (64 << 10) << (phase % 3);
                let mut set = Vec::new();
                let mut total = 0;
                while total < 100 << 20 {
                    set.push(NONE);
                    total += rng.size(lo, lo * 16);
                }
                for _ in 0..20_000 {
                    let i = rng.next() % set.len();
                    timed_turn(a, &mut set[i], rng.size(lo, lo * 16));
                    // SAFETY: the block has `size` bytes.
                    unsafe { touch(set[i].at as *mut u8, 0, set[i].size) };
                    ops += 1;
                }
                set.into_iter().for_each(|b| timed(|| give(a, b)));
            }
            ops
        }
        "tail-event" => {
            // 600 MB of small blocks of something that is over, then light
            // work while their memory goes back to the system.
            hold::set_decay(Duration::from_millis(300));
            let event: Vec<Block> = (0..600_000).map(|_| take(a, 1000)).collect();
            event.into_iter().for_each(|b| give(a, b));
            let mut set = vec![NONE; 3000];
            let start = Instant::now();
            let mut ops = 0;
            while start.elapsed() < Duration::from_secs(4) {
                let i = rng.next() % set.len();
                timed_turn(a, &mut set[i], rng.size(16, 64 << 10));
                ops += 1;
            }
            set.into_iter().for_each(|b| give(a, b));
            ops
        }
        _ => panic!("no case {case}"),
    }
}

/// Peak resident and current private bytes of the process; not a number
/// where the system does not say.
#[cfg(windows)]
fn memory() -> (f64, f64) {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: a struct of integers, filled by the call.
    unsafe {
        let mut c: PROCESS_MEMORY_COUNTERS = std::mem::zeroed();
        let size = size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
        K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, size);
        (mib(c.PeakWorkingSetSize), mib(c.PagefileUsage))
    }
}

#[cfg(not(windows))]
fn memory() -> (f64, f64) {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let of = |key: &str| {
        status
            .lines()
            .find_map(|l| l.strip_prefix(key))
            .and_then(|v| v.split_whitespace().next()?.parse::<usize>().ok())
            .map_or(f64::NAN, |kib| mib(kib * 1024))
    };
    (of("VmHWM:"), of("VmRSS:"))
}

fn mib(bytes: usize) -> f64 {
    (bytes >> 20) as f64
}

fn child(allocator: &str, case: &str) {
    let start = Instant::now();
    let ops = match allocator {
        "hold" => run(&hold::Hold, case),
        "mimalloc" => run(&mimalloc::MiMalloc, case),
        "system" => run(&System, case),
        _ => panic!("no allocator {allocator}"),
    };
    let ns = match CHURN.load(Relaxed) {
        0 => start.elapsed().as_nanos() as f64,
        part => part as f64,
    } / ops as f64;
    let (peak, kept) = memory();
    println!("{ns} {peak} {kept} {}", WORST.load(Relaxed) / 1000);
}

fn main() {
    let args: Vec<String> = std::env::args()
        .skip(1)
        .filter(|a| a != "--bench")
        .collect();
    if args.first().is_some_and(|a| a == "--child") {
        child(&args[1], &args[2]);
        return;
    }
    let runs: usize = std::env::var("RUNS")
        .ok()
        .and_then(|r| r.parse().ok())
        .unwrap_or(3);
    let exe = std::env::current_exe().unwrap();
    println!(
        "{:16} {:9} {:>10} {:>9} {:>9} {:>9}",
        "case", "allocator", "ns/op", "peak MiB", "kept MiB", "worst us"
    );
    for case in CASES {
        if !args.is_empty() && !args.iter().any(|f| case.contains(f.as_str())) {
            continue;
        }
        // The allocators take turns, so a change of the machine's pace
        // falls on all of them; the median run of each is shown.
        let mut results = [const { Vec::new() }; ALLOCATORS.len()];
        for _ in 0..runs {
            for (i, allocator) in ALLOCATORS.iter().enumerate() {
                let out = std::process::Command::new(&exe)
                    .args(["--child", allocator, case])
                    .output()
                    .unwrap();
                assert!(out.status.success(), "{allocator} {case}: {out:?}");
                let text = String::from_utf8(out.stdout).unwrap();
                let v: Vec<f64> = text
                    .split_whitespace()
                    .map(|x| x.parse().unwrap())
                    .collect();
                results[i].push((v[0], v[1], v[2], v[3]));
            }
        }
        for (allocator, mut r) in ALLOCATORS.iter().zip(results) {
            r.sort_by(|a, b| a.0.total_cmp(&b.0));
            let (ns, peak, kept, _) = r[r.len() / 2];
            // The longest of a run says less than the rest: its median too.
            r.sort_by(|a, b| a.3.total_cmp(&b.3));
            let worst = r[r.len() / 2].3;
            println!("{case:16} {allocator:9} {ns:10.1} {peak:9} {kept:9} {worst:9}");
        }
    }
}
