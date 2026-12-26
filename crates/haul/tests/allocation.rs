//! Once it has begun haul allocates nothing, on any thread: what it needs is made
//! with it.

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use haul::{Block, Config, Hauler, Rank, Read, Window};

static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

struct Counting;

// SAFETY: it is the system's allocator.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Relaxed);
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

/// Requirement: reads of all lengths, reranked, cancelled and collected, with
/// blocks that are kept a while and files that are closed, allocate nothing.
#[test]
fn reading_allocates_nothing() {
    const READS: usize = 200;
    const FILE: usize = 16 << 20;
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("haul-allocation");
    std::fs::write(&path, vec![7; FILE]).unwrap();
    for window in [Window::Measured, Window::Fixed(1 << 20)] {
        let config = Config::new().arena(8 << 20).queue(READS).window(window);
        let hauler = Hauler::new(config).unwrap();
        let file = hauler.open(&path).unwrap();
        let mut others: Vec<_> = (0..9).map(|_| hauler.open(&path).unwrap()).collect();
        let mut reads = Vec::with_capacity(READS);
        let mut tickets = Vec::with_capacity(READS);
        let mut kept: [Option<Block>; 4] = [const { None }; 4];
        let mut before = ALLOCATIONS.load(Relaxed);
        for round in 0..300 {
            if cfg!(target_vendor = "apple") && round == 20 {
                // There a lock is made when it is used first.
                before = ALLOCATIONS.load(Relaxed);
            }
            if round > 20
                && let Some(other) = others.pop()
            {
                hauler.close_file(other).unwrap();
            }
            reads.clear();
            tickets.clear();
            reads.extend((0..READS).map(|i| {
                let any = (round * READS + i).wrapping_mul(0x9e37_79b9) >> 7;
                Read {
                    file,
                    at: (any % FILE) as u64,
                    // One in fifty goes to the disk in pieces.
                    len: if i % 50 == 0 {
                        700_000
                    } else {
                        any as u32 % 40_000
                    },
                    rank: Rank {
                        urgent: i % 9 == 0,
                        order: any as u64 % 5,
                    },
                    tag: i as u64,
                }
            }));
            hauler.submit(&reads, &mut tickets).unwrap();
            let last = (tickets[READS - 1], Rank::default());
            hauler.rerank(&[last]).unwrap();
            hauler.cancel(&tickets[READS / 2..READS / 2 + 20]).unwrap();
            for i in 0..READS {
                kept[i % 4] = hauler.next().unwrap().data.ok();
            }
        }
        assert_eq!(ALLOCATIONS.load(Relaxed), before, "{window:?}");
    }
    assert_ne!(ALLOCATIONS.load(Relaxed), 0, "the counter counts");
    std::fs::remove_file(path).unwrap();
}
