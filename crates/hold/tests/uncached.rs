//! Requirement: the threads that get no cache of large blocks, because every
//! one is taken, are counted, and so are their takes. Its own binary: the
//! counts are the process's.

use std::hint::black_box;
use std::sync::{Arc, Barrier};

use hold::Hold;

#[global_allocator]
static ALLOC: Hold = Hold;

#[test]
fn the_threads_past_the_caches_are_counted() {
    /// More than the caches there are (64).
    const THREADS: u64 = 70;
    let all = Arc::new(Barrier::new(THREADS as usize));
    let threads: Vec<_> = (0..THREADS)
        .map(|_| {
            let all = all.clone();
            std::thread::spawn(move || {
                black_box(vec![1u8; 1 << 20]);
                // Alive together: no cache passes from one to the next.
                all.wait();
                black_box(vec![1u8; 1 << 20]);
                all.wait();
            })
        })
        .collect();
    for t in threads {
        t.join().unwrap();
    }
    let (refused, takes) = hold::uncached();
    // The test's own threads may have caches too.
    assert!(
        (THREADS - 64..=THREADS - 60).contains(&refused),
        "{refused}"
    );
    // Each made both its takes without one.
    assert!(takes >= 2 * (THREADS - 64), "{takes}");
}
