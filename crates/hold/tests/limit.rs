//! Requirement: threads that free large blocks at the same moment do not
//! hold more than the limit between them. Its own binary: the limit is the
//! process's.

use std::sync::{Arc, Barrier};
use std::time::Duration;

use hold::{Hold, flush_thread, held_large, release, set_decay, set_hold_limit};

#[global_allocator]
static ALLOC: Hold = Hold;

const THREADS: usize = 16;
const BLOCK: usize = 1 << 20;

#[test]
fn frees_at_the_same_moment_stay_under_the_limit() {
    set_decay(Duration::MAX);
    // Without caches the blocks go to the shared lists; with them, each
    // thread's cache takes one (an eighth of the limit).
    for (cached, limit) in [(false, 2 << 20), (true, 9 << 20)] {
        set_hold_limit(limit);
        for round in 0..200 {
            release();
            let gate = Arc::new(Barrier::new(THREADS + 1));
            let threads: Vec<_> = (0..THREADS)
                .map(|_| {
                    let gate = Arc::clone(&gate);
                    std::thread::spawn(move || {
                        if !cached {
                            flush_thread();
                        }
                        let block = vec![1u8; BLOCK];
                        gate.wait();
                        drop(block);
                        gate.wait();
                        // Alive until the count is read.
                        gate.wait();
                    })
                })
                .collect();
            gate.wait();
            gate.wait();
            let held = held_large();
            gate.wait();
            for t in threads {
                t.join().unwrap();
            }
            assert!(
                held <= limit,
                "round {round}, caches {cached}: {held} bytes held, limit {limit}"
            );
        }
    }
}
