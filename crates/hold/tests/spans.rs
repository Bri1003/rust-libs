//! Requirement: large blocks of every size, taken, grown, cut short and given
//! back on many threads at once, some by another thread than took them, never
//! share a byte, keep what was written in them, and are zero when asked to be.
//! Its own binary: the limit and the decay are the process's.

use std::alloc::{GlobalAlloc, Layout};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Duration;

use hold::{Hold, flush_thread, held_large, release, set_decay, set_hold_limit};

static ALLOC: Hold = Hold;

const THREADS: usize = 8;
const ROUNDS: usize = if cfg!(debug_assertions) { 1500 } else { 6000 };

struct Block {
    at: *mut u8,
    layout: Layout,
    mark: u8,
}

// SAFETY: a block is whoever's has it.
unsafe impl Send for Block {}

impl Block {
    /// Its first and last bytes, and one of every page.
    fn places(&self) -> impl Iterator<Item = usize> + use<> {
        let size = self.layout.size();
        (0..size).step_by(4096).chain([size - 1])
    }

    fn fill(&mut self, mark: u8) {
        self.mark = mark;
        // SAFETY: inside the block, the caller's.
        self.places()
            .for_each(|i| unsafe { self.at.add(i).write(mark) });
    }

    fn check(&self, what: &str, size: usize) {
        for i in self.places().filter(|i| *i < size) {
            // SAFETY: as above.
            let found = unsafe { self.at.add(i).read() };
            assert_eq!(found, self.mark, "{what}: byte {i} of {:?}", self.layout);
        }
    }
}

fn storm(t: usize, give: &[Sender<Block>], taken: &Receiver<Block>) {
    let mut seed = (t as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut random = |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 8) as usize % n
    };
    let mut blocks: Vec<Block> = Vec::new();
    for round in 0..ROUNDS {
        let size = (33 << 10 << random(6)) + random(64 << 10);
        let mark = random(255) as u8 + 1;
        // SAFETY: non-zero sizes; a block is given back or resized once, with
        // the layout it has.
        unsafe {
            match random(16) {
                0..6 if blocks.len() < 12 => {
                    let align = [8, 64, 4096, 32 << 10][random(4)];
                    let layout = Layout::from_size_align(size, align).unwrap();
                    let zeroed = random(2) == 0;
                    let at = if zeroed {
                        ALLOC.alloc_zeroed(layout)
                    } else {
                        ALLOC.alloc(layout)
                    };
                    assert!(!at.is_null() && at.addr().is_multiple_of(align));
                    let mut block = Block {
                        at,
                        layout,
                        mark: 0,
                    };
                    if zeroed {
                        let all = std::slice::from_raw_parts(at, size);
                        assert!(all.iter().all(|b| *b == 0), "not zero: {layout:?}");
                    }
                    block.fill(mark);
                    blocks.push(block);
                }
                6..10 if !blocks.is_empty() => {
                    let i = random(blocks.len());
                    let block = &mut blocks[i];
                    block.check("before a resize", usize::MAX);
                    let old = block.layout.size();
                    block.at = ALLOC.realloc(block.at, block.layout, size);
                    assert!(!block.at.is_null());
                    block.layout = Layout::from_size_align(size, block.layout.align()).unwrap();
                    // Its last byte may be where none was marked.
                    for i in (0..old.min(size)).step_by(4096) {
                        assert_eq!(block.at.add(i).read(), block.mark, "after a resize");
                    }
                    block.fill(mark);
                }
                10..12 if !blocks.is_empty() => {
                    let block = blocks.swap_remove(random(blocks.len()));
                    let _ = give[random(THREADS)].send(block);
                }
                12 if round % 64 == 0 => release(),
                _ if !blocks.is_empty() => {
                    let block = blocks.swap_remove(random(blocks.len()));
                    block.check("at its end", usize::MAX);
                    ALLOC.dealloc(block.at, block.layout);
                }
                _ => {}
            }
            for block in taken.try_iter() {
                block.check("from another thread", usize::MAX);
                ALLOC.dealloc(block.at, block.layout);
            }
        }
    }
    for block in blocks {
        block.check("at the end", usize::MAX);
        // SAFETY: as above.
        unsafe { ALLOC.dealloc(block.at, block.layout) };
    }
}

#[test]
fn blocks_of_every_size_never_share_a_byte() {
    // With room for all, with little and memory going back all the time, and
    // with caches or without.
    for (limit, decay, cached) in [(0, 10_000, true), (24 << 20, 1, true), (24 << 20, 1, false)] {
        set_hold_limit(limit);
        set_decay(Duration::from_millis(decay));
        let (give, taken): (Vec<_>, Vec<_>) = (0..THREADS).map(|_| channel()).unzip();
        let threads: Vec<_> = taken
            .into_iter()
            .enumerate()
            .map(|(t, taken)| {
                let give = give.clone();
                std::thread::spawn(move || {
                    if !cached {
                        flush_thread();
                    }
                    storm(t, &give, &taken);
                    drop(give);
                    // Until the last of the others is over.
                    for block in taken {
                        block.check("after the end", usize::MAX);
                        // SAFETY: given back once, with its layout.
                        unsafe { ALLOC.dealloc(block.at, block.layout) };
                    }
                })
            })
            .collect();
        drop(give);
        for t in threads {
            t.join().unwrap();
        }
        if limit != 0 {
            assert!(held_large() <= limit, "{} held", held_large());
        }
        release();
        assert_eq!(held_large(), 0, "memory lost count of");
    }
}
