//! Whose the pages are. Not in `store.rs`, which `tests/loom.rs` compiles with
//! locks that work only in its models.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use crate::block::Block;
use crate::memory::Memory;
use crate::plan::{PAGE, View};
use crate::rng::{Rng, Seed};
use crate::store::{LOOK, Store};

/// A store and how many times it called.
fn store(pages: u32) -> (Arc<Store>, Arc<AtomicU32>) {
    let calls = Arc::new(AtomicU32::new(0));
    let wake = {
        let calls = calls.clone();
        Box::new(move || {
            calls.fetch_add(1, Relaxed);
        })
    };
    let store = Store::new(Memory::new(pages).unwrap(), wake);
    (Arc::new(store), calls)
}

fn view(page: u32, skip: usize, len: usize) -> View {
    View {
        at: page as usize * PAGE + skip,
        len: len as u32,
    }
}

/// Requirement: a page is free when the last with bytes in it lets it go,
/// and those with nobody's bytes when the read ends.
#[test]
fn a_page_is_free_when_nobody_is_in_it() {
    let (store, _) = store(16);
    let run = store.pages().take(6, false).unwrap();
    // The second and the third share a page; the last page is nobody's.
    let views = [(0, 10, PAGE), (2, 5, PAGE), (3, 100, PAGE)];
    let [a, b, c] = views.map(|(page, skip, len)| Block::new(&store, view(run + page, skip, len)));
    store.pages().let_go(run, 6);
    assert_eq!(store.pages().unused(), 16 - 5);
    drop(b);
    assert_eq!(store.pages().unused(), 16 - 4);
    drop(c);
    assert_eq!(store.pages().unused(), 16 - 2);
    drop(a);
    assert_eq!(store.pages().unused(), 16);
}

/// Requirement: the others never have the pages kept for the urgent, which
/// have them only when the rest is full.
#[test]
fn some_pages_are_for_the_urgent() {
    let (store, _) = store(64);
    assert_eq!(store.longest(), 32);
    let mut pages = store.pages();
    let first = pages.take(8, true).unwrap();
    assert!(first < 56);
    assert!(pages.take(48, false).is_some_and(|at| at < 56));
    assert_eq!((pages.take(1, false), pages.take(9, true)), (None, None));
    assert_eq!(pages.take(8, true), Some(56));
    assert_eq!(pages.take(1, true), None);
    pages.let_go(56, 8);
    assert_eq!(pages.take(1, false), None);
    assert_eq!(pages.take(8, true), Some(56));
}

/// Requirement: the thread that waits for memory is called once there is
/// enough in a row for it, and only then.
#[test]
fn who_waits_is_called_when_there_is_enough() {
    let (store, calls) = store(64);
    let blocks: Vec<Block> = (0..7)
        .map(|_| {
            let at = store.pages().take(8, false).unwrap();
            let block = Block::new(&store, view(at, 0, 8 * PAGE));
            store.pages().let_go(at, 8);
            block
        })
        .collect();
    let mut blocks = blocks.into_iter().map(Some).collect::<Vec<_>>();
    blocks[0] = None;
    assert_eq!(calls.load(Relaxed), 0, "nobody waits");
    assert_eq!(store.pages().take(16, false), None);
    for (gone, called) in [(2, 0), (4, 0), (3, 1), (6, 1)] {
        blocks[gone] = None;
        assert_eq!(calls.load(Relaxed), called, "{gone}");
    }
    assert!(store.pages().take(24, false).is_some());
}

/// Requirement: whoever takes pages, lets them go or waits with a place kept, no
/// page is lost or of two; and who asked in vain is called as soon as there is
/// what it asked for.
#[test]
fn no_page_is_lost_and_nobody_is_forgotten() {
    const PAGES: u32 = 96;
    const MAIN: usize = 84;
    for seed in 0..if cfg!(miri) { 3 } else { 2000 } {
        let _seed = Seed(seed);
        let mut rng = Rng::new(seed);
        let (store, _) = store(PAGES);
        let mut pages = store.pages();
        let mut used = [false; PAGES as usize];
        let mut taken: Vec<(u32, u32)> = Vec::new();
        // Asked for in vain, and the one that waits.
        let mut asked: Vec<(u32, bool)> = Vec::new();
        let mut first: Option<(u32, bool)> = None;
        for _ in 0..300 {
            match rng.below(9) {
                0 => {
                    if rng.one_in(3) {
                        pages.give_way();
                    } else {
                        let some = (1 + rng.below(48) as u32, rng.one_in(3));
                        first = rng.one_in(2).then_some(some);
                        pages.wait(first);
                    }
                    asked.clear();
                    pages.look_again();
                }
                1..=4 => {
                    let most = 1 + rng.below(30);
                    let count = 1 + rng.below(most) as u32;
                    let urgent = rng.one_in(5);
                    // The first of all is asked for before the others.
                    let mut got = None;
                    if let Some((count, urgent)) = first {
                        let place = pages.take_place(count, urgent);
                        got = place.map(|at| (at, count, urgent));
                        if got.is_some() {
                            first = None;
                            pages.wait(None);
                        }
                    }
                    if got.is_none() {
                        got = pages.take(count, urgent).map(|at| (at, count, urgent));
                        if got.is_none() {
                            asked.push((count, urgent));
                        }
                    }
                    if let Some((at, count, urgent)) = got {
                        // Whoever asked before asks again.
                        asked.clear();
                        let mine = &mut used[at as usize..(at + count) as usize];
                        assert!(mine.iter().all(|used| !used));
                        assert!(at + count <= MAIN as u32 || urgent);
                        mine.fill(true);
                        taken.push((at, count));
                    }
                }
                _ if taken.is_empty() => {}
                _ => {
                    let one = rng.below(taken.len() as u64) as usize;
                    let (at, count) = taken.swap_remove(one);
                    used[at as usize..(at + count) as usize].fill(false);
                    if pages.let_go(at, count) {
                        asked.clear();
                    } else {
                        for (count, urgent) in &asked {
                            assert_eq!(pages.take(*count, *urgent), None);
                        }
                    }
                }
            }
            let free = used.iter().filter(|used| !**used).count();
            assert_eq!(pages.unused() as usize, free);
        }
        for (at, count) in taken {
            pages.let_go(at, count);
        }
        pages.wait(None);
        assert_eq!(pages.take(MAIN as u32, false), Some(0));
        assert_eq!(pages.take(PAGES - MAIN as u32, true), Some(MAIN as u32));
    }
}

/// Requirement: the place kept for who waits is where the fewest pages are held,
/// those held for long counting most; it is another when so much has gone by, with
/// nobody leaving it, that who is there may never go; and it stays for another who
/// wants as much.
#[test]
fn a_place_is_kept_for_who_waits() {
    let (store, calls) = store(64);
    let mut pages = store.pages();
    // Of the 56: all are taken but the last 6, by blocks of 5.
    let blocks: Vec<u32> = (0..10).map(|_| pages.take(5, false).unwrap()).collect();
    assert_eq!(blocks, (0..10).map(|i| i * 5).collect::<Vec<_>>());
    assert_eq!(pages.take(20, false), None);
    pages.wait(Some((20, false)));
    // An eighth of the arena goes to others, there and gone.
    for _ in 0..8 {
        let one = pages.take(1, false).unwrap();
        pages.let_go(one, 1);
    }
    // The place is the last 20 pages: 6 are free, and nobody else has them.
    assert_eq!((pages.take(1, false), pages.unused()), (None, 14));
    assert!(pages.take(1, true).is_some_and(|at| at >= 56));
    pages.wait(Some((20, false)));
    pages.let_go(0, 5);
    assert_eq!(pages.take_place(20, false), None);
    for at in [40, 45] {
        assert!(!pages.let_go(at, 5));
    }
    assert_eq!(pages.take_place(20, false), None);
    assert!(pages.let_go(35, 5), "it is told");
    assert_eq!(pages.take_place(20, false), Some(36));
    drop(pages);
    assert_eq!(calls.load(Relaxed), 0);

    // One who never goes is in the place: another is found.
    let (store, _) = self::store(64);
    let mut pages = store.pages();
    assert_eq!(pages.take(56, false), Some(0));
    for (at, count) in [(0, 15), (16, 24), (41, 15)] {
        pages.let_go(at, count);
    }
    pages.wait(Some((30, false)));
    let mut gone = 0;
    let place = loop {
        if let Some(place) = pages.take_place(30, false) {
            break place;
        }
        let one = pages.take(1, false).unwrap();
        pages.let_go(one, 1);
        gone += 1;
        // The other that is held goes, after the place was chosen.
        if gone == 20 {
            pages.let_go(40, 1);
        }
    };
    assert_eq!((place, gone), (16, 8 + 2 * 64));

    // Given up, it is of all again, and there is another only later than before.
    let (store, _) = self::store(64);
    let mut pages = store.pages();
    assert_eq!(pages.take(28, false), Some(0));
    pages.wait(Some((32, false)));
    for later in [8, 16, 32] {
        for _ in 0..later {
            assert!(!pages.keeps_place());
            let one = pages.take(1, false).unwrap();
            pages.let_go(one, 1);
        }
        assert!(pages.keeps_place());
        assert_eq!(pages.take(28, false), None);
        pages.give_way();
        assert_eq!(pages.unused(), 64 - 28);
    }
    assert_eq!(pages.take(28, false), Some(28));
}

/// Requirement: in an arena that is always full, whatever the order in which blocks
/// are let go, a read of any length has its pages after no more than twenty arenas
/// have gone to others: twice what the last of all those in a place takes to go. With
/// some blocks that are never let go it is no more than eighty, if there is a place
/// without them: one after the other is left.
#[test]
#[cfg_attr(miri, ignore = "long, and nothing unsafe is new in it")]
fn a_place_that_empties_is_not_left() {
    for (arena, block, stay) in [
        (1u32 << 14, 4, 0),
        (1 << 16, 4, 0),
        (1 << 16, 32, 0),
        (1 << 14, 32, 4),
        (1 << 16, 32, 4),
        (1 << 16, 32, 32),
    ] {
        let main = arena - arena / 8;
        for count in [64, 256, 1024, 4096, arena / 2] {
            for seed in 0..6 {
                let _seed = Seed(seed);
                let mut rng = Rng::new(seed);
                let (store, _) = store(arena);
                let mut pages = store.pages();
                let mut taken: Vec<u32> = std::iter::from_fn(|| pages.take(block, false)).collect();
                let mut kept: Vec<u32> = (0..stay)
                    .map(|_| taken.swap_remove(rng.below(taken.len() as u64) as usize))
                    .collect();
                kept.sort_unstable();
                let ends = kept.iter().copied().chain([main]);
                let starts = [0].into_iter().chain(kept.iter().map(|at| at + block));
                if starts.zip(ends).all(|(start, end)| end - start < count) {
                    continue;
                }
                pages.wait(Some((count, false)));
                let mut gone = 0;
                while pages.take_place(count, false).is_none() {
                    while let Some(at) = pages.take(block, false) {
                        taken.push(at);
                        gone += block;
                    }
                    let one = rng.below(taken.len() as u64) as usize;
                    pages.let_go(taken.swap_remove(one), block);
                    let arenas = gone / arena;
                    let most = if stay == 0 { 20 } else { 80 };
                    assert!(arenas < most, "{count} of {arena}, {block}, {stay}");
                }
            }
        }
    }
}

/// Requirement: that another read becomes the first does not make the wait start again:
/// if they changed all the time none would ever have a place.
#[test]
fn another_first_goes_on_waiting() {
    let (store, _) = store(64);
    let mut pages = store.pages();
    // Of the 56, that last are free.
    assert_eq!(pages.take(50, false), Some(0));
    // An eighth of the arena goes to others, there and gone.
    for i in 0..8 {
        assert!(!pages.keeps_place(), "{i}");
        pages.wait(Some((12 + i, false)));
        let one = pages.take(1, false).unwrap();
        pages.let_go(one, 1);
    }
    assert!(pages.keeps_place());
}

/// Requirement: the place of an urgent read is there as soon as it waits, for one
/// that is as long as the first before it too, and nobody has it before.
#[test]
fn the_urgent_have_a_place_at_once() {
    let (store, _) = store(64);
    let mut pages = store.pages();
    let blocks: Vec<u32> = (0..14).map(|_| pages.take(4, false).unwrap()).collect();
    assert_eq!(pages.take(12, true), None);
    pages.wait(Some((12, false)));
    assert!(!pages.keeps_place());
    pages.wait(Some((12, true)));
    assert!(pages.keeps_place());
    // Another that is first after it does not wait from the start.
    pages.wait(Some((13, false)));
    assert!(pages.keeps_place());
    // While the program keeps its blocks the place is given up again and again, for
    // hours if need be.
    for _ in 0..100 {
        pages.wait(Some((12, true)));
        assert!(pages.keeps_place());
        pages.give_way();
    }
    pages.wait(Some((12, true)));
    for at in &blocks[..3] {
        assert_eq!(pages.take_place(12, true), None);
        pages.let_go(*at, 4);
        assert_eq!(pages.take(1, false), None);
    }
    assert_eq!(pages.take_place(12, true), Some(0));
}

/// Requirement: in a large arena a place is chosen in a part of it, so that it
/// takes no longer than in a small one, and each time in the next.
#[test]
#[cfg_attr(miri, ignore = "long, and nothing unsafe is new in it")]
fn a_place_is_looked_for_in_a_part() {
    let (store, _) = store(4 * LOOK);
    let mut pages = store.pages();
    let blocks: Vec<u32> = std::iter::from_fn(|| pages.take(64, false)).collect();
    // One is free in the first part and one in the third.
    let holes = [blocks[10], blocks[10 + 2 * LOOK as usize / 64]];
    for hole in holes {
        pages.let_go(hole, 64);
    }
    // Of the fourth part there is half. The last is longer than a part.
    for (count, hole) in [
        (100, Some(0)),
        (101, None),
        (102, Some(1)),
        (103, None),
        (104, Some(0)),
        (LOOK + 64, Some(0)),
    ] {
        pages.wait(Some((count, true)));
        let mut free: Vec<u32> = std::iter::from_fn(|| pages.take(64, false)).collect();
        free.sort_unstable();
        let mut others = holes.to_vec();
        if let Some(hole) = hole {
            others.remove(hole);
        }
        assert_eq!(free, others, "{count}");
        for block in free {
            pages.let_go(block, 64);
        }
    }
}

/// Requirement: the memory lives as long as its last block.
#[test]
fn a_block_keeps_the_memory() {
    let (store, _) = store(8);
    let at = store.pages().take(1, false).unwrap();
    let block = Block::new(&store, view(at, 1, 7));
    store.pages().let_go(at, 1);
    drop(store);
    assert_eq!((&*block, block.offset() % PAGE), (&[0; 7][..], 1));
}
