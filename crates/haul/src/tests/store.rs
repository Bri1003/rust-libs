//! Whose the pages are. Not in `store.rs`, which `tests/loom.rs` compiles with
//! locks that work only in its models.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use crate::block::Block;
use crate::memory::Memory;
use crate::plan::{PAGE, View};
use crate::rng::{Rng, Seed};
use crate::store::Store;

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
        let mut first: Option<u32> = None;
        for _ in 0..300 {
            match rng.below(9) {
                0 => {
                    first = rng.one_in(4).then(|| 1 + rng.below(48) as u32);
                    pages.wait(first);
                    asked.clear();
                    pages.look_again();
                }
                1..=4 => {
                    let most = 1 + rng.below(30);
                    let count = 1 + rng.below(most) as u32;
                    let urgent = rng.one_in(5);
                    // The first of all is asked for before the others.
                    let mut got = None;
                    if let Some(count) = first {
                        got = pages.take_place(count, false).map(|at| (at, count));
                        if got.is_some() {
                            first = None;
                            pages.wait(None);
                        }
                    }
                    if got.is_none() {
                        got = pages.take(count, urgent).map(|at| (at, count));
                        if got.is_none() {
                            asked.push((count, urgent));
                        }
                    }
                    if let Some((at, count)) = got {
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
/// those from long before counting most; it is another when so much has gone by
/// that who is there may never go; and it stays for another who wants as much.
#[test]
fn a_place_is_kept_for_who_waits() {
    let (store, calls) = store(64);
    let mut pages = store.pages();
    // Of the 56: all are taken but the last 6, by blocks of 5.
    let blocks: Vec<u32> = (0..10).map(|_| pages.take(5, false).unwrap()).collect();
    assert_eq!(blocks, (0..10).map(|i| i * 5).collect::<Vec<_>>());
    assert_eq!(pages.take(20, false), None);
    pages.wait(Some(20));
    // An eighth of the arena goes to others, there and gone.
    for _ in 0..8 {
        let one = pages.take(1, false).unwrap();
        pages.let_go(one, 1);
    }
    // The place is the last 20 pages: 6 are free, and nobody else has them.
    assert_eq!((pages.take(1, false), pages.unused()), (None, 14));
    assert!(pages.take(1, true).is_some_and(|at| at >= 56));
    pages.wait(Some(20));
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
    pages.wait(Some(30));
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
    assert_eq!((place, gone), (16, 8 + 64));

    // Given up, it is of all again, and there is another only later than before.
    let (store, _) = self::store(64);
    let mut pages = store.pages();
    assert_eq!(pages.take(28, false), Some(0));
    pages.wait(Some(32));
    for later in [8, 16, 32] {
        for _ in 0..later {
            assert!(!pages.keeps_place());
            let one = pages.take(1, false).unwrap();
            pages.let_go(one, 1);
        }
        assert!(pages.keeps_place());
        assert_eq!(pages.take(28, false), None);
        pages.give_way();
    }
    assert_eq!(pages.take(28, false), Some(28));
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
