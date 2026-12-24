//! Whose the pages are. Not in `store.rs`, which `tests/loom.rs` compiles with
//! locks that work only in its models.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use crate::block::Block;
use crate::memory::Memory;
use crate::plan::{PAGE, View};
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
    assert_eq!(store.longest(), 56);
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
