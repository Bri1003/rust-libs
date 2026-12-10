//! Requirement: a page found free in another heap's segment costs
//! the segments that had a free page, not every segment of the process.
//! A thread opens a segment with two pages and keeps them; another thread
//! then fills ten newer segments (first in the list of every segment) and
//! keeps them full; the first frees one of its pages; a new thread takes a
//! page and finds that one, looking at one or two segments. A walk of
//! every segment would look at eleven or more. Its own binary: nothing else
//! allocates alongside.

use std::sync::mpsc;

use hold::{Hold, PAGE, SEGMENT, decay, misses, walks};

#[global_allocator]
static ALLOC: Hold = Hold;

/// The segment of an address.
fn segment(at: usize) -> usize {
    at & !(SEGMENT - 1)
}

/// The page of an address.
fn page(at: usize) -> usize {
    at & !(PAGE - 1)
}

#[test]
fn a_free_page_costs_the_segments_that_had_one() {
    // F: two pages of the class of 3088 (2900 bytes), 21 a page.
    let (to_f, f_rx) = mpsc::channel::<()>();
    let (f_tx, from_f) = mpsc::channel::<usize>();
    let f = std::thread::spawn(move || {
        let mut blocks: Vec<Vec<u8>> = (0..2 * 21).map(|_| vec![1u8; 2900]).collect();
        f_tx.send(segment(blocks[0].as_ptr() as usize)).unwrap();
        // Wait for the newer segments, then free the first page's blocks:
        // that page goes back to the segment (the other stays, with room).
        f_rx.recv().unwrap();
        blocks.drain(..21);
        f_tx.send(0).unwrap();
        f_rx.recv().unwrap();
        drop(blocks);
    });
    let f_segment = from_f.recv().unwrap();

    // W: ten newer segments, every page used, kept until the end.
    let full: Vec<Vec<u8>> =
        std::thread::spawn(|| (0..10 * 63 * 63).map(|_| vec![2u8; 1000]).collect())
            .join()
            .unwrap();

    to_f.send(()).unwrap();
    from_f.recv().unwrap();

    let (_, _, visited) = walks();
    // A new thread, with no segment of its own: it takes the page F freed.
    let at = std::thread::spawn(|| {
        let v = vec![3u8; 500];
        v.as_ptr() as usize
    })
    .join()
    .unwrap();
    let looked = walks().2 - visited;
    assert_eq!(segment(at), f_segment, "the free page was not taken");
    assert!(looked <= 2, "{looked} segments looked at for one free page");

    // A decay looks only at the segments with a page made and free: not
    // the ten full ones.
    let (_, _, visited) = walks();
    decay();
    let looked = walks().2 - visited;
    assert!(looked <= 3, "{looked} segments looked at by a decay");

    to_f.send(()).unwrap();
    f.join().unwrap();
    drop(full);

    an_adopted_page_with_room_is_used();
}

/// A thread leaves a page half full and ends; a new thread taking that
/// class adopts the segment and takes from that page, without making one.
fn an_adopted_page_with_room_is_used() {
    // The class of 1552 (1500 bytes), which nothing else here
    // takes: ten blocks of a page of 42.
    let out: Vec<Vec<u8>> = std::thread::spawn(|| (0..10).map(|_| vec![4u8; 1500]).collect())
        .join()
        .unwrap();
    let first = page(out[0].as_ptr() as usize);
    let made = misses().1;
    let at = std::thread::spawn(|| {
        let v = vec![5u8; 1500];
        v.as_ptr() as usize
    })
    .join()
    .unwrap();
    assert_eq!(
        misses().1,
        made,
        "a page was made though an adopted one had room"
    );
    assert_eq!(page(at), first, "the adopted page was not used");
    drop(out);
}
