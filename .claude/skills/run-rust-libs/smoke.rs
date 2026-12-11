//! A program with `Hold` as its global allocator, driven from outside the
//! crate. Exits non-zero (a panic) when a claim does not hold.

use std::hint::black_box;
use std::sync::mpsc;

#[global_allocator]
static ALLOC: hold::Hold = hold::Hold;

fn main() {
    const LARGE: usize = 1 << 20;

    let first = black_box(vec![1u8; LARGE]);
    let at = first.as_ptr();
    drop(first);
    let (held, misses) = (hold::held(), hold::misses());
    println!(
        "freed 1 MiB: held {held} B, hold_limit {} B",
        hold::hold_limit()
    );
    assert!(held >= LARGE as u64, "the freed block is not held");

    let again = black_box(vec![0u8; LARGE]);
    assert_eq!(again.as_ptr(), at, "the block was not taken again");
    // `.0` counts large takes made by the system; `.1` pages of small blocks,
    // which the `println!` above makes.
    assert_eq!(
        hold::misses().0,
        misses.0,
        "the second take went to the system"
    );
    assert!(again.iter().all(|&b| b == 0), "a zeroed take is not zeroed");
    drop(again);
    println!("taken again: same address, zeroed, misses {misses:?}");

    // Small blocks made on four threads and freed on this one.
    let (send, receive) = mpsc::sync_channel::<Vec<u8>>(64);
    std::thread::scope(|s| {
        for t in 0..4u8 {
            let send = send.clone();
            s.spawn(move || {
                for i in 0..10_000 {
                    send.send(vec![t; 16 + i % 2000]).unwrap();
                }
            });
        }
        drop(send);
        let mut n = 0;
        for block in receive {
            assert!(
                block.iter().all(|&b| b == block[0]),
                "a block was overwritten"
            );
            n += 1;
        }
        assert_eq!(n, 40_000);
        println!("cross-thread: {n} small blocks intact");
    });

    let before = hold::held();
    hold::release();
    println!("release: held {before} -> {} B", hold::held());
    assert!(hold::held() < before, "release gave nothing back");
    println!("SMOKE OK");
}
