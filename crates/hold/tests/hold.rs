//! Requirements of `Hold`.
//!
//! Large blocks: a freed one stays in the process and the next take of its
//! class gets it back, zeroed if asked; one that grows does not move while
//! what follows it is free; the ones held free stay under the limit, are counted in
//! `held` and go back to the system on `release`.
//!
//! Smaller blocks, in pages: taken again on the thread that freed them,
//! carved one after the other from a page, sent back to the page's owner
//! when another thread frees them, and left with their page to the next
//! thread when their owner ends.
//!
//! And against a safe reference: long runs of takes, grows, shrinks and
//! frees across the sizes, on one thread and on many that free each
//! other's blocks, keep every block's contents. One test per binary: the
//! counters are the process's.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Barrier, mpsc};
use std::time::{Duration, Instant};

use hold::{
    DECAY_TICKS, HOLD_FLOOR, HOLD_LIMIT, Hold, PAGE, STOPPED_PERIODS, advance_ticks, decay,
    flush_thread, held, held_large, hold_limit, misses, release, rounding, set_decay,
    set_hold_limit, tick,
};

#[global_allocator]
static ALLOC: Hold = Hold;

#[test]
fn blocks_are_held_and_taken_again() {
    large_blocks();
    rounding_and_misses();
    a_thread_takes_from_the_other_parts();
    small_blocks_in_pages();
    a_freed_block_goes_back_to_its_owner();
    a_full_page_comes_back_with_room();
    a_page_with_room_is_found();
    free_pages_go_back_to_the_system();
    a_step_goes_a_piece_at_a_time();
    a_step_leaves_what_a_burst_uses();
    a_step_asked_for_ends_the_one_that_goes_on();
    threads_that_last_little_decay();
    a_program_that_only_resizes_decays();
    room_nobody_fills_is_given_up();
    a_block_finds_what_one_of_its_size_left();
    a_block_given_back_during_a_release_is_found();
    an_ended_thread_leaves_its_segment();
    against_the_reference();
    many_threads_against_the_reference();
    // Last: once ticks are reported the clock is not looked at.
    the_limit_and_the_decay_follow_the_machine_and_the_ticks();
}

/// The allocator gives back by itself a piece at a time, so no thread stops
/// for as long as the whole of it takes: however much there is, what is held
/// goes down by little at each slow path.
fn a_step_goes_a_piece_at_a_time() {
    set_decay(Duration::MAX);
    release();
    set_hold_limit(64 << 20);
    let small: Vec<Vec<u8>> = (0..64 << 10).map(|_| vec![1u8; 1000]).collect();
    let large: Vec<Vec<u8>> = (0..16).map(|_| vec![1u8; 3 << 20]).collect();
    drop((small, large));
    let before = held();
    assert!(before >= 100 << 20);
    set_decay(Duration::from_millis(1));
    let mut last = before;
    let mut most = 0;
    assert!(
        go_on_until(|| {
            let now = held();
            most = most.max(last.saturating_sub(now));
            last = now;
            now < before / 4
        }),
        "{last} of {before} bytes still held"
    );
    assert!(most <= 1 << 20, "{most} bytes given back at once");
    set_hold_limit(0);
    set_decay(Duration::from_secs(10));
}

/// A step gives back what nobody used since the last, however much it is,
/// and only that.
fn a_step_leaves_what_a_burst_uses() {
    set_decay(Duration::MAX);
    release();
    // Here and below: ends the step that may be going on.
    decay();
    let burst = |n: usize, size: usize| {
        drop(
            (0..n)
                .map(|_| Vec::<u8>::with_capacity(size))
                .collect::<Vec<_>>(),
        );
    };
    // In one shared list, the one block too many being more than a step
    // condemns at a time.
    std::thread::spawn(move || {
        flush_thread();
        let size = 20 << 20;
        burst(3, size);
        decay();
        burst(2, size);
        decay();
        let held = held_large() as usize;
        assert!((2 * size..3 * size).contains(&held), "{held} bytes left");
        // More than it condemns at a time, and all of it unused.
        decay();
        assert_eq!(held_large(), 0);
    })
    .join()
    .unwrap();
    release();
    // In a thread's cache, of two classes: one all unused, one used.
    burst(4, 5 << 20);
    burst(2, 100_000);
    decay();
    burst(2, 100_000);
    decay();
    let held = held_large();
    assert!((200_000..1 << 20).contains(&held), "{held} bytes left");
    release();
}

/// A step asked for while the allocator's own goes on ends that one: what was
/// used until then is not taken for unused.
fn a_step_asked_for_ends_the_one_that_goes_on() {
    set_decay(Duration::MAX);
    release();
    decay();
    // Without a cache: both blocks are where a step looks first, the one in use
    // before the other.
    std::thread::spawn(|| {
        flush_thread();
        let used = || drop(Vec::<u8>::with_capacity(100_000));
        drop(Vec::<u8>::with_capacity(8 << 20));
        used();
        decay();
        used();
        // Begun, and not further than the 8 MiB nobody uses.
        set_decay(Duration::ZERO);
        tick();
        set_decay(Duration::MAX);
        assert!(held_large() > 4 << 20, "the step is over already");
        decay();
        let held = held_large();
        assert!((100_000..1 << 20).contains(&held), "{held} bytes left");
    })
    .join()
    .unwrap();
    release();
}

/// A program whose threads last little decays too.
fn threads_that_last_little_decay() {
    set_decay(Duration::MAX);
    release();
    decay();
    drop(Vec::<u8>::with_capacity(2 << 20));
    set_decay(Duration::from_millis(1));
    for _ in 0..500 {
        std::thread::spawn(|| drop(Vec::<u8>::with_capacity(100_000)))
            .join()
            .unwrap();
        std::thread::sleep(Duration::from_micros(500));
    }
    set_decay(Duration::MAX);
    let held = held_large();
    assert!(held < 1 << 20, "{held} bytes still held");
    release();
}

/// A program whose large blocks grow and shrink where they are, and that takes
/// no others, decays too.
fn a_program_that_only_resizes_decays() {
    set_decay(Duration::MAX);
    release();
    decay();
    // Without a cache: what is after the block is free.
    std::thread::spawn(|| {
        flush_thread();
        let mut block = Vec::<u8>::with_capacity(300_000);
        drop([(); 8].map(|()| Vec::<u8>::with_capacity(5 << 20)));
        assert!(held_large() > 30 << 20);
        let at = block.as_ptr();
        set_decay(Duration::from_millis(1));
        let start = Instant::now();
        while held_large() > 1 << 20 && start.elapsed() < Duration::from_secs(10) {
            block.reserve_exact(600_000);
            block.shrink_to(300_000);
            std::thread::yield_now();
        }
        set_decay(Duration::MAX);
        let held = held_large();
        assert!(held <= 1 << 20, "{held} bytes still held");
        assert_eq!(block.as_ptr(), at, "moved: this has tried something else");
    })
    .join()
    .unwrap();
    release();
}

/// What the caches of threads that wait could hold, and do not, leaves its
/// place to the blocks in use, also with the decay stopped.
fn room_nobody_fills_is_given_up() {
    set_decay(Duration::MAX);
    release();
    decay();
    set_hold_limit(8 << 20);
    let gate = Arc::new(Barrier::new(9));
    let threads: Vec<_> = (0..8)
        .map(|_| {
            let gate = Arc::clone(&gate);
            std::thread::spawn(move || {
                let mut blocks: Vec<Vec<u8>> =
                    (0..4).map(|_| Vec::with_capacity(250_000)).collect();
                gate.wait();
                blocks.clear();
                gate.wait();
                blocks.extend((0..4).map(|_| Vec::with_capacity(250_000)));
                gate.wait();
                gate.wait();
            })
        })
        .collect();
    gate.wait();
    gate.wait();
    gate.wait();
    // Most of the limit, in several blocks: all the room at once, not some for
    // each of them.
    let used = || drop([(); 6].map(|()| Vec::<u8>::with_capacity(1_200_000)));
    for _ in 0..2 {
        used();
        std::thread::sleep(Duration::from_millis(15));
    }
    let made = misses().0;
    used();
    assert_eq!(misses().0, made, "blocks in use were made anew");
    gate.wait();
    threads.into_iter().for_each(|t| t.join().unwrap());
    set_hold_limit(0);
    release();
}

/// Wherever the blocks of a size started, the next ones need no more memory
/// than they left.
fn a_block_finds_what_one_of_its_size_left() {
    release();
    // Without a cache, and more of them than there are places to start at.
    std::thread::spawn(|| {
        flush_thread();
        let used = || drop([(); 100].map(|()| Vec::<u8>::with_capacity(40_000)));
        used();
        let made = misses().0;
        used();
        assert_eq!(misses().0, made, "blocks in use were made anew");
    })
    .join()
    .unwrap();
    release();
}

/// A block given back while another thread releases what is held is found by
/// the others, if it stayed.
fn a_block_given_back_during_a_release_is_found() {
    const SIZE: usize = 700_000;
    set_decay(Duration::MAX);
    release();
    decay();
    let gate = Arc::new(Barrier::new(2));
    let giver = std::thread::spawn({
        let gate = Arc::clone(&gate);
        move || {
            for round in 0..2000 {
                let two = [(); 2].map(|()| Vec::<u8>::with_capacity(SIZE));
                let [first, second] = two;
                drop(first);
                gate.wait();
                (0..round % 400 * 10).for_each(|_| std::hint::spin_loop());
                drop(second);
                gate.wait();
                gate.wait();
            }
        }
    });
    for round in 0..2000 {
        gate.wait();
        release();
        gate.wait();
        if held_large() > 0 {
            let made = misses().0;
            let found = Vec::<u8>::with_capacity(SIZE);
            assert_eq!(misses().0, made, "round {round}: not found");
            drop(found);
        }
        release();
        gate.wait();
    }
    giver.join().unwrap();
}

/// Takes and gives nothing but slow paths until `done`: a step of decay goes
/// on there, a piece at a time.
fn go_on_until(mut done: impl FnMut() -> bool) -> bool {
    let start = Instant::now();
    while !done() {
        if start.elapsed() > Duration::from_secs(10) {
            return false;
        }
        tick();
        std::thread::yield_now();
    }
    true
}

/// The limit is within its bounds; the decay, once the caller reports its
/// ticks, counts them: one step every
/// `DECAY_TICKS`, run by the next slow path, whatever the machine's clock.
fn the_limit_and_the_decay_follow_the_machine_and_the_ticks() {
    set_hold_limit(0);
    let limit = hold_limit();
    assert!((HOLD_FLOOR..=HOLD_LIMIT).contains(&limit), "limit {limit}");

    set_decay(Duration::MAX);
    release();
    decay();
    drop((0..3).map(|_| vec![1u8; 192 << 10]).collect::<Vec<_>>());
    decay();
    let three = held_large();
    assert!(three >= 3 * (192 << 10));
    // A period short of a tick: nothing.
    advance_ticks(DECAY_TICKS - 1);
    tick();
    assert_eq!(held_large(), three, "decayed before its ticks");
    // The last tick of the period: owed, and run by the next slow path.
    advance_ticks(1);
    assert_eq!(held_large(), three, "the tick paid for the decay");
    assert!(
        go_on_until(|| held_large() == 0),
        "the owed decay did not run"
    );
    // The clock no longer counts while ticks come: a period of the clock
    // shorter than the loop, fewer ticks than a period of ticks, nothing.
    drop((0..3).map(|_| vec![1u8; 192 << 10]).collect::<Vec<_>>());
    set_decay(Duration::from_millis(500));
    for _ in 0..1000 {
        advance_ticks(1);
        drop(vec![0u8; 100_000]);
        tick();
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(
        held_large() >= three,
        "the clock decayed with ticks reported"
    );
    // Stopped: no tick for more than its periods of the clock, and the
    // clock decays again (the first look may only start it).
    set_decay(Duration::from_millis(10));
    std::thread::sleep(Duration::from_millis(10 * STOPPED_PERIODS + 20));
    assert!(
        go_on_until(|| held_large() == 0),
        "a stopped clock kept its blocks"
    );
    // Any count of ticks is taken, however large.
    advance_ticks(1);
    advance_ticks(u64::MAX);
    set_decay(Duration::from_secs(10));
    release();
}

fn large_blocks() {
    // The decays by hand: the clock would make the counts below depend on
    // how fast the test runs.
    set_decay(Duration::MAX);
    release();
    assert_eq!(held_large(), 0);

    // A large block starts on a 64-byte line, a small one on 16.
    let large = vec![0u8; 100_000];
    assert_eq!(
        large.as_ptr() as usize % 64,
        0,
        "a large block off its line"
    );
    let small = vec![0u8; 1000];
    assert_eq!(small.as_ptr() as usize % 16, 0);
    drop((large, small));
    release();

    // Freed, held; taken again, the same block, zeroed though it was dirty.
    let a = vec![1u8; 192 << 10];
    let p = a.as_ptr();
    drop(a);
    let h = held_large();
    assert!(h >= 192 << 10, "held {h}");
    assert!(held() >= h);
    let b = vec![0u8; 192 << 10];
    assert_eq!(b.as_ptr(), p, "not taken again");
    assert!(b.iter().all(|x| *x == 0), "not zeroed");
    assert_eq!(held_large(), 0);

    // Grows inside its class (192 KiB and 32 more are in the class of
    // 192 KiB and its slack of 64): stays.
    let mut b = b;
    b.reserve_exact(32);
    assert_eq!(b.as_ptr(), p, "moved inside its class");
    assert!(b.iter().all(|x| *x == 0));
    drop(b);

    // The limit, set low so the test commits little (a block is past a
    // cache's share of it): past it a freed block goes back to the system.
    release();
    let limit = 1 << 20;
    set_hold_limit(limit);
    let blocks: Vec<Vec<u8>> = (0..12).map(|_| vec![1u8; 192 << 10]).collect();
    drop(blocks);
    assert!(
        held_large() <= limit,
        "held {} over the limit",
        held_large()
    );
    assert!(
        held_large() + (256 << 10) > limit,
        "held {} far under the limit",
        held_large()
    );
    set_hold_limit(0);
    release();
    assert_eq!(held_large(), 0);

    // The limit with the threads' caches: eight live threads hold a block
    // each in their caches (an eighth of the limit: one block), counted
    // toward the limit a step at a time, then free one more each, which
    // goes to the parts; what is held stays under the limit. With a step
    // that the limit does not scale, the cached blocks would not be seen.
    let limit = 2 << 20;
    set_hold_limit(limit);
    // Four waits: the blocks taken, the caches filled, the seconds given,
    // the look done.
    let all = Arc::new(Barrier::new(9));
    let threads: Vec<_> = (0..8)
        .map(|_| {
            let all = Arc::clone(&all);
            std::thread::spawn(move || {
                // Every thread takes its two before any gives one back, so
                // no take finds another thread's block.
                let mut two: Vec<Vec<u8>> = (0..2).map(|_| vec![1u8; 200 << 10]).collect();
                all.wait();
                two.truncate(1);
                all.wait();
                drop(two);
                all.wait();
                all.wait();
            })
        })
        .collect();
    all.wait();
    all.wait();
    all.wait();
    assert!(
        held_large() <= limit,
        "held {} over the limit with the caches",
        held_large()
    );
    all.wait();
    for t in threads {
        t.join().unwrap();
    }
    set_hold_limit(0);
    release();
    assert_eq!(held_large(), 0);

    // Decay: a class gives back what its list kept for the whole time since
    // the last decay. Three freed (the list was empty before): a decay keeps
    // them; two taken and freed again leave one never needed, which the
    // next decay gives back; the one after, the other two.
    decay();
    // 192 KiB, which start inside a page: one page more.
    let class = |n: u64| n * (196 << 10);
    drop((0..3).map(|_| vec![1u8; 192 << 10]).collect::<Vec<_>>());
    assert_eq!(held_large(), class(3));
    decay();
    assert_eq!(
        held_large(),
        class(3),
        "a decay gave back what was just freed"
    );
    drop((0..2).map(|_| vec![1u8; 192 << 10]).collect::<Vec<_>>());
    decay();
    assert_eq!(held_large(), class(2), "the block nobody took did not go");
    decay();
    assert_eq!(held_large(), 0);

    // By itself: with no time between decays, takes and gives of another
    // class run them, and the three blocks nobody takes go.
    drop((0..3).map(|_| vec![1u8; 192 << 10]).collect::<Vec<_>>());
    set_decay(Duration::ZERO);
    let start = Instant::now();
    // One of the others stays: two grains, whole on Windows.
    let one = 128 << 10;
    while held_large() > one && start.elapsed() < Duration::from_secs(10) {
        drop(vec![0u8; 100_000]);
    }
    set_decay(Duration::MAX);
    assert!(
        held_large() <= one,
        "held {} after the decays",
        held_large()
    );
    release();
    set_decay(Duration::from_secs(10));
}

/// What the live blocks have past what was asked for is counted
/// (`rounding`): the pages of a block of 1.1 MiB. And a large take that
/// recurs is served from what is held: no miss.
fn rounding_and_misses() {
    let size: usize = 1_153_434;
    let expected = size.next_multiple_of(4096) as i64 - size as i64;
    let before = rounding() as i64;
    let v = vec![0u8; size];
    let added = rounding() as i64 - before;
    // The small blocks' part comes in steps of 64 KiB per thread.
    assert!(
        (added - expected).abs() <= 64 << 10,
        "rounding {added}, expected {expected}"
    );
    drop(v);
    let w = vec![0u8; size];
    let (large, _) = misses();
    drop(w);
    let w = vec![0u8; size];
    assert_eq!(misses().0, large, "a recurring large take missed");
    drop(w);
    release();

    // A thread that ends sends the rounding of the blocks it leaves out
    // (here less than its step of 64 KiB), freed later by this thread.
    let before = rounding();
    let out: Vec<Vec<u8>> = std::thread::spawn(|| (0..100).map(|_| vec![0u8; 1000]).collect())
        .join()
        .unwrap();
    assert!(rounding() > before, "an ended thread's rounding was lost");
    drop(out);

    // Threads that only free send theirs too: blocks of 2100 bytes, each
    // rounded up by more than 400, freed twenty to a thread (less than the
    // step of 64 KiB a thread sends at once).
    let before = rounding();
    let mut blocks: Vec<Vec<u8>> = (0..2000).map(|_| vec![0u8; 2100]).collect();
    while !blocks.is_empty() {
        let some = blocks.split_off(blocks.len() - 20);
        std::thread::spawn(move || drop(some)).join().unwrap();
    }
    let left = rounding().saturating_sub(before);
    assert!(left <= 128 << 10, "{left} bytes of rounding with no block");
}

/// The regions are in parts, one per thread in turn: a block a thread freed is
/// in the part it came from, and a thread whose part has no memory for it
/// takes it from there.
fn a_thread_takes_from_the_other_parts() {
    release();
    // 600 KiB: a class nothing else here takes.
    let at = std::thread::spawn(|| {
        let v = vec![1u8; 600 << 10];
        v.as_ptr() as usize
    })
    .join()
    .unwrap();
    let v = vec![0u8; 600 << 10];
    assert_eq!(v.as_ptr() as usize, at, "not taken from the other part");
    drop(v);
    release();
}

fn small_blocks_in_pages() {
    // Carved one after the other: 2900 bytes are in the class of 3072 (and
    // the slack of 16), which nothing else here takes.
    let a = vec![1u8; 2900];
    let b = vec![2u8; 2900];
    assert_eq!(
        b.as_ptr() as usize - a.as_ptr() as usize,
        3072 + 16,
        "not carved in turn"
    );
    // Freed, taken again on the same thread, zeroed though it was dirty.
    let p = b.as_ptr();
    drop(b);
    let c = vec![0u8; 2900];
    assert_eq!(c.as_ptr(), p, "not taken again");
    assert!(c.iter().all(|x| *x == 0), "not zeroed");
    drop((a, c));
}

fn a_freed_block_goes_back_to_its_owner() {
    // A block of 1000 bytes (class 1040) freed by another thread.
    let x = vec![7u8; 1000];
    let at = x.as_ptr() as usize;
    std::thread::spawn(move || drop(x)).join().unwrap();
    // The owner takes it back once its page runs dry: within two pages of
    // takes of the class.
    let mut kept = Vec::new();
    let mut back = false;
    for _ in 0..2 * (64 << 10) / 1040 {
        let v = vec![0u8; 1000];
        back |= v.as_ptr() as usize == at;
        kept.push(v);
    }
    assert!(back, "the freed block never came back to its owner");
}

fn a_full_page_comes_back_with_room() {
    // Three pages and more of the class of 2048 (2000 bytes): the first page
    // is full, and nobody's.
    let mut kept: Vec<Vec<u8>> = (0..100).map(|_| vec![5u8; 2000]).collect();
    // An eighth of its blocks and more come back.
    let some: Vec<Vec<u8>> = kept.drain(..8).collect();
    let at: Vec<usize> = some.iter().map(|v| v.as_ptr() as usize).collect();
    std::thread::spawn(move || drop(some)).join().unwrap();
    // The page with room runs dry within a page of takes; then the other is
    // found.
    let mut back = false;
    for _ in 0..2 * (64 << 10) / 2064 {
        let v = vec![0u8; 2000];
        back |= at.contains(&(v.as_ptr() as usize));
        kept.push(v);
    }
    assert!(back, "the full page never came back");
}

/// The page of an ended thread serves the next that takes its class, though
/// its blocks are still out; so does a free page of a live thread's segment.
/// Neither makes a page.
fn a_page_with_room_is_found() {
    // The class of 1552 (1500 bytes), which nothing else here takes: ten
    // blocks of a page of 42.
    let out: Vec<Vec<u8>> = std::thread::spawn(|| (0..10).map(|_| vec![4u8; 1500]).collect())
        .join()
        .unwrap();
    let page = |v: &Vec<u8>| v.as_ptr() as usize & !(PAGE - 1);
    let made = misses().1;
    let next = std::thread::spawn(|| vec![5u8; 1500]).join().unwrap();
    assert_eq!(misses().1, made, "a page was made though one had room");
    assert_eq!(page(&next), page(&out[0]), "another page was used");
    drop(out);

    // Two pages of the class of 3584, the first emptied by its owner, which
    // goes on living.
    let mut mine: Vec<Vec<u8>> = (0..2 * 18).map(|_| vec![1u8; 3500]).collect();
    mine.drain(..18);
    let made = misses().1;
    drop(std::thread::spawn(|| vec![5u8; 2400]).join().unwrap());
    assert_eq!(misses().1, made, "a page was made though one was free");
}

/// Resident bytes of the process (Linux), `None` elsewhere.
fn resident() -> Option<u64> {
    let statm = std::fs::read_to_string("/proc/self/statm").ok()?;
    let pages: u64 = statm.split_whitespace().nth(1)?.parse().ok()?;
    Some(pages * 4096)
}

/// Pages of small blocks filled and freed go back to the system after a
/// whole decay period: what the allocator holds goes down by them, and
/// (Linux) so does the memory the process has resident.
fn free_pages_go_back_to_the_system() {
    set_decay(Duration::MAX);
    // 32 MiB of blocks of 1024 bytes, written, then all freed.
    let blocks: Vec<Vec<u8>> = (0..32 << 10).map(|_| vec![7u8; 1000]).collect();
    drop(blocks);
    let (held0, resident0) = (held(), resident());
    // Two steps: a page free since before the last step goes.
    decay();
    decay();
    let (held1, resident1) = (held(), resident());
    assert!(
        held0 - held1 >= 16 << 20,
        "held went from {held0} to {held1}: the free pages did not go back"
    );
    if let (Some(r0), Some(r1)) = (resident0, resident1) {
        assert!(
            r0.saturating_sub(r1) >= 16 << 20,
            "resident went from {r0} to {r1}"
        );
    }
    // Taken again, a page given back is made again, zeroed where read.
    let again: Vec<Vec<u8>> = (0..1 << 10).map(|_| vec![0u8; 1000]).collect();
    assert!(again.iter().all(|v| v.iter().all(|x| *x == 0)));
    drop(again);
    set_decay(Duration::from_secs(10));
}

fn an_ended_thread_leaves_its_segment() {
    // A thread whose only blocks are all freed when it ends: what it made
    // serves the next thread, which makes no page.
    std::thread::spawn(|| drop(vec![0u8; 500])).join().unwrap();
    let made = misses().1;
    std::thread::spawn(|| drop(vec![0u8; 500])).join().unwrap();
    assert_eq!(misses().1, made, "the next thread made a page");

    // Left with a block out, which another thread frees: a new thread takes
    // the page on instead of making one.
    let (send, out) = mpsc::channel();
    std::thread::spawn(move || {
        let v = vec![3u8; 500];
        send.send(v).unwrap();
    })
    .join()
    .unwrap();
    let v = out.recv().unwrap();
    assert!(v.iter().all(|x| *x == 3));
    drop(v);
    let made = misses().1;
    std::thread::spawn(|| drop(vec![0u8; 500])).join().unwrap();
    assert_eq!(misses().1, made, "the page was not taken on");
    // `flush_thread` on demand: harmless twice.
    flush_thread();
    flush_thread();
}

struct Xorshift(u64);

impl Xorshift {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn word(seed: u64, i: usize) -> u64 {
    seed ^ i as u64
}

fn check(seed: u64, v: &[u64]) {
    assert!(
        v.iter().enumerate().all(|(i, x)| *x == word(seed, i)),
        "a block lost its contents"
    );
}

/// One step of a run over `blocks`: a take, a grow or shrink, or a free.
fn step(rng: &mut Xorshift, blocks: &mut Vec<(u64, Vec<u64>)>) -> Option<(u64, Vec<u64>)> {
    match rng.next() % 4 {
        0 | 1 if blocks.len() < 64 => {
            // Small (up to 4.8 KB) or up to 1 MiB of words.
            let len = if rng.next().is_multiple_of(2) {
                (rng.next() % 600) as usize
            } else {
                (rng.next() % (128 << 10)) as usize
            };
            let seed = rng.next();
            blocks.push((seed, (0..len).map(|i| word(seed, i)).collect()));
            None
        }
        2 if !blocks.is_empty() => {
            let k = (rng.next() % blocks.len() as u64) as usize;
            let (seed, v) = &mut blocks[k];
            let len = v.len();
            if rng.next().is_multiple_of(2) {
                let more = (rng.next() % (1 << 10)) as usize;
                v.extend((len..len + more).map(|i| word(*seed, i)));
            } else {
                v.truncate(len / 3);
                v.shrink_to_fit();
            }
            None
        }
        _ if !blocks.is_empty() => {
            let k = (rng.next() % blocks.len() as u64) as usize;
            Some(blocks.swap_remove(k))
        }
        _ => None,
    }
}

/// Blocks of `u64` whose word `i` is `seed ^ i`, made, grown, shrunk and
/// freed in an order of a fixed generator: every word read back is the one
/// written.
fn against_the_reference() {
    let mut rng = Xorshift(0x9e37_79b9_7f4a_7c15);
    let mut blocks = Vec::new();
    for _ in 0..4000 {
        if let Some((seed, v)) = step(&mut rng, &mut blocks) {
            check(seed, &v);
        }
    }
    for (seed, v) in blocks {
        check(seed, &v);
    }
}

/// The same on eight threads, each giving a third of the blocks it frees
/// to the next thread, which checks and frees them: blocks freed away from
/// their owner, on pages still in use and on pages of threads that ended.
fn many_threads_against_the_reference() {
    const THREADS: usize = 8;
    let (sends, takes): (Vec<_>, Vec<_>) = (0..THREADS)
        .map(|_| mpsc::channel::<(u64, Vec<u64>)>())
        .unzip();
    let workers: Vec<_> = takes
        .into_iter()
        .enumerate()
        .map(|(t, take)| {
            let send = sends[(t + 1) % THREADS].clone();
            std::thread::spawn(move || {
                let mut rng = Xorshift(0x2545_f491_4f6c_dd1d ^ (t as u64 + 1) << 32);
                let mut blocks = Vec::new();
                for _ in 0..3000 {
                    if let Some((seed, v)) = step(&mut rng, &mut blocks) {
                        check(seed, &v);
                        if rng.next().is_multiple_of(3) {
                            // The next thread may have ended: then it stays here.
                            if let Err(back) = send.send((seed, v)) {
                                drop(back.0);
                            }
                        }
                    }
                    while let Ok((seed, v)) = take.try_recv() {
                        check(seed, &v);
                    }
                }
                for (seed, v) in blocks {
                    check(seed, &v);
                }
                while let Ok((seed, v)) = take.try_recv() {
                    check(seed, &v);
                }
            })
        })
        .collect();
    drop(sends);
    // Decay steps all along: pages free for a step are taken and given
    // back to their segments under the workers' feet.
    let done = Arc::new(AtomicBool::new(false));
    let decaying = {
        let done = Arc::clone(&done);
        std::thread::spawn(move || {
            while !done.load(Relaxed) {
                decay();
                std::thread::yield_now();
            }
        })
    };
    for w in workers {
        w.join().unwrap();
    }
    done.store(true, Relaxed);
    decaying.join().unwrap();
}
