//! What could stop the reads, or some of them: other reads, one that never ends,
//! memory that is not in a row, the end of the thread.

use super::*;
use crate::hauler::{Hauler, Make};
use crate::system::{Door, Ended, System};

fn urgent(file: FileId, at: u64, len: u32, tag: u64) -> Read {
    Read {
        rank: URGENT,
        ..read(file, at, len, tag)
    }
}

const LEN: u32 = 140 << 10;

const WINDOWS: [Window; 2] = [Window::Measured, Window::Fixed(2 << 20)];

const MILLI: u64 = 1_000_000;

/// Bytes of the disk in so long.
fn speed(nanos: u64) -> u64 {
    World::new(0).bandwidth * (nanos / MILLI) / 1000
}

/// Requirement: a few urgent reads always on the disk do not stop the others,
/// not even for a while.
#[test]
#[cfg_attr(miri, ignore = "long, and nothing unsafe is new in it")]
fn the_urgent_leave_the_rest_to_the_others() {
    const STEP: u64 = 20 * MILLI;
    for window in WINDOWS {
        for len in [4 << 10, LEN] {
            let mut rig = Rig::new(World::new(1), 64 << 8, 5000, window);
            let file = rig.open(1 << 50);
            rig.submit(&far(file, 4000, LEN, 0));
            let mut next = 1 << 24;
            let mut others = 4000;
            let mut each = vec![0; 50];
            loop {
                rig.engine.turn();
                let step = (rig.world().clock / STEP) as usize;
                if step >= each.len() {
                    break;
                }
                if step == 2 && next < (1 << 24) + 3 {
                    rig.submit(&[urgent(file, next << 20, len, next)]);
                    next += 1;
                }
                for done in rig.collect() {
                    assert!(done.data.is_ok());
                    if done.tag >= 1 << 24 {
                        rig.submit(&[urgent(file, next << 20, len, next)]);
                        next += 1;
                    } else {
                        each[step] += u64::from(LEN);
                        rig.submit(&far(file, 1, LEN, others));
                        others += 1;
                    }
                }
            }
            let least = each[2..].iter().min().unwrap();
            assert!(*least > speed(STEP) / 2, "{window:?}, {len}: {each:?}");
        }
    }
}

/// Requirement: from slow disks to those of tomorrow and those that are far, with
/// reads of all lengths, urgent or not, the window that is measured gives nine
/// tenths of what one without end does.
#[test]
#[cfg_attr(miri, ignore = "long, and nothing unsafe is new in it")]
fn the_measured_window_is_enough_for_every_disk() {
    for (bandwidth, latency) in [
        (180_000_000, 9 * MILLI),
        (520_000_000, 150_000),
        (12_000_000_000, 60_000),
        (1_000_000_000, 30 * MILLI),
    ] {
        for len in [16 << 10, LEN] {
            for rank in [BACKGROUND, URGENT] {
                let speeds = [Window::Measured, Window::Fixed(1 << 30)].map(|window| {
                    let mut world = World::new(3);
                    (world.bandwidth, world.latency) = (bandwidth, latency);
                    world.limits.depth = 512;
                    let mut rig = Rig::new(world, 64 << 8, 5000, window);
                    let file = rig.open(1 << 50);
                    let each = |i: u64| Read {
                        rank,
                        ..read(file, i << 22, len, i)
                    };
                    rig.submit(&(0..5000).map(each).collect::<Vec<_>>());
                    let mut next = 5000;
                    let long = 30 * latency + 30 * MILLI;
                    let mut before = 0;
                    for round in 1..=2 {
                        before = rig.core.stats().bytes;
                        while rig.world().clock < round * long {
                            rig.engine.turn();
                            for _ in rig.collect() {
                                rig.submit(&[each(next)]);
                                next += 1;
                            }
                        }
                    }
                    rig.core.stats().bytes - before
                });
                let part = speeds[0] as f64 / speeds[1] as f64;
                assert!(
                    part >= 0.9,
                    "{bandwidth}, {latency}, {len}, {rank:?}: {part}"
                );
            }
        }
    }
}

/// Requirement: reads that never end, whenever they are, do not stop the others,
/// also once they are more than the window.
#[test]
#[cfg_attr(miri, ignore = "long, and nothing unsafe is new in it")]
fn reads_that_never_end_do_not_stop_the_others() {
    for window in WINDOWS {
        for stuck in [0, 300] {
            let mut world = World::new(1);
            world.stuck = 1;
            let mut rig = Rig::new(world, 64 << 8, 5000, window);
            let file = rig.open(1 << 50);
            rig.submit(&[read(file, 1 << 45, 4096, 1 << 30)]);
            rig.engine.turn();
            rig.world().stuck = stuck;
            rig.submit(&far(file, 4000, LEN, 0));
            let mut got = 0;
            while rig.world().clock < 1000 * MILLI {
                rig.engine.turn();
                assert!(!rig.world().blocked, "{window:?}: {:?}", rig.core.stats());
                for _ in rig.collect() {
                    got += 1;
                    rig.submit(&far(file, 1, LEN, 4000 + got));
                }
            }
            let bytes = got * u64::from(LEN);
            assert!(bytes > speed(1000 * MILLI) * 8 / 10, "{window:?}: {bytes}");
        }
    }
}

/// Requirement: if from some time on no read ends there is still a window of them
/// on the disk, also when it happens while less is started to know the latency.
#[test]
fn a_disk_that_stops_has_a_window_of_reads() {
    for turns in 0..100 {
        let mut rig = Rig::new(World::new(1), 64 << 5, 500, Window::Measured);
        let file = rig.open(1 << 50);
        rig.submit(&far(file, 500, LEN, 0));
        for _ in 0..turns {
            rig.engine.turn();
            rig.collect();
        }
        rig.world().stuck = 1;
        while !rig.world().blocked {
            rig.engine.turn();
            rig.collect();
        }
        let stats = rig.core.stats();
        assert!(
            stats.flying_bytes + 64 * PAGE > stats.window,
            "{turns}: {stats:?}"
        );
    }
}

/// Requirement: of many urgent reads only a window is on the disk, so the one
/// that is first now does not wait for all those that were.
#[test]
fn the_urgent_are_in_order_too() {
    let mut rig = Rig::new(World::new(1), 64 << 8, 5000, Window::Measured);
    let file = rig.open(1 << 50);
    rig.submit(&far(file, 2000, LEN, 0));
    while rig.world().clock < 60 * MILLI {
        rig.engine.turn();
        rig.collect();
    }
    let window = rig.core.stats().window;
    let later = |i: u64| Read {
        rank: Rank {
            urgent: true,
            order: 5,
        },
        ..read(file, (1 << 40) + (i << 20), LEN, 10_000 + i)
    };
    rig.submit(&(0..400).map(later).collect::<Vec<_>>());
    for _ in 0..30 {
        rig.engine.turn();
        rig.collect();
        assert!(rig.core.stats().flying_bytes <= 2 * window);
    }
    let asked = rig.world().clock;
    rig.submit(&[urgent(file, 1 << 45, 4096, 77)]);
    while !rig.collect().iter().any(|done| done.tag == 77) {
        rig.engine.turn();
    }
    let world = rig.world();
    let most = 2 * window as u64 * 1_000_000_000 / world.bandwidth + 2 * world.latency;
    let waited = world.clock - asked;
    assert!(waited <= most, "{waited} of {most}");
}

/// Requirement: an urgent read there is memory for goes, though a longer one
/// before it has to wait for its own.
#[test]
fn a_long_urgent_read_does_not_stop_the_short_ones() {
    let mut rig = Rig::new(World::new(1), 64, 200, Window::Measured);
    let file = rig.open(1 << 50);
    rig.submit(&far(file, 100, 4 * PAGE as u32, 0));
    rig.run();
    let kept = rig.collect();
    rig.submit(&[urgent(file, 1 << 30, 9 * PAGE as u32, 1000)]);
    let short = |i: u64| urgent(file, (1 << 31) + (i << 20), 100, 2000 + i);
    rig.submit(&(0..5).map(short).collect::<Vec<_>>());
    rig.run();
    assert_eq!((kept.len(), rig.collect().len()), (14, 5));
    drop(kept);
    rig.run();
    assert!(rig.collect().iter().any(|done| done.tag == 1000));
}

/// Requirement: a long read that has memory enough, but not in a row, does not
/// stop shorter ones; and it goes when there is.
#[test]
fn memory_in_pieces_stops_only_the_long() {
    let mut rig = Rig::new(World::new(1), 64 << 8, 5000, Window::Measured);
    let file = rig.open(1 << 50);
    rig.submit(&far(file, 448, 128 << 10, 0));
    let mut done = Vec::new();
    while done.len() < 448 {
        rig.engine.turn();
        done.extend(rig.collect());
    }
    done.sort_by_key(|done| done.data.as_ref().unwrap().offset());
    // One MiB, in eight blocks far from each other.
    let kept = done.into_iter().enumerate().filter(|(i, _)| i % 56 == 28);
    let kept: Vec<_> = kept.collect();
    rig.submit(&[read(file, 1 << 40, 10 << 20, 5000)]);
    assert_eq!(rig.core.stats().wanted, 0);
    rig.submit(&far(file, 100, 4096, 6000));
    rig.run();
    assert_eq!((kept.len(), rig.collect().len()), (8, 100));
    let stats = rig.core.stats();
    assert_eq!((stats.wanted, stats.free), (10 << 20, 63 << 20));
    drop(kept);
    rig.run();
    assert_eq!((rig.collect().len(), rig.core.stats().wanted), (1, 0));
}

/// Requirement: a long read does not wait for ever while shorter ones go before
/// it, whatever blocks are kept for long and however soon the others go: after
/// as much as the arena is long has gone by a few times.
#[test]
fn a_long_read_is_not_passed_for_ever() {
    for seed in 0..if cfg!(miri) { 2 } else { 40 } {
        let _seed = Seed(seed);
        let mut rng = Rng::new(seed);
        let mut rig = Rig::new(World::new(seed), 256, 400, Window::Measured);
        let file = rig.open(1 << 50);
        rig.submit(&far(file, 150, 3 * PAGE as u32, 0));
        let mut next = 150;
        let mut kept = Vec::new();
        let mut from = u64::MAX;
        let long = 100 + rng.below(28) as u32;
        loop {
            rig.engine.turn();
            let read = rig.core.stats().bytes;
            assert!(!rig.world().blocked, "{long} pages");
            if from == u64::MAX && kept.len() == 24 {
                // Two are kept for good.
                rig.submit(&[read_first(file, long)]);
                from = read;
            }
            let done = rig.collect();
            if done.iter().any(|done| done.tag == u64::MAX) {
                break;
            }
            let arenas = read.saturating_sub(from) / (256 * PAGE as u64);
            assert!(arenas < 8, "{long} pages");
            for done in done {
                kept.push(done.data.unwrap());
                rig.submit(&far(file, 1, 3 * PAGE as u32, next));
                next += 1;
            }
            while kept.len() > 24 {
                let one = 2 + rng.below(kept.len() as u64 - 2) as usize;
                kept.swap_remove(one);
            }
        }
    }
}

/// Requirement: a program that keeps blocks until it has others, too many for a
/// long read it has asked for, goes on having the others.
#[test]
fn a_long_read_that_cannot_be_does_not_stop_the_others() {
    for window in WINDOWS {
        let mut rig = Rig::new(World::new(1), 256, 400, window);
        let file = rig.open(1 << 50);
        rig.submit(&far(file, 150, 3 * PAGE as u32, 0));
        rig.submit(&[read_first(file, 128)]);
        let mut kept = std::collections::VecDeque::new();
        let (mut next, mut turns) = (150, 0);
        while next < 1000 {
            rig.engine.turn();
            turns += 1;
            assert!(turns < 100_000, "{window:?}: {next}");
            assert!(!rig.world().blocked, "{window:?}: {next}");
            for done in rig.collect() {
                assert_ne!(done.tag, u64::MAX);
                kept.push_back(done.data.unwrap());
                rig.submit(&far(file, 1, 3 * PAGE as u32, next));
                next += 1;
            }
            while kept.len() > 60 {
                kept.pop_front();
            }
        }
    }
}

/// Requirement: an urgent read that comes while a place is kept for another has
/// its memory at once if what is free is enough, the place too.
#[test]
fn a_place_is_not_in_the_way_of_the_urgent() {
    let pages = |count: u64| count as u32 * PAGE as u32;
    for len in [12, 20, 26] {
        let mut rig = Rig::new(World::new(1), 64, 9, Window::Fixed(1 << 20));
        let file = rig.open(1 << 50);
        let one = |rig: &mut Rig, tag: u64, count| {
            rig.submit(&[read(file, tag << 30, pages(count), tag)]);
            // Not much longer than it takes: with a place kept, and nothing to
            // read, the place is given up in a while.
            let mut done = Vec::new();
            for _ in 0..3 {
                if done.is_empty() {
                    assert!(rig.engine.turn());
                    done = rig.collect();
                }
            }
            done
        };
        // The program has 30 pages out of 56; another 30 have to wait.
        let first = one(&mut rig, 1, 30);
        assert!(first.len() == 1 && one(&mut rig, 3, 30).is_empty());
        // Of a shorter class, and enough for a place to be kept.
        let passed = one(&mut rig, 4, 8);
        assert_eq!(passed.len(), 1);
        drop(passed);
        assert!(rig.store.pages().keeps_place());
        let clock = rig.world().clock;
        rig.submit(&[urgent(file, 5 << 30, pages(len), 5)]);
        rig.world().heard();
        loop {
            rig.engine.turn();
            if rig.collect().iter().any(|done| done.tag == 5) {
                break;
            }
            assert!(!rig.world().blocked, "{len}");
            assert!(rig.world().clock < clock + 10 * MILLI, "{len}");
        }
        drop(first);
    }
}

/// So many pages, before all that is not urgent.
fn read_first(file: FileId, pages: u32) -> Read {
    let order = 0;
    Read {
        rank: Rank {
            urgent: false,
            order,
        },
        ..read(file, 1 << 45, pages * PAGE as u32, u64::MAX)
    }
}

/// Requirement: what is read while the arena is full says nothing of what the
/// disk can do.
#[test]
#[cfg_attr(miri, ignore = "long, and nothing unsafe is new in it")]
fn a_full_arena_is_not_a_slow_disk() {
    let mut rig = Rig::new(World::new(1), 64 << 8, 5000, Window::Measured);
    let file = rig.open(1 << 50);
    rig.submit(&far(file, 4000, LEN, 0));
    let mut kept = std::collections::VecDeque::new();
    let mut known = 0;
    let mut next = 4000;
    while rig.world().clock < 1000 * MILLI {
        rig.engine.turn();
        let full = rig.world().clock > 100 * MILLI;
        if !full {
            known = rig.core.stats().bandwidth;
        }
        for done in rig.collect() {
            kept.push_back(done);
            rig.submit(&far(file, 1, LEN, next));
            next += 1;
        }
        // The program goes through them a few at a time.
        let most = if full { usize::MAX } else { 50 };
        while kept.len() > most {
            kept.pop_front();
        }
        if full && rig.core.stats().wanted > 0 {
            rig.world().clock += MILLI;
            kept.pop_front();
        }
    }
    let stats = rig.core.stats();
    assert!(stats.wanted > 0, "it was full: {stats:?}");
    assert!(stats.bandwidth >= known * 9 / 10, "{stats:?}, {known}");
}

/// Requirement: a hauler that is dropped does not wait for reads that would not
/// end by themselves.
#[test]
fn a_drop_calls_the_reads_back() {
    let mut world = World::new(1);
    world.stuck = 1;
    let world = Arc::new(Mutex::new(world));
    let door = Arc::new(Call(world.clone()));
    let make: Make = {
        let world = world.clone();
        Box::new(move |store| Ok(disk(&world, store)))
    };
    let config = Config::new().queue(9).window(Window::Fixed(1 << 20));
    let hauler = Hauler::on(config, 64 * PAGE, (door, make)).unwrap();
    let file = hauler.open("1000000").unwrap();
    hauler
        .submit(&[read(file, 0, 9, 0)], &mut Vec::new())
        .unwrap();
    while hauler.stats().flying == 0 {
        std::thread::yield_now();
    }
    soon(move || drop(hauler));
}

/// Requirement: files and tickets of another hauler are refused, and nothing is
/// done with those that came with them.
#[test]
fn what_is_of_another_is_refused() {
    let rigs = [1, 2].map(|seed| Rig::new(World::new(seed), 64, 9, Window::Fixed(0)));
    let files = [0, 1].map(|i| rigs[i].open(100));
    let [own, other] = files.map(|file| read(file, 0, 9, 7));
    let mut tickets = Vec::new();
    let core = &rigs[0].core;
    assert_eq!(
        core.submit(&[own, other], &mut tickets),
        Err(Refused::Foreign)
    );
    assert_eq!((tickets.len(), core.stats().queued), (0, 0));
    assert_eq!(core.close_file(files[1]), Err(Refused::Foreign));
    let tickets = [rigs[0].submit(&[own])[0], rigs[1].submit(&[other])[0]];
    assert_eq!(core.cancel(&tickets), Err(Refused::Foreign));
    let changes = tickets.map(|ticket| (ticket, URGENT));
    assert_eq!(core.rerank(&changes), Err(Refused::Foreign));
    assert_eq!(core.stats().queued, 1);
    assert_eq!(core.cancel(&tickets[..1]), Ok(()));
    assert_eq!((core.stats().queued, rigs[1].core.stats().queued), (0, 1));
}
/// A system that breaks: where it waits, or by giving back what it never had,
/// so that it is the plan that finds it out.
struct Breaks(bool);

// SAFETY: it writes nothing.
unsafe impl System for Breaks {
    fn limits(&self) -> Limits {
        Limits {
            gap: 0,
            most: 4,
            depth: 8,
        }
    }

    unsafe fn start(&mut self, _: &[Piece]) {}

    fn wait(&mut self, ended: &mut Vec<Ended>, _: u64) {
        assert!(self.0, "made to break");
        ended.push(Ended { id: 99, got: Ok(1) });
    }

    fn abort(&mut self) {}

    fn now(&self) -> u64 {
        0
    }
}

struct Nothing;

impl Door for Nothing {
    fn open(&self, _: &Path) -> std::io::Result<u32> {
        Ok(0)
    }

    fn close(&self, _: u32) {}

    fn close_all(&self) {}

    fn wake(&self) {}

    fn name(&self) -> &'static str {
        "broken"
    }
}

/// Requirement: a read that had ended when the thread broke has the outcome it
/// had.
#[test]
fn what_had_ended_is_told_though_the_thread_breaks() {
    let mut rig = Rig::new(World::new(1), 64, 9, Window::Fixed(1 << 20));
    let file = rig.open(1 << 50);
    let one = |tag: u64, pages: u32| read(file, tag << 30, pages * PAGE as u32, tag);
    rig.submit(&[one(0, 30)]);
    rig.run();
    let kept = rig.collect();
    // There is no memory for the first of these. At the end of the other the
    // engine asks what time it is, for the place it keeps.
    rig.world().timeless = true;
    rig.submit(&[one(1, 30), one(2, 8)]);
    let turns = std::panic::AssertUnwindSafe(|| while rig.engine.turn() {});
    assert!(std::panic::catch_unwind(turns).is_err());
    let Rig { engine, core, .. } = rig;
    drop(engine);
    let told: Vec<_> = std::iter::from_fn(|| core.next())
        .map(|done| (done.tag, done.data.map(|block| block.len())))
        .collect();
    assert_eq!(told, [(2, Ok(8 * PAGE)), (1, Err(Error::Broken))]);
    drop(kept);
}

/// Requirement: if the thread that reads breaks, every read taken has an outcome
/// all the same, no other is taken, and nothing else breaks for it.
#[test]
fn the_end_of_the_thread_is_told() {
    for late in [false, true] {
        let config = Config {
            arena: 0,
            queue: 40,
            window: Window::Fixed(8 * PAGE),
        };
        let store = Store::new(Memory::new(64).unwrap(), Box::new(|| ()));
        let (tells, core) = std::sync::mpsc::channel();
        let (goes, waits) = std::sync::mpsc::channel::<()>();
        let thread = std::thread::spawn(move || {
            let system = Box::new(Breaks(late));
            let mut engine = Engine::new(&config, Arc::new(store), Arc::new(Nothing), system);
            tells.send(engine.core().clone()).unwrap();
            // Until the reads are in.
            let _ = waits.recv();
            while engine.turn() {}
        });
        let core = core.recv().unwrap();
        let file = core.open(Path::new("")).unwrap();
        let mut tickets = Vec::new();
        core.submit(&far(file, 30, 6 * PAGE as u32, 0), &mut tickets)
            .unwrap();
        core.cancel(&tickets[29..]).unwrap();
        drop(goes);
        assert!(thread.join().is_err());
        let mut tags: Vec<u64> = std::iter::from_fn(|| core.next())
            .map(|done| {
                assert!(done.data.is_err());
                done.tag
            })
            .collect();
        tags.sort_unstable();
        assert_eq!(tags, (0..30).collect::<Vec<_>>());
        let again = core.submit(&far(file, 1, 1, 0), &mut tickets);
        assert_eq!(again, Err(Refused::Closed));
        core.cancel(&tickets).unwrap();
        core.rerank(&[(tickets[0], URGENT)]).unwrap();
        assert_eq!(core.stats().queued, 0);
        core.close(true);
        assert!(core.next().is_none());
    }
}
