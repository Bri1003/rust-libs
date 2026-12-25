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

/// Requirement: from slow disks to those of tomorrow and those that answer late, but
/// before an urgent read has waited too long, with reads of all lengths, urgent or
/// not, the window that is measured gives 95% of what one without end does, or more.
#[test]
#[cfg_attr(miri, ignore = "long, and nothing unsafe is new in it")]
fn the_measured_window_is_enough_for_every_disk() {
    for (bandwidth, latency, parts) in [
        (180_000_000, 2 * MILLI, 1),
        (520_000_000, 150_000, 1),
        (12_000_000_000, 60_000, 1),
        (1_000_000_000, 2 * MILLI, 1),
        // At full speed only with many more reads than are done in the time of one.
        (1_300_000_000, 100_000, 3),
    ] {
        for len in [16 << 10, LEN] {
            for rank in [BACKGROUND, URGENT] {
                let speeds = [Window::Measured, Window::Fixed(1 << 30)].map(|window| {
                    let mut world = World::new(3);
                    (world.bandwidth, world.latency) = (bandwidth, latency);
                    world.parts = vec![0; parts];
                    world.limits.depth = 512;
                    let mut rig = Rig::new(world, 64 << 8, 5000, window);
                    let file = rig.open(1 << 50);
                    let each = |i: u64| Read {
                        rank,
                        ..read(file, i << 22, len, i)
                    };
                    rig.submit(&(0..5000).map(each).collect::<Vec<_>>());
                    let mut next = 5000;
                    let ends = [50 * latency + 30 * MILLI, 70 * latency + 60 * MILLI];
                    let mut before = 0;
                    for (known, end) in [false, true].into_iter().zip(ends) {
                        before = rig.core.stats().bytes;
                        while rig.world().clock < end {
                            rig.engine.turn();
                            let stats = rig.core.stats();
                            assert!(!known || stats.late == 0);
                            let most = [8 << 20, 1 << 30][usize::from(window != Window::Measured)];
                            assert!(stats.window <= most);
                            for _ in rig.collect() {
                                rig.submit(&[each(next)]);
                                next += 1;
                            }
                        }
                    }
                    rig.core.stats().bytes - before
                });
                let part = speeds[0] as f64 / speeds[1] as f64;
                // Of one of some parts the last hundredths take many times more.
                let least = if parts == 1 { 0.98 } else { 0.95 };
                assert!(
                    part >= least,
                    "{bandwidth}, {latency}, {parts}, {len}, {rank:?}: {part}"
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

/// Requirement: urgent reads that never end, with others that wait behind them,
/// stop only the urgent.
#[test]
fn urgent_reads_that_never_end_do_not_stop_the_others() {
    let (pages, count) = if cfg!(miri) {
        (64 << 6, 20)
    } else {
        (64 << 7, 100)
    };
    for window in WINDOWS {
        let mut world = World::new(1);
        world.stuck = 1;
        let mut rig = Rig::new(world, pages, 500, window);
        let file = rig.open(1 << 50);
        let each = |i: u64| urgent(file, (1 << 40) + (i << 20), 256 << 10, 1000 + i);
        rig.submit(&(0..20).map(each).collect::<Vec<_>>());
        rig.engine.turn();
        assert!(rig.core.stats().queued > 0);
        rig.world().stuck = 0;
        rig.submit(&far(file, count, LEN, 0));
        rig.run();
        let done = rig.collect();
        let others = done.iter().filter(|done| done.tag < 1000).count();
        assert_eq!(others as u64, count, "{window:?}");
    }
}

/// Requirement: once the disk has read four windows without those that never end, of the
/// least there is if nothing else ends, the others go on in a while by themselves,
/// though nobody calls.
#[test]
#[cfg_attr(miri, ignore = "long, and nothing unsafe is new in it")]
fn others_go_on_without_a_call() {
    // The least window is eight of them.
    for quick in [34, 60, 150] {
        others_go_on_after(quick);
    }
}

/// With so many urgent reads of 256 KiB that end.
fn others_go_on_after(quick: u64) {
    let mut rig = Rig::new(World::new(1), 64 << 10, 999, Window::Measured);
    let file = rig.open(1 << 50);
    let some = |rank, from: u64, count: u64| -> Vec<Read> {
        let each = |i| Read {
            rank,
            ..read(file, i << 20, 256 << 10, i)
        };
        (from..from + count).map(each).collect()
    };
    // The window is known, then filled with some that never end.
    rig.submit(&some(BACKGROUND, 0, 200));
    rig.run();
    rig.collect();
    rig.world().stuck = 1;
    rig.submit(&some(BACKGROUND, 1000, 60));
    rig.engine.turn();
    rig.world().stuck = 0;
    // In much less time than the others are given.
    rig.submit(&some(URGENT, 2000, quick));
    let from = rig.world().clock;
    rig.run();
    let took = (rig.world().clock - from) / MILLI;
    assert!(took < 2000, "{quick}: {took} ms");
    let ended = rig.collect();
    let others = ended.iter().filter(|done| done.tag < 2000).count();
    assert_eq!(others, 36, "{quick}: {:?}", rig.core.stats());
}

/// Requirement: so it is when the urgent wait for the window, and the others for how many
/// reads the system takes together.
#[test]
#[cfg_attr(miri, ignore = "long, and nothing unsafe is new in it")]
fn the_urgent_go_on_without_a_call_too() {
    let mut world = World::new(1);
    (world.limits.depth, world.bandwidth, world.latency) = (32, 300_000_000, 10_000);
    let mut rig = Rig::new(world, 64 << 8, 999, Window::Measured);
    let file = rig.open(1 << 50);
    let some = |rank, len, from: u64, count: u64| -> Vec<Read> {
        let each = |i| Read {
            rank,
            ..read(file, i << 20, len, i)
        };
        (from..from + count).map(each).collect()
    };
    // The window is known: for five long reads.
    let long = 256 << 10;
    rig.submit(&some(BACKGROUND, long, 0, 100));
    rig.run();
    // As many as there may be, but for the urgent, never end; and so five urgent, with
    // more than four windows of the least there is before the last.
    for (stuck, reads) in [
        (1, some(BACKGROUND, 4096, 1000, 23)),
        (1, some(URGENT, long, 2000, 4)),
        (0, some(URGENT, long, 3000, 12)),
        (1, some(URGENT, long, 4000, 1)),
    ] {
        // The disk made up gives them its time, though they never end.
        rig.world().clock += 10 * MILLI;
        rig.world().stuck = stuck;
        rig.submit(&reads);
        rig.run();
    }
    assert_eq!(rig.collect().len(), 112);
    rig.world().stuck = 0;
    rig.submit(&some(URGENT, long, 5000, 3));
    rig.submit(&some(BACKGROUND, long, 6000, 3));
    rig.run();
    let ended: Vec<u64> = rig.collect().iter().map(|done| done.tag).collect();
    assert_eq!(ended, [5000, 5001, 5002], "{:?}", rig.core.stats());
}

/// Requirement: a read that never ends has nobody look for it again and again while the
/// others end.
#[test]
#[cfg_attr(miri, ignore = "long, and nothing unsafe is new in it")]
fn a_read_that_never_ends_keeps_nobody_awake() {
    let mut rig = Rig::new(World::new(1), 64 << 8, 999, Window::Measured);
    let file = rig.open(1 << 50);
    rig.world().stuck = 1;
    rig.submit(&[read(file, 1 << 45, 4096, 0)]);
    rig.engine.turn();
    rig.world().stuck = 0;
    // More than four windows of the least there is, less than of those there are.
    rig.submit(&far(file, 100, LEN, 1));
    rig.run();
    rig.collect();
    rig.world().clock += 2000 * MILLI;
    rig.submit(&far(file, 100, LEN, 101));
    rig.engine.turn();
    let mut looks = 0;
    while rig.core.stats().queued > 0 {
        rig.engine.turn();
        looks += u32::from(rig.collect().is_empty());
    }
    assert!(looks <= 2, "{looks}");
}

/// Requirement: a call with nothing in it wakes nobody: a program may make one a
/// frame, whether it has something to ask for or not.
#[test]
fn a_call_with_nothing_in_it_keeps_nobody_awake() {
    let mut rig = Rig::new(World::new(1), 64, 9, Window::Fixed(1 << 20));
    let file = rig.open(1 << 50);
    let ticket = rig.submit(&[read(file, 0, 4096, 0)])[0];
    rig.run();
    for _ in 0..3 {
        rig.submit(&[]);
        rig.core.rerank(&[]).unwrap();
        rig.core.cancel(&[]).unwrap();
        assert!(!rig.world().woken);
    }
    rig.core.cancel(&[ticket]).unwrap();
    assert!(rig.world().woken);
}

/// Requirement: a thread that goes on late, on a machine with much else to do, has
/// a window as much larger: the disk is at full speed all the same.
#[test]
#[cfg_attr(miri, ignore = "long, and nothing unsafe is new in it")]
fn a_thread_that_is_late_does_not_keep_the_window_small() {
    const BANDWIDTH: u64 = 5_500_000_000;
    const TIME: u64 = 200 * MILLI;
    for len in [128 << 10, LEN] {
        for late in [0, MILLI / 5, MILLI] {
            let mut world = World::new(1);
            (world.bandwidth, world.latency, world.late) = (BANDWIDTH, 90_000, late);
            let mut rig = Rig::new(world, 64 << 8, 5000, Window::Measured);
            let file = rig.open(1 << 50);
            rig.submit(&far(file, 4000, len, 0));
            let (mut next, mut before) = (4000, 0);
            for round in 1..=2 {
                before = rig.core.stats().bytes;
                while rig.world().clock < round * TIME {
                    rig.engine.turn();
                    for _ in rig.collect() {
                        rig.submit(&far(file, 1, len, next));
                        next += 1;
                    }
                }
            }
            let read = rig.core.stats().bytes - before;
            let most = BANDWIDTH / 1000 * (TIME / MILLI);
            assert!(read >= most / 100 * 85, "{len}, {late}: {read} of {most}");
        }
    }
}

/// Requirement: a thread that goes on so late that the disk has long been idle, always
/// or now and then, takes neither the time it was late for that of the disk nor the
/// disk for a slow one: it reads nearly as much as with the largest window there may be.
#[test]
#[cfg_attr(miri, ignore = "long, and nothing unsafe is new in it")]
fn a_thread_that_is_very_late_opens_the_window() {
    let short = 16 << 10;
    for (bandwidth, len) in [(1300, LEN), (5500, LEN), (1300, short), (5500, 4 * short)] {
        for (late, one_in) in [(5, 1), (15, 1), (5, 5), (15, 20)] {
            let read = [Window::Measured, Window::Fixed(8 << 20)].map(|window| {
                let mut world = World::new(1);
                (world.bandwidth, world.latency) = (bandwidth * 1_000_000, 90_000);
                world.limits.depth = 512;
                let mut rig = Rig::new(world, 64 << 8, 1000, window);
                let file = rig.open(1 << 50);
                rig.submit(&far(file, 1000, len, 0));
                let (mut next, mut rng, mut before) = (1000, Rng::new(9), 0);
                // The window doubles four times first.
                for end in [100 * MILLI, 250 * MILLI] {
                    before = rig.core.stats().bytes;
                    while rig.world().clock < end {
                        let now = rng.one_in(one_in);
                        rig.world().late = if now { late * MILLI } else { 0 };
                        rig.engine.turn();
                        for _ in rig.collect() {
                            rig.submit(&far(file, 1, len, next));
                            next += 1;
                        }
                    }
                }
                rig.core.stats().bytes - before
            });
            let case = format!("{bandwidth}, {len}, one in {one_in} by {late}: {read:?}");
            assert!(read[0] * 100 >= read[1] * 85, "{case}");
        }
    }
}

/// Requirement: with reads from memory among those of the disk, however many, none of
/// those is taken for one that never ends: an urgent read waits for the largest window
/// there may be, at most.
#[test]
#[cfg_attr(miri, ignore = "long, and nothing unsafe is new in it")]
fn reads_from_memory_leave_no_more_on_the_disk() {
    for bandwidth in [15, 150, 520] {
        for of in [2, 10] {
            let mut world = World::new(1);
            (world.bandwidth, world.latency) = (bandwidth * 1_000_000, 150_000);
            let mut rig = Rig::new(world, 64 << 8, 1000, Window::Measured);
            let disk = rig.open(1 << 50);
            let path = (1u64 << 50).to_string();
            let memory = rig.core.open(Path::new(&path), true).unwrap();
            let each = |i: u64| {
                let file = if i.is_multiple_of(of) { disk } else { memory };
                read(file, i << 22, LEN, i)
            };
            rig.submit(&(0..900).map(each).collect::<Vec<_>>());
            let (mut next, mut asked, mut most) = (900, None, 0);
            while rig.world().clock < if bandwidth < 100 { 4000 } else { 400 } * MILLI {
                let now = rig.world().clock;
                if asked.is_none() {
                    asked = Some(now);
                    rig.submit(&[urgent(disk, (1 << 45) + (now << 12), LEN, u64::MAX)]);
                }
                rig.engine.turn();
                let now = rig.world().clock;
                for done in rig.collect() {
                    if done.tag == u64::MAX {
                        most = most.max(now - asked.take().unwrap());
                    } else {
                        rig.submit(&[each(next)]);
                        next += 1;
                    }
                }
            }
            // The window and the read itself, and a millisecond for all else.
            let right = ((8 << 20) + u64::from(LEN)) * 1000 / bandwidth + MILLI;
            assert!(most <= right, "{bandwidth}, one of {of}: {most} of {right}");
        }
    }
}

/// Requirement: the disk is known as well when what holds reads back is how many the
/// system takes together, and when more of them end while the thread is late than it
/// starts at a time.
#[test]
fn the_disk_is_known_with_many_short_reads() {
    for (depth, late) in [(8, 0), (512, MILLI)] {
        let mut world = World::new(1);
        (world.bandwidth, world.latency, world.late) = (1_000_000_000, 90_000, late);
        world.limits.depth = depth;
        let mut rig = Rig::new(world, 32 << 8, 2000, Window::Measured);
        let file = rig.open(1 << 50);
        rig.submit(&far(file, 2000, 16 << 10, 0));
        let mut next = 2000;
        while rig.world().clock < 40 * MILLI {
            rig.engine.turn();
            for _ in rig.collect() {
                rig.submit(&far(file, 1, 16 << 10, next));
                next += 1;
            }
        }
        // What is read in 4 ms, and a read of 256 KiB.
        let (stats, window) = (rig.core.stats(), 4_000_000 + (256 << 10));
        let case = format!("{depth}, {late}: {stats:?}");
        assert!(
            stats.bandwidth.abs_diff(1_000_000_000) < 200_000_000,
            "{case}"
        );
        assert!(stats.window.abs_diff(window) < window / 5, "{case}");
    }
}

/// Requirement: when a disk gives much less for a while, since others use it, once or
/// again and again, an urgent read waits no longer for it than what is on the disk
/// then takes, and half more than before once it is over; nine tenths of what the
/// disk could give are read meanwhile, and all but a twentieth after.
#[test]
#[cfg_attr(miri, ignore = "long, and nothing unsafe is new in it")]
fn a_disk_that_is_slow_for_a_while_does_not_open_the_window() {
    for (high, low, latency) in [
        (5500, 800, 90_000),
        (1500, 300, 300_000),
        (520, 150, 150_000),
    ] {
        for times in [1, 5] {
            let mut world = World::new(1);
            world.latency = latency;
            let mut rig = Rig::new(world, 256 << 8, 5000, Window::Measured);
            let file = rig.open(1 << 50);
            rig.submit(&far(file, 2000, 128 << 10, 0));
            let (mut next, mut asked) = (2000, None);
            // Before, during and after: the slowest urgent read, and the bytes read of
            // those there could be.
            let mut parts = [(0, 0, 0.0); 3];
            let mut last = 0;
            loop {
                let clock = rig.world().clock;
                let part = match clock / MILLI {
                    0..50 => None,
                    50..100 => Some(0),
                    ms if ms < 100 + 100 * times => Some(1),
                    ms if ms < 200 + 100 * times => Some(2),
                    _ => break,
                };
                let slow = part == Some(1) && (clock / (50 * MILLI)).is_multiple_of(2);
                let bandwidth = if slow { low } else { high } * 1_000_000;
                rig.world().bandwidth = bandwidth;
                if asked.is_none() {
                    asked = Some(clock);
                    rig.submit(&[urgent(file, (1 << 43) + (clock << 12), LEN, u64::MAX)]);
                }
                rig.engine.turn();
                let now = rig.world().clock;
                let mut bytes = 0;
                for done in rig.collect() {
                    bytes += done.data.as_ref().unwrap().len();
                    if done.tag == u64::MAX {
                        let waited = now - asked.take().unwrap();
                        if let Some(part) = part {
                            parts[part].0 = parts[part].0.max(waited);
                        }
                    } else {
                        rig.submit(&far(file, 1, 128 << 10, next));
                        next += 1;
                    }
                }
                if let Some(part) = part {
                    parts[part].1 += bytes;
                    parts[part].2 += (now - last) as f64 * bandwidth as f64 / 1e9;
                }
                last = now;
            }
            let [before, during, after] = parts;
            let of = |(_, bytes, could): (u64, usize, f64)| bytes as f64 / could;
            let all = format!("{high}, {low}, {times}: {parts:?}");
            assert!(of(during) >= 0.9 && of(after) >= 0.95, "{all}");
            // What was on the disk when it became slow is read as slowly as that.
            assert!(during.0 <= 2 * before.0 * high / low, "{all}");
            assert!(after.0 <= before.0 * 3 / 2, "{all}");
        }
    }
}

/// Requirement: with nothing known yet of the disk, what a game reads when all it shows
/// changes takes no longer than with no limit, but for a twentieth: also from a disk
/// that is at full speed only with many reads.
#[test]
#[cfg_attr(miri, ignore = "long, and nothing unsafe is new in it")]
fn the_first_burst_is_quick_too() {
    for (bandwidth, latency, parts) in [
        (520_000_000, 150_000, 1),
        (1_300_000_000, 100_000, 2),
        (4_000_000_000, 100_000, 2),
        (12_000_000_000, 90_000, 1),
    ] {
        let times = [Window::Measured, Window::Fixed(1 << 30)].map(|window| {
            let mut world = World::new(1);
            (world.bandwidth, world.latency) = (bandwidth, latency);
            world.parts = vec![0; parts];
            let mut rig = Rig::new(world, 64 << 8, 1000, window);
            let file = rig.open(1 << 50);
            rig.submit(&far(file, 400, LEN, 0));
            while rig.core.stats().queued + rig.core.stats().flying > 0 {
                rig.engine.turn();
                rig.collect();
            }
            rig.world().clock
        });
        let part = times[0] as f64 / times[1] as f64;
        assert!(part <= 1.05, "{bandwidth}, {latency}, {parts}: {part}");
    }
}

/// Requirement: what is read in bursts, with the disk idle between them, says as
/// much of the disk: the window becomes what they need, and they take no longer than
/// without one, but for a tenth.
#[test]
#[cfg_attr(miri, ignore = "long, and nothing unsafe is new in it")]
fn the_window_is_found_from_bursts_too() {
    // Not more than two of the windows it starts with, and many.
    for reads in [16, 100] {
        let times = [Window::Measured, Window::Fixed(1 << 30)].map(|window| {
            let mut world = World::new(1);
            (world.bandwidth, world.latency) = (12_000_000_000, 90_000);
            let mut rig = Rig::new(world, 64 << 8, 100, window);
            let file = rig.open(1 << 50);
            let mut took = 0;
            for burst in 0..60 {
                let start = rig.world().clock;
                rig.submit(&far(file, reads, 128 << 10, burst * reads));
                while rig.core.stats().queued + rig.core.stats().flying > 0 {
                    rig.engine.turn();
                    rig.collect();
                }
                if burst >= 30 {
                    took += rig.world().clock - start;
                }
                rig.world().clock += 10 * MILLI;
            }
            took
        });
        assert!(times[0] * 10 <= times[1] * 11, "{reads}: {times:?}");
    }
}

/// Requirement: files are closed one at a turn, after the reads that start at it:
/// none of them waits for thousands of files. And all are closed, though nothing
/// else happens, and at the end too.
#[test]
fn files_to_close_do_not_hold_the_reads() {
    let mut rig = Rig::new(World::new(1), 256, 100, Window::Fixed(1 << 20));
    let files: Vec<FileId> = (0..20).map(|_| rig.open(1 << 50)).collect();
    for file in &files[1..] {
        rig.core.close_file(*file).unwrap();
    }
    rig.submit(&far(files[0], 10, 100, 0));
    for turn in 1..20 {
        rig.engine.turn();
        assert_eq!(rig.world().closed, vec![10; turn]);
    }
    rig.run();
    assert_eq!((rig.collect().len(), rig.core.stats().files), (10, 1));
    for closed in [false, true] {
        for _ in 0..5 {
            rig.core.close_file(rig.open(1 << 50)).unwrap();
        }
        if closed {
            rig.core.close(false);
            while rig.engine.turn() {}
        } else {
            rig.run();
        }
        assert_eq!(rig.core.stats().files, 1);
    }
}

/// Requirement: once nothing more is taken, who waits for outcomes is let go when
/// every read has its own, though one that was cancelled never ends.
#[test]
fn a_read_that_never_ends_does_not_hold_who_waits() {
    let mut world = World::new(1);
    world.stuck = 1;
    let mut rig = Rig::new(world, 64, 9, Window::Fixed(1 << 20));
    let file = rig.open(1 << 50);
    let tickets = rig.submit(&far(file, 2, 100, 0));
    rig.run();
    rig.core.close(false);
    rig.core.cancel(&tickets).unwrap();
    rig.run();
    assert_eq!((rig.collect().len(), rig.world().flying()), (2, 2));
    let core = rig.core.clone();
    soon(move || assert!(core.next().is_none()));
}

/// Requirement: if from some time on no read ends there is still a window of them on the
/// disk. It may only be a while: they are not taken for reads that never end, with a
/// window of others after them each time, but for the least there is.
#[test]
fn a_disk_that_stops_has_a_window_of_reads() {
    for turns in (0..100).step_by(if cfg!(miri) { 50 } else { 1 }) {
        let mut rig = Rig::new(World::new(1), 64 << 5, 505, Window::Measured);
        let file = rig.open(1 << 50);
        rig.submit(&far(file, 500, LEN, 0));
        for _ in 0..turns {
            rig.engine.turn();
            rig.collect();
        }
        rig.world().stuck = 1;
        let mut most = 0;
        while !rig.world().blocked {
            rig.engine.turn();
            rig.collect();
            most = most.max(rig.core.stats().window);
        }
        let stats = rig.core.stats();
        let there = stats.flying_bytes + 64 * PAGE;
        assert!(there > stats.window, "{turns}: {stats:?}");
        for i in 0..5 {
            rig.world().clock += 1000 * MILLI;
            rig.submit(&far(file, 1, LEN, 500 + i));
            rig.engine.turn();
        }
        let stats = rig.core.stats();
        let there = stats.flying * LEN as usize;
        assert!(there <= most + 2 * 64 * PAGE, "{turns}: {stats:?}");
    }
}

/// Requirement: however fast the disk is, the window is half of the arena at most: the
/// rest is for what waits to be collected.
#[test]
fn the_window_leaves_half_of_the_arena() {
    let mut world = World::new(1);
    world.bandwidth = 12_000_000_000;
    let mut rig = Rig::new(world, 8 << 8, 500, Window::Measured);
    let file = rig.open(1 << 50);
    rig.submit(&far(file, 500, LEN, 0));
    let mut most = 0;
    while rig.core.stats().queued > 0 {
        rig.engine.turn();
        rig.collect();
        most = most.max(rig.core.stats().window);
    }
    assert_eq!(most, 4 << 20);
}

/// Requirement: of many urgent reads only a window is on the disk, so the one
/// that is first now does not wait for all those that were.
#[test]
fn the_urgent_are_in_order_too() {
    // Those that wait, how long the disk has been at work, and the urgent.
    let (count, long, many) = if cfg!(miri) {
        (200, 6, 40)
    } else {
        (2000, 60, 400)
    };
    let pages = if cfg!(miri) { 64 << 5 } else { 64 << 8 };
    let mut rig = Rig::new(World::new(1), pages, 5000, Window::Measured);
    let file = rig.open(1 << 50);
    rig.submit(&far(file, count, LEN, 0));
    while rig.world().clock < long * MILLI {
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
    rig.submit(&(0..many).map(later).collect::<Vec<_>>());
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
    // The MiB of the arena; what is not kept for the urgent has so many reads.
    let arena = if cfg!(miri) { 8 } else { 64 };
    let count = 7 * arena;
    let mut rig = Rig::new(World::new(1), (arena as u32) << 8, 5000, Window::Measured);
    let file = rig.open(1 << 50);
    rig.submit(&far(file, count as u64, 128 << 10, 0));
    let mut done = Vec::new();
    while done.len() < count {
        rig.engine.turn();
        done.extend(rig.collect());
    }
    done.sort_by_key(|done| done.data.as_ref().unwrap().offset());
    // One MiB, in eight blocks far from each other.
    let each = count / 8;
    let kept = done.into_iter().enumerate();
    let kept = kept.filter(|(i, _)| i % each == each / 2);
    let kept: Vec<_> = kept.collect();
    let long = arena * (10 << 20) / 64;
    rig.submit(&[read(file, 1 << 40, long as u32, 5000)]);
    assert_eq!(rig.core.stats().wanted, 0);
    rig.submit(&far(file, 100, 4096, 6000));
    rig.run();
    assert_eq!((kept.len(), rig.collect().len()), (8, 100));
    let stats = rig.core.stats();
    assert_eq!((stats.wanted, stats.free), (long, (arena - 1) << 20));
    drop(kept);
    rig.run();
    assert_eq!((rig.collect().len(), rig.core.stats().wanted), (1, 0));
}

/// Requirement: a long read does not wait for ever while shorter ones go before
/// it, whatever blocks are kept for long and however soon the others go, and
/// however slow the disk is: after as much as the arena is long has gone by a few
/// times.
#[test]
fn a_long_read_is_not_passed_for_ever() {
    for seed in 0..if cfg!(miri) { 1 } else { 40 } {
        let _seed = Seed(seed);
        for slow in 0..if cfg!(miri) { 1 } else { 2 } {
            let mut world = World::new(seed);
            if slow == 1 {
                // One of the others ends every 40 ms.
                world.bandwidth = 300_000;
            }
            let rig = Rig::new(world, 256, 400, Window::Measured);
            long_read_goes(rig, &mut Rng::new(seed));
        }
    }
}

/// A program that has some blocks at a time, two of them for good, with a long
/// read: fails if it is not among the first to go.
fn long_read_goes(mut rig: Rig, rng: &mut Rng) {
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

/// Requirement: a program that keeps blocks until it has others, too many for a
/// long read it has asked for, goes on having the others, also with some on the
/// disk that never end.
#[test]
fn a_long_read_that_cannot_be_does_not_stop_the_others() {
    let (seeds, count) = if cfg!(miri) { (1, 200) } else { (20, 1000) };
    for seed in 0..seeds {
        let _seed = Seed(seed);
        for window in WINDOWS {
            for stuck in [0, 400] {
                let mut world = World::new(seed);
                world.stuck = stuck;
                let rig = Rig::new(world, 256, 400, window);
                assert!(keeps_until_it_has(rig, count, false), "{window:?}, {stuck}");
            }
        }
        // Then the first has no window, and it is not for memory that it waits.
        let rig = Rig::new(World::new(seed), 256, 400, Window::Fixed(8 * PAGE));
        assert!(keeps_until_it_has(rig, count, true));
    }
}

/// Whether a program that keeps 60 blocks until it has others comes to so many,
/// with a long read there is never memory for; and if `filled`, with urgent ones,
/// from when a place is kept, that fill their window and never end.
fn keeps_until_it_has(mut rig: Rig, count: u64, mut filled: bool) -> bool {
    let file = rig.open(1 << 50);
    rig.submit(&far(file, 150, 3 * PAGE as u32, 0));
    rig.submit(&[read_first(file, 128)]);
    let mut kept = std::collections::VecDeque::new();
    let mut next = 150;
    for _ in 0..100_000 {
        rig.engine.turn();
        if next >= count || rig.world().blocked {
            break;
        }
        if filled && rig.store.pages().keeps_place() {
            filled = false;
            rig.world().stuck = 1;
            let each = |i: u64| urgent(file, (1 << 40) + (i << 20), 3 * PAGE as u32, count + i);
            rig.submit(&(0..3).map(each).collect::<Vec<_>>());
            rig.engine.turn();
            rig.world().stuck = 0;
        }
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
    next >= count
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

/// Requirement: a file is read through the cache of the system only if it was opened
/// for that.
#[test]
fn the_cache_is_used_where_it_is_asked() {
    let world = Arc::new(Mutex::new(World::new(1)));
    let make: Make = {
        let world = world.clone();
        Box::new(move |store| Ok(disk(&world, store)))
    };
    let door = Arc::new(Call(world.clone()));
    let hauler = Hauler::on(Config::new().queue(9), 64 * PAGE, (door, make)).unwrap();
    hauler.open("1").unwrap();
    hauler.open_cached("2").unwrap();
    assert_eq!(world.lock().unwrap().cached, [false, true]);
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

/// Requirement: numbers past what can be counted are an error, not a panic.
#[test]
fn numbers_that_are_too_large_are_refused() {
    let config = Config::new();
    let queue = config.queue(crate::heap::MOST + 1);
    for (config, arena) in [(queue, PAGE), (config, usize::MAX)] {
        let error = Hauler::on(config, arena, crate::pool::threads(1)).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput);
    }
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
    fn open(&self, _: &Path, _: bool) -> std::io::Result<u32> {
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
    rig.submit(&[one(1, 30), one(2, 8)]);
    rig.world().heard();
    rig.engine.turn();
    rig.world().timeless = true;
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
        let file = core.open(Path::new(""), false).unwrap();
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
