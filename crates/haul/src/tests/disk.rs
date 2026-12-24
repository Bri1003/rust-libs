//! Real reads, by each system there is here. What is free in the arena cannot be
//! touched, so a system that wrote where it should not any more would fail, and
//! so would a look at a block that is gone.

use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use super::{BACKGROUND, URGENT, is_right};
use crate::error::Error;
use crate::fake::byte;
use crate::hauler::{Config, Done, FileId, Hauler, Read, Window};
use crate::plan::{PAGE, Rank, Ticket};
use crate::rng::{Rng, Seed};

/// Not a whole number of pages.
const BYTES: u64 = (24 << 20) + 1234;

/// A file whose bytes say where they are; gone at the end.
struct Told(PathBuf);

impl Told {
    fn new(bytes: u64) -> Self {
        static NAMES: AtomicUsize = AtomicUsize::new(0);
        let name = NAMES.fetch_add(1, Relaxed);
        let name = format!("haul-test-{}-{name}", std::process::id());
        let path = std::env::temp_dir().join(name);
        let mut file = File::create(&path).unwrap();
        let data: Vec<u8> = (0..bytes).map(|at| byte(0, at)).collect();
        file.write_all(&data).unwrap();
        Self(path)
    }
}

impl Drop for Told {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// A hauler on each system, with its free pages shut.
fn haulers(arena: usize, window: Window) -> Vec<Hauler> {
    let config = Config {
        arena,
        queue: 2000,
        window,
    };
    let systems = [crate::os::system().unwrap(), crate::pool::system().unwrap()];
    systems
        .into_iter()
        .map(|(door, make)| {
            let hauler = Hauler::on(config, arena, door, make).unwrap();
            hauler.arena().0.guard();
            hauler
        })
        .collect()
}

fn any_read(rng: &mut Rng, file: FileId, tag: u64) -> Read {
    let len = match rng.below(8) {
        0 => rng.below(2 << 20),
        1 => PAGE as u64,
        _ => rng.below(200 << 10),
    };
    Read {
        file,
        at: rng.below(BYTES),
        len: len as u32,
        rank: Rank {
            urgent: rng.one_in(10),
            order: rng.below(4),
        },
        tag,
    }
}

fn is_right_or_short(read: &Read, done: &Done) {
    let there = BYTES.saturating_sub(read.at).min(read.len.into()) as u32;
    match &done.data {
        Ok(block) => is_right(read, block),
        Err(error) => assert_eq!(*error, Error::Short { got: there }),
    }
}

/// Requirement: from many threads at once, with reads that are changed and
/// cancelled at any time and blocks that are kept for a while, every outcome
/// is right and there is one for each.
#[test]
#[cfg_attr(miri, ignore = "it knows no such reads")]
fn a_storm_of_reads_and_cancels_gives_the_right_bytes() {
    let told = Told::new(BYTES);
    // Room for the longest read beside the blocks that are kept, wherever they
    // are: it would wait for ever for those who wait for it.
    for hauler in haulers(32 << 20, Window::Measured) {
        let file = hauler.open(&told.0).unwrap();
        let asked: Mutex<HashMap<u64, Read>> = Mutex::default();
        let cancelled: Mutex<HashMap<u64, bool>> = Mutex::default();
        let outcomes = AtomicUsize::new(0);
        const EACH: u64 = 3000;
        std::thread::scope(|scope| {
            let callers: Vec<_> = (0..3)
                .map(|thread| {
                    let (hauler, asked, cancelled) = (&hauler, &asked, &cancelled);
                    scope.spawn(move || {
                        let _seed = Seed(thread);
                        let mut rng = Rng::new(thread);
                        let mut mine: Vec<(u64, Ticket)> = Vec::new();
                        let mut next = thread * EACH;
                        while next < (thread + 1) * EACH {
                            let count = rng.below(40) + 1;
                            let last = (next + count).min((thread + 1) * EACH);
                            let reads: Vec<Read> = (next..last)
                                .map(|tag| any_read(&mut rng, file, tag))
                                .collect();
                            asked
                                .lock()
                                .unwrap()
                                .extend(reads.iter().map(|r| (r.tag, *r)));
                            let mut tickets = Vec::new();
                            while hauler.submit(&reads, &mut tickets).is_err() {
                                std::thread::yield_now();
                            }
                            mine.extend(reads.iter().map(|r| r.tag).zip(tickets));
                            next = last;
                            for _ in 0..rng.below(20) {
                                let (tag, ticket) = mine[rng.below(mine.len() as u64) as usize];
                                if rng.one_in(3) {
                                    cancelled.lock().unwrap().insert(tag, true);
                                    hauler.cancel(&[ticket]);
                                } else {
                                    let rank = if rng.one_in(2) { URGENT } else { BACKGROUND };
                                    hauler.rerank(&[(ticket, rank)]);
                                }
                            }
                        }
                    })
                })
                .collect();
            for thread in 10..13 {
                let (hauler, asked, cancelled) = (&hauler, &asked, &cancelled);
                let outcomes = &outcomes;
                scope.spawn(move || {
                    let mut rng = Rng::new(thread);
                    let mut kept = Vec::new();
                    while let Some(done) = hauler.next() {
                        outcomes.fetch_add(1, Relaxed);
                        let read = asked.lock().unwrap().remove(&done.tag).expect("one each");
                        if let Err(Error::Cancelled) = done.data {
                            assert!(cancelled.lock().unwrap().contains_key(&done.tag));
                            continue;
                        }
                        is_right_or_short(&read, &done);
                        kept.push((read, done));
                        if kept.len() > 3 {
                            let (read, done) = kept.swap_remove(rng.below(3) as usize);
                            is_right_or_short(&read, &done);
                        }
                    }
                });
            }
            for caller in callers {
                caller.join().unwrap();
            }
            while outcomes.load(Relaxed) < 3 * EACH as usize {
                std::thread::yield_now();
            }
            hauler.close();
        });
        assert!(asked.lock().unwrap().is_empty());
        // The last cancelled may have ended after their outcome.
        let stats = hauler.stats();
        assert_eq!((stats.queued, stats.flying), (0, 0), "{}", hauler.system());
        assert_eq!(stats.free, hauler.arena().len());
        assert!(stats.cancelled > 0 && stats.joined > 0);
    }
}

/// Requirement: a hauler dropped with reads everywhere waits for those on the
/// disk, and the blocks that are out stay good.
#[test]
#[cfg_attr(miri, ignore = "it knows no such reads")]
fn a_hauler_dropped_half_way_leaves_its_blocks() {
    let told = Told::new(BYTES);
    for seed in 0..30 {
        let _seed = Seed(seed);
        let mut rng = Rng::new(seed);
        for hauler in haulers(8 << 20, Window::Fixed(4 << 20)) {
            let file = hauler.open(&told.0).unwrap();
            let reads: Vec<Read> = (0..300).map(|tag| any_read(&mut rng, file, tag)).collect();
            let mut tickets = Vec::new();
            hauler.submit(&reads, &mut tickets).unwrap();
            let some = rng.below(20);
            let done: Vec<Done> = (0..some).map(|_| hauler.next().unwrap()).collect();
            hauler.cancel(&tickets[..rng.below(300) as usize]);
            drop(hauler);
            for done in &done {
                is_right_or_short(&reads[done.tag as usize], done);
            }
        }
    }
}

/// Requirement: the end of a file is where it is, on a page or not, and past it
/// there is nothing.
#[test]
#[cfg_attr(miri, ignore = "it knows no such reads")]
fn a_file_ends_where_it_ends() {
    let page = PAGE as u64;
    for bytes in [0, 1, page - 1, page, page + 1, 64 * page, 300 * page + 7] {
        let told = Told::new(bytes);
        for hauler in haulers(4 << 20, Window::Measured) {
            let file = hauler.open(&told.0).unwrap();
            let mut tag = 0;
            for at in [
                0,
                1,
                page,
                bytes / 2,
                bytes.saturating_sub(1),
                bytes,
                bytes + 9 * page,
            ] {
                for len in [0, 1, 100, page, 80 * page, bytes, bytes.saturating_sub(at)] {
                    let read = Read {
                        file,
                        at,
                        len: len as u32,
                        rank: BACKGROUND,
                        tag,
                    };
                    tag += 1;
                    hauler.submit(&[read], &mut Vec::new()).unwrap();
                    let done = hauler.next().unwrap();
                    let there = bytes.saturating_sub(at).min(len) as u32;
                    match done.data {
                        Ok(block) => {
                            assert_eq!(there, read.len);
                            is_right(&read, &block);
                        }
                        Err(error) => {
                            assert_eq!(error, Error::Short { got: there }, "{read:?} of {bytes}");
                            assert!(there < read.len || at > bytes);
                        }
                    }
                }
            }
        }
    }
}

/// Requirement: what cannot be opened says why, and the hauler goes on.
#[test]
#[cfg_attr(miri, ignore = "it knows no such reads")]
fn a_file_that_is_not_there_is_an_error() {
    let told = Told::new(10);
    for hauler in haulers(4 << 20, Window::Measured) {
        let error = hauler.open(told.0.with_extension("none")).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::NotFound);
        assert!(hauler.open(&told.0).is_ok());
    }
}

/// Requirement: an open file can be replaced and deleted, and is read as it was.
#[test]
#[cfg_attr(miri, ignore = "it knows no such reads")]
fn an_open_file_can_be_replaced() {
    for which in 0..2 {
        let (told, new) = (Told::new(5000), Told::new(3));
        let hauler = haulers(4 << 20, Window::Measured).swap_remove(which);
        let file = hauler.open(&told.0).unwrap();
        std::fs::rename(&new.0, &told.0).unwrap();
        let read = super::read(file, 4090, 910, 0);
        hauler.submit(&[read], &mut Vec::new()).unwrap();
        is_right(&read, &hauler.next().unwrap().data.unwrap());
    }
}
