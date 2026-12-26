//! Real reads, by each system there is here. What is free in the arena cannot be
//! touched, so a look at a block that is gone would fail, and so would a read
//! that starts where nobody asked for it. Not one that had started before: the
//! system has its pages, and writes there all the same. That none is left is
//! what `after_its_drop_a_system_writes_nothing` looks at.

use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use super::{BACKGROUND, URGENT, is_of};
use crate::block::Block;
use crate::error::Error;
use crate::fake::byte;
use crate::hauler::{Config, Done, FileId, Hauler, Parts, Read, Ticket, Window};
use crate::memory::Memory;
use crate::plan::{PAGE, Piece, Rank};
use crate::rng::{Rng, Seed};
use crate::store::Store;
use crate::sync::Arc;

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

    /// Has it out of the memory of the system, where a call can do it: what is there is
    /// copied before a read can be called back.
    fn leaves_memory(&self) {
        #[cfg(all(target_os = "linux", not(miri)))]
        {
            use std::os::fd::AsRawFd;
            let file = File::open(&self.0).unwrap();
            file.sync_all().unwrap();
            // SAFETY: the call takes numbers.
            unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
        }
    }
}

/// Closes the hauler however the test ends: who waits for an outcome is told.
struct Closes<'a>(&'a Hauler);

impl Drop for Closes<'_> {
    fn drop(&mut self) {
        self.0.close();
    }
}

/// Waits until it is so, and fails if it never is.
fn until(mut so: impl FnMut() -> bool) {
    let from = std::time::Instant::now();
    while !so() {
        assert!(from.elapsed().as_secs() < 60, "it waits for ever");
        std::thread::yield_now();
    }
}

impl Drop for Told {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// The system there is here, the threads that are there everywhere, and what only
/// older systems come to.
fn systems() -> impl Iterator<Item = Parts> {
    let first = crate::os::SYSTEMS[0]().unwrap_or_else(|_| threads());
    let older = crate::os::OLDER.iter().filter_map(|older| older().ok());
    [first, threads()].into_iter().chain(older)
}

fn threads() -> Parts {
    crate::pool::system().unwrap()
}

/// A hauler on each system, with its free pages shut.
fn haulers(arena: usize, window: Window) -> Vec<Hauler> {
    let config = Config {
        arena,
        queue: 2000,
        window,
    };
    systems()
        .map(|system| {
            let hauler = Hauler::on(config, arena, system).unwrap();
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

/// All the files here have the same bytes, whatever their number.
#[track_caller]
fn is_right(read: &Read, block: &Block) {
    is_of(0, read, block);
}

#[track_caller]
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
        let files = [
            hauler.open(&told.0).unwrap(),
            hauler.open_cached(&told.0).unwrap(),
        ];
        let asked: Mutex<HashMap<u64, Read>> = Mutex::default();
        let cancelled: Mutex<HashMap<u64, bool>> = Mutex::default();
        let outcomes = AtomicUsize::new(0);
        const EACH: u64 = 3000;
        std::thread::scope(|scope| {
            let _closes = Closes(&hauler);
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
                                .map(|tag| any_read(&mut rng, files[tag as usize % 2], tag))
                                .collect();
                            asked
                                .lock()
                                .unwrap()
                                .extend(reads.iter().map(|r| (r.tag, *r)));
                            let mut tickets = Vec::new();
                            until(|| hauler.submit(&reads, &mut tickets).is_ok());
                            mine.extend(reads.iter().map(|r| r.tag).zip(tickets));
                            next = last;
                            for _ in 0..rng.below(20) {
                                let (tag, ticket) = mine[rng.below(mine.len() as u64) as usize];
                                if rng.one_in(3) {
                                    cancelled.lock().unwrap().insert(tag, true);
                                    hauler.cancel(&[ticket]).unwrap();
                                } else {
                                    let rank = if rng.one_in(2) { URGENT } else { BACKGROUND };
                                    hauler.rerank(&[(ticket, rank)]).unwrap();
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
            until(|| outcomes.load(Relaxed) == 3 * EACH as usize);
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
            let files = [
                hauler.open(&told.0).unwrap(),
                hauler.open_cached(&told.0).unwrap(),
            ];
            let reads: Vec<Read> = (0..300)
                .map(|tag| any_read(&mut rng, files[tag as usize % 2], tag))
                .collect();
            let mut tickets = Vec::new();
            hauler.submit(&reads, &mut tickets).unwrap();
            let some = rng.below(20);
            let done: Vec<Done> = (0..some).map(|_| hauler.next().unwrap()).collect();
            hauler.cancel(&tickets[..rng.below(300) as usize]).unwrap();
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
            let files = [
                hauler.open(&told.0).unwrap(),
                hauler.open_cached(&told.0).unwrap(),
            ];
            let mut tag = 0;
            for at in [
                0,
                1,
                page,
                bytes / 2,
                bytes.saturating_sub(1),
                bytes,
                bytes + 9 * page,
                // As far as the low half of a place goes, and past any file.
                1 << 32,
                (1 << 32) + bytes / 2,
                1 << 45,
            ] {
                let lens = [0, 1, 100, page, 80 * page, bytes, bytes.saturating_sub(at)];
                for (file, len) in files.iter().flat_map(|file| lens.map(|len| (*file, len))) {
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

/// Requirement: a system that is dropped with reads on the disk, called back or
/// not, writes nothing any more, though the files are still open. Shut pages
/// would not say: the system has them already.
#[test]
#[cfg_attr(miri, ignore = "it knows no such reads")]
fn after_its_drop_a_system_writes_nothing() {
    const LEN: usize = 256 << 10;
    let told = Told::new(BYTES);
    for round in 0..10 {
        for (door, make) in systems() {
            let count = 128;
            let pages = (count * LEN / PAGE) as u32;
            let store = Arc::new(Store::new(Memory::new(pages).unwrap(), Box::new(|| ())));
            told.leaves_memory();
            let file = door.open(&told.0, round % 4 > 1).unwrap();
            let mut system = make(&store).unwrap();
            let pieces: Vec<Piece> = (0..count.min(system.limits().depth as usize))
                .map(|i| Piece {
                    id: i as u32,
                    file,
                    at: (i * LEN) as u64 % (BYTES - LEN as u64) / PAGE as u64 * PAGE as u64,
                    len: LEN as u32,
                    page: (i * LEN / PAGE) as u32,
                })
                .collect();
            // SAFETY: the pages are in the memory, and nobody else has them.
            unsafe { system.start(&pieces) };
            if round % 2 == 0 {
                system.abort();
            }
            drop(system);
            // SAFETY: all of the memory, which nobody has now.
            let bytes = unsafe { std::slice::from_raw_parts(store.as_ptr().as_ptr(), store.len()) };
            // The start of each page, which is not zero once it is read: a look at all
            // of them would take longer than the reads.
            let look = || -> Vec<u8> { bytes.iter().step_by(PAGE).copied().collect() };
            let there = std::hint::black_box(look());
            std::thread::sleep(std::time::Duration::from_millis(20));
            assert_eq!(std::hint::black_box(look()), there, "{}", door.name());
        }
    }
}

/// Requirement: however many have ended, one wait tells them all: with some left, who
/// waits takes a disk that has nothing more to read for one at work.
#[test]
#[cfg_attr(miri, ignore = "it knows no such reads")]
fn all_that_have_ended_are_told_at_once() {
    let told = Told::new(BYTES);
    for (door, make) in systems() {
        let file = door.open(&told.0, false).unwrap();
        let store = Arc::new(Store::new(Memory::new(512).unwrap(), Box::new(|| ())));
        let mut system = make(&store).unwrap();
        let count = system.limits().depth.min(512);
        let piece = |id| Piece {
            id,
            file,
            at: u64::from(id) * 5 * PAGE as u64,
            len: PAGE as u32,
            page: id,
        };
        let pieces: Vec<Piece> = (0..count).map(piece).collect();
        // A machine with much else to do may need longer for them.
        let at_once = [100, 1000, 5000].into_iter().any(|millis| {
            // SAFETY: the pages are in the memory, and nobody else has them: all that
            // were started before have ended.
            unsafe { system.start(&pieces) };
            let mut ended = Vec::with_capacity(count as usize);
            // It may be only now that the system hears of them.
            system.wait(&mut ended, 0);
            std::thread::sleep(std::time::Duration::from_millis(millis));
            if ended.len() < count as usize {
                system.wait(&mut ended, u64::MAX);
            }
            let all = ended.len() == count as usize;
            while ended.len() < count as usize {
                system.wait(&mut ended, u64::MAX);
            }
            all
        });
        assert!(at_once, "{}", door.name());
    }
}

/// Requirement: a system with nothing on the disk waits until it is called, be
/// it before it waits or after.
#[test]
#[cfg_attr(miri, ignore = "it knows no such reads")]
fn a_call_ends_the_wait() {
    for (door, make) in systems() {
        let (told, hears) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let store = Arc::new(Store::new(Memory::new(1).unwrap(), Box::new(|| ())));
            let mut system = make(&store).unwrap();
            for _ in 0..100 {
                system.wait(&mut Vec::with_capacity(8), u64::MAX);
                told.send(()).unwrap();
            }
        });
        let [short, long] = [50, 20_000].map(std::time::Duration::from_millis);
        assert!(hears.recv_timeout(short).is_err(), "{}", door.name());
        for _ in 0..100 {
            door.wake();
            assert!(hears.recv_timeout(long).is_ok(), "{}", door.name());
        }
    }
}

/// Requirement: files are closed with the hauler, whatever blocks are out.
#[test]
#[cfg(all(windows, not(miri)))]
fn a_block_does_not_keep_the_files_open() {
    use std::os::windows::fs::OpenOptionsExt;
    let told = Told::new(5000);
    for hauler in haulers(4 << 20, Window::Measured) {
        let file = hauler.open(&told.0).unwrap();
        let read = super::read(file, 10, 100, 0);
        hauler.submit(&[read], &mut Vec::new()).unwrap();
        let block = hauler.next().unwrap().data.unwrap();
        let alone = || File::options().read(true).share_mode(0).open(&told.0);
        assert!(alone().is_err());
        drop(hauler);
        alone().unwrap();
        is_right(&read, &block);
    }
}

/// Requirement: an error of the disk is of the reads that had it, with its code,
/// and the others of the same batch are as they should be.
#[test]
#[cfg(all(windows, not(miri)))]
fn an_error_is_of_its_reads_alone() {
    use windows_sys::Win32::Foundation::ERROR_LOCK_VIOLATION;
    let (good, bad) = (Told::new(BYTES), Told::new(BYTES));
    for hauler in haulers(8 << 20, Window::Measured) {
        let files = [&good, &bad].map(|told| hauler.open(&told.0).unwrap());
        // The system refuses the reads of a part somebody else has locked.
        let lock = File::options().write(true).open(&bad.0).unwrap();
        lock.lock().unwrap();
        for locked in [true, false] {
            if !locked {
                lock.unlock().unwrap();
            }
            // Of all lengths: whole pieces and several.
            let reads: Vec<Read> = (0..60)
                .map(|i| super::read(files[i as usize % 2], i * 300_000, 9000 * i as u32, i))
                .collect();
            hauler.submit(&reads, &mut Vec::new()).unwrap();
            for _ in &reads {
                let done = hauler.next().unwrap();
                let read = reads[done.tag as usize];
                if locked && read.file == files[1] {
                    let code = ERROR_LOCK_VIOLATION as i32;
                    assert_eq!(done.data.unwrap_err(), Error::Os(code));
                } else {
                    is_right(&read, &done.data.unwrap());
                }
            }
        }
        let stats = hauler.stats();
        assert_eq!((stats.failed, stats.free), (30, hauler.arena().len()));
    }
}

/// Requirement: a page that cannot be read spoils only the reads that are of it,
/// also if others went to the disk with it, or over it.
#[test]
#[cfg(all(windows, not(miri)))]
fn a_page_that_is_bad_is_of_its_reads_alone() {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::ERROR_LOCK_VIOLATION;
    use windows_sys::Win32::Storage::FileSystem::{LOCKFILE_EXCLUSIVE_LOCK, LockFileEx};
    use windows_sys::Win32::System::IO::{OVERLAPPED, OVERLAPPED_0, OVERLAPPED_0_0};
    let told = Told::new(16 * PAGE as u64);
    let owner = File::options()
        .read(true)
        .write(true)
        .open(&told.0)
        .unwrap();
    // The system refuses the second page to all others.
    let at = OVERLAPPED_0_0 {
        Offset: PAGE as u32,
        OffsetHigh: 0,
    };
    let mut at = OVERLAPPED {
        Anonymous: OVERLAPPED_0 { Anonymous: at },
        ..OVERLAPPED::default()
    };
    let (how, bytes) = (LOCKFILE_EXCLUSIVE_LOCK, PAGE as u32);
    // SAFETY: the file is open, and the call is over when it returns.
    let locked = unsafe { LockFileEx(owner.as_raw_handle(), how, 0, bytes, 0, &raw mut at) };
    assert_ne!(locked, 0);
    let page = PAGE as u64;
    let reads = [(0, 4096), (2 * page, 4096), (page + 9, 9), (3 * page, 8000)];
    let reads: Vec<(u64, u32)> = reads.to_vec();
    for hauler in haulers(4 << 20, Window::Measured) {
        let file = hauler.open(&told.0).unwrap();
        for bad in [false, true] {
            let reads = (0..).zip(&reads).filter(|(tag, _)| bad || *tag != 2);
            let reads: Vec<Read> = reads
                .map(|(tag, (at, len))| super::read(file, *at, *len, tag))
                .collect();
            let joined = hauler.stats().joined;
            hauler.submit(&reads, &mut Vec::new()).unwrap();
            for _ in &reads {
                let done = hauler.next().unwrap();
                let read = reads.iter().find(|read| read.tag == done.tag).unwrap();
                if read.tag == 2 {
                    let code = ERROR_LOCK_VIOLATION as i32;
                    assert_eq!(done.data.unwrap_err(), Error::Os(code));
                } else {
                    is_right(read, &done.data.unwrap());
                }
            }
            assert_eq!(hauler.stats().joined, joined + reads.len() as u64);
        }
        assert_eq!(hauler.stats().failed, 1);
    }
}

/// Requirement: a read the file system refuses past the cache, as one that does
/// not start with a sector, goes through it.
#[test]
#[cfg(all(unix, not(miri)))]
fn what_is_refused_past_the_cache_is_read() {
    let told = Told::new(3 * PAGE as u64 + 100);
    for (door, make) in systems() {
        let store = Arc::new(Store::new(Memory::new(4).unwrap(), Box::new(|| ())));
        let file = door.open(&told.0, false).unwrap();
        let mut system = make(&store).unwrap();
        let pieces = [(1, 0), (2 * PAGE as u64 + 1, 2)].map(|(at, page)| Piece {
            id: page,
            file,
            at,
            len: 2 * PAGE as u32,
            page,
        });
        // SAFETY: the pages are in the memory, and nobody else has them.
        unsafe { system.start(&pieces) };
        let mut got = Vec::with_capacity(8);
        while got.len() < 2 {
            system.wait(&mut got, u64::MAX);
        }
        got.sort_unstable_by_key(|ended| ended.id);
        let got: Vec<_> = got.iter().map(|ended| ended.got).collect();
        // The second ends with the file.
        let whole = [2 * PAGE as u32, PAGE as u32 + 99];
        assert_eq!(got, whole.map(Ok), "{}", door.name());
        // SAFETY: the memory of the store: the reads have ended.
        let bytes = unsafe { std::slice::from_raw_parts(store.as_ptr().as_ptr(), store.len()) };
        for (piece, len) in pieces.iter().zip(whole) {
            for i in 0..len as usize {
                let there = bytes[piece.page as usize * PAGE + i];
                assert_eq!(there, byte(0, piece.at + i as u64));
            }
        }
    }
}

/// Requirement: an error of the system is told with its code, and the reads of
/// other files go on.
#[test]
#[cfg(all(unix, not(miri)))]
fn an_error_is_of_its_file_alone() {
    let told = Told::new(BYTES);
    for hauler in haulers(8 << 20, Window::Measured) {
        let good = hauler.open(&told.0).unwrap();
        // It is opened as a file, and cannot be read as one.
        let bad = hauler.open(std::env::temp_dir()).unwrap();
        let file = |i| if i % 2 == 0 { good } else { bad };
        let reads: Vec<Read> = (0..60)
            .map(|i| super::read(file(i), i * 300_000, 9000 * i as u32 + 1, i))
            .collect();
        hauler.submit(&reads, &mut Vec::new()).unwrap();
        for _ in &reads {
            let done = hauler.next().unwrap();
            let read = reads[done.tag as usize];
            if read.file == bad {
                assert_eq!(done.data.unwrap_err(), Error::Os(libc::EISDIR));
            } else {
                is_right(&read, &done.data.unwrap());
            }
        }
        let stats = hauler.stats();
        assert_eq!((stats.failed, stats.free), (30, hauler.arena().len()));
    }
}

/// Requirement: a system that does not start after all leaves its place to the
/// next; with none, the error is of the last.
#[test]
#[cfg_attr(miri, ignore = "it knows no such reads")]
fn a_system_that_does_not_start_is_not_the_last() {
    fn broken() -> std::io::Result<Parts> {
        let (door, _) = crate::pool::system()?;
        let error = std::io::ErrorKind::Unsupported;
        Ok((door, Box::new(move |_| Err(error.into()))))
    }
    let told = Told::new(100);
    let config = Config::new().queue(9);
    let systems = [broken, crate::pool::system];
    let hauler = Hauler::on_first(config, 4 << 20, &systems).unwrap();
    assert_eq!(hauler.system(), "threads");
    let read = super::read(hauler.open(&told.0).unwrap(), 0, 100, 0);
    hauler.submit(&[read], &mut Vec::new()).unwrap();
    is_right(&read, &hauler.next().unwrap().data.unwrap());
    let error = Hauler::on_first(config, 4 << 20, &systems[..1]).unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::Unsupported);
}

/// Requirement: a file is closed before the hauler if it is asked, once its reads
/// have ended, and others go on; another may have its number.
#[test]
#[cfg_attr(miri, ignore = "it knows no such reads")]
fn a_file_is_closed_when_it_is_asked() {
    let (one, two) = (Told::new(BYTES), Told::new(BYTES));
    for hauler in haulers(32 << 20, Window::Measured) {
        let files = [&one, &two].map(|told| hauler.open(&told.0).unwrap());
        let each =
            |file, first| (0..40).map(move |i| super::read(file, i * 9999, 90_000, first + i));
        let reads: Vec<Read> = each(files[0], 0).chain(each(files[1], 40)).collect();
        hauler.submit(&reads, &mut Vec::new()).unwrap();
        hauler.close_file(files[0]).unwrap();
        for _ in 0..80 {
            let done = hauler.next().unwrap();
            is_right(&reads[done.tag as usize], &done.data.unwrap());
        }
        until(|| hauler.stats().files == 1);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            let alone = |told: &Told| File::options().read(true).share_mode(0).open(&told.0);
            assert!(alone(&one).is_ok() && alone(&two).is_err());
        }
        let again = hauler.open(&one.0).unwrap();
        assert_ne!(again, files[0]);
        let read = super::read(again, 5, 5, 0);
        hauler.submit(&[read], &mut Vec::new()).unwrap();
        hauler.next().unwrap().data.unwrap();
        assert_eq!(hauler.stats().files, 2);
    }
}

/// Requirement: of a file that has become shorter there is what is left of it,
/// and no more, though the pages have the rest of it from before.
#[test]
#[cfg_attr(miri, ignore = "it knows no such reads")]
fn a_file_may_become_shorter() {
    // In the second of the pieces it is read in, in the first, and past it.
    for left in [500_000, 5000, 2_000_000] {
        for hauler in haulers(8 << 20, Window::Measured) {
            let told = Told::new(3_000_000);
            let file = hauler.open(&told.0).unwrap();
            let read = super::read(file, 3000, 900_000, 0);
            let next = || {
                hauler.submit(&[read], &mut Vec::new()).unwrap();
                hauler.next().unwrap().data
            };
            is_right(&read, &next().unwrap());
            let shorter = File::options().write(true).open(&told.0).unwrap();
            shorter.set_len(left).unwrap();
            if left == 2_000_000 {
                is_right(&read, &next().unwrap());
            } else {
                let got = left as u32 - 3000;
                assert_eq!(next().unwrap_err(), Error::Short { got });
            }
        }
    }
}

/// Requirement: the threads that read, with what haul does around them, under
/// Miri, on the systems whose files it knows.
#[test]
#[cfg_attr(all(miri, windows), ignore = "it knows no such reads")]
fn threads_read_what_is_asked() {
    let told = Told::new(4 * PAGE as u64);
    let config = Config {
        arena: 0,
        queue: 20,
        window: Window::Fixed(8 * PAGE),
    };
    let hauler = Hauler::on(config, 24 * PAGE, crate::pool::threads(3)).unwrap();
    let file = hauler.open(&told.0).unwrap();
    let reads: Vec<Read> = (0..12)
        .map(|i| super::read(file, i * 1000, 2000, i))
        .collect();
    let mut tickets = Vec::new();
    hauler.submit(&reads, &mut tickets).unwrap();
    hauler.cancel(&tickets[3..5]).unwrap();
    let mut done: Vec<Done> = (0..12).map(|_| hauler.next().unwrap()).collect();
    done.sort_by_key(|done| done.tag);
    // On its way when the hauler goes.
    hauler.submit(&reads[..4], &mut tickets).unwrap();
    drop(hauler);
    for (read, done) in reads.iter().zip(&done) {
        match &done.data {
            Err(Error::Cancelled) => assert!((3..5).contains(&read.tag)),
            data => is_right(read, data.as_ref().unwrap()),
        }
    }
}

/// Requirement: what cannot be opened says why, and the hauler goes on.
#[test]
#[cfg_attr(miri, ignore = "it knows no such reads")]
fn a_file_that_is_not_there_is_an_error() {
    let told = Told::new(10);
    for hauler in haulers(4 << 20, Window::Measured) {
        let none = told.0.with_extension("none");
        for error in [hauler.open(&none), hauler.open_cached(&none)] {
            assert_eq!(error.unwrap_err().kind(), std::io::ErrorKind::NotFound);
        }
        assert!(hauler.open(&told.0).is_ok());
    }
}

/// Requirement: an open file can be replaced and deleted, and is read as it was.
#[test]
#[cfg_attr(miri, ignore = "it knows no such reads")]
fn an_open_file_can_be_replaced() {
    for which in 0..systems().count() {
        let (told, new) = (Told::new(5000), Told::new(3));
        let hauler = haulers(4 << 20, Window::Measured).swap_remove(which);
        let file = hauler.open(&told.0).unwrap();
        std::fs::rename(&new.0, &told.0).unwrap();
        let read = super::read(file, 4090, 910, 0);
        hauler.submit(&[read], &mut Vec::new()).unwrap();
        is_right(&read, &hauler.next().unwrap().data.unwrap());
    }
}
