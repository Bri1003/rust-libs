//! haul's threads, on loom's locks: run in every order they allow. The thread
//! that reads and the ones that call it are the real ones, turn by turn; the
//! disk ends a read as soon as it is waited for.
//!
//! The modules bring their own tests along, which run here once more.

#![allow(dead_code, unused_imports, unreachable_pub)]

#[path = "../src/block.rs"]
mod block;
#[path = "../src/engine.rs"]
mod engine;
#[path = "../src/error.rs"]
mod error;
#[path = "../src/gauge.rs"]
mod gauge;
#[path = "../src/hauler.rs"]
mod hauler;
#[path = "../src/heap.rs"]
mod heap;
#[path = "../src/index.rs"]
mod index;
#[path = "../src/memory.rs"]
mod memory;
#[path = "../src/outbox.rs"]
mod outbox;
#[path = "../src/plan.rs"]
mod plan;
#[path = "../src/pool.rs"]
mod pool;
#[path = "../src/rng.rs"]
mod rng;
#[path = "../src/runs.rs"]
mod runs;
#[path = "../src/store.rs"]
mod store;
#[path = "../src/system.rs"]
mod system;

mod sync {
    pub(crate) use loom::sync::atomic::{AtomicUsize, Ordering};
    pub(crate) use loom::sync::{Arc, Condvar, Mutex, MutexGuard, RwLock};
    pub(crate) use loom::thread::{Builder, JoinHandle};
}

/// No model has a real one.
mod os {
    pub(crate) fn system() -> std::io::Result<crate::hauler::Parts> {
        unimplemented!()
    }

    #[cfg(unix)]
    pub(crate) fn open(path: &std::path::Path) -> std::io::Result<std::fs::File> {
        std::fs::File::open(path)
    }
}

use std::path::Path;

use loom::cell::UnsafeCell;
use loom::sync::{Arc, Condvar, Mutex};
use loom::thread;

use engine::{Core, Engine};
use error::Error;
use hauler::{Config, Done, FileId, Read, Window};
use plan::{Limits, PAGE, Piece, Rank};
use system::{Door, Ended, System};

/// A disk that ends a read when it is waited for.
#[derive(Clone)]
struct Disk(Arc<Inside>);

struct Inside {
    state: Mutex<State>,
    ready: Condvar,
    /// One for each page: loom fails the test if a read has a page while a
    /// block is looked at, or without having seen it go.
    pages: Vec<UnsafeCell<()>>,
}

// SAFETY: loom fails the test if two are at one of the cells.
unsafe impl Send for Inside {}
// SAFETY: as above.
unsafe impl Sync for Inside {}

#[derive(Default)]
struct State {
    flying: Vec<Piece>,
    woken: bool,
}

impl Door for Disk {
    fn open(&self, _: &Path) -> std::io::Result<u32> {
        Ok(0)
    }

    fn wake(&self) {
        self.0.state.lock().unwrap().woken = true;
        self.0.ready.notify_one();
    }

    fn shut(&self) {}

    fn name(&self) -> &'static str {
        "model"
    }
}

// SAFETY: it writes nothing.
unsafe impl System for Disk {
    fn limits(&self) -> Limits {
        Limits {
            gap: 0,
            most: 1,
            depth: 2,
        }
    }

    unsafe fn start(&mut self, pieces: &[Piece]) {
        for piece in pieces {
            self.0.pages[piece.page as usize].with_mut(|_| ());
        }
        self.0.state.lock().unwrap().flying.extend(pieces);
    }

    fn wait(&mut self, ended: &mut Vec<Ended>, block: bool) {
        let mut state = self.0.state.lock().unwrap();
        while block && !state.woken && state.flying.is_empty() {
            state = self.0.ready.wait(state).unwrap();
        }
        state.woken = false;
        ended.extend(state.flying.drain(..).map(|piece| Ended {
            id: piece.id,
            got: Ok(piece.len),
        }));
    }

    fn abort(&mut self) {}

    fn now(&self) -> u64 {
        unreachable!("the window is fixed")
    }
}

/// The disk, what the callers have, and the thread that reads.
fn haul(pages: u32) -> (Disk, Arc<Core>, thread::JoinHandle<()>) {
    let disk = Disk(Arc::new(Inside {
        state: Mutex::new(State::default()),
        ready: Condvar::new(),
        pages: (0..pages).map(|_| UnsafeCell::new(())).collect(),
    }));
    let door = disk.clone();
    let memory = memory::Memory::new(pages).unwrap();
    let store = store::Store::new(memory, Box::new(move || door.wake()));
    let config = Config {
        arena: 0,
        queue: 2,
        window: Window::Fixed(PAGE),
    };
    let door = std::sync::Arc::new(disk.clone());
    let mut engine = Engine::new(&config, Arc::new(store), door, Box::new(disk.clone()));
    let core = engine.core().clone();
    core.open(Path::new("")).unwrap();
    let thread = thread::spawn(move || while engine.turn() {});
    (disk, core, thread)
}

/// Every order with at most so many switches from a thread that could go on.
fn check(switches: usize, model: impl Fn() + Sync + Send + 'static) {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(switches);
    builder.max_branches = 10_000;
    builder.check(model);
}

fn read(tag: u64) -> Read {
    Read {
        file: FileId(0),
        at: tag * PAGE as u64 * 10,
        len: 1,
        rank: Rank::default(),
        tag,
    }
}

/// The bytes are there, and nobody is writing them.
fn look(disk: &Disk, done: &Done) {
    let block = done.data.as_ref().unwrap();
    disk.0.pages[block.offset() / PAGE].with(|_| ());
}

/// Requirement: a read asked for while the thread goes to sleep is seen, and so
/// is the end.
#[test]
fn a_read_is_seen_however_the_thread_sleeps() {
    check(3, || {
        let (disk, core, thread) = haul(1);
        core.submit(&[read(7)], &mut Vec::new()).unwrap();
        let done = core.next().unwrap();
        assert_eq!(done.tag, 7);
        look(&disk, &done);
        drop(done);
        core.close(false);
        thread.join().unwrap();
        assert!(core.next().is_none());
        assert_eq!(core.store().pages().unused(), 1);
    });
}

/// Requirement: with memory for one block, the next read starts when the first
/// block is gone, whoever has it, and not before.
#[test]
fn a_block_that_goes_lets_the_next_read_start() {
    check(3, || {
        let (disk, core, thread) = haul(1);
        core.submit(&[read(0), read(1)], &mut Vec::new()).unwrap();
        let first = core.next().unwrap();
        look(&disk, &first);
        let other = thread::spawn(move || drop(first));
        let second = core.next().unwrap();
        look(&disk, &second);
        drop(second);
        other.join().unwrap();
        core.close(false);
        thread.join().unwrap();
        assert_eq!(core.store().pages().unused(), 1);
    });
}

/// Requirement: a read cancelled while it goes to the disk and back has one
/// outcome.
#[test]
fn a_read_cancelled_on_its_way_has_one_outcome() {
    check(3, || {
        let (_disk, core, thread) = haul(1);
        let mut tickets = Vec::new();
        core.submit(&[read(3)], &mut tickets).unwrap();
        let other = {
            let core = core.clone();
            thread::spawn(move || core.cancel(&tickets))
        };
        let done = core.next().unwrap();
        assert!(done.tag == 3 && matches!(done.data, Ok(_) | Err(Error::Cancelled)));
        drop(done);
        other.join().unwrap();
        core.close(false);
        assert!(core.next().is_none());
        thread.join().unwrap();
        assert_eq!(core.store().pages().unused(), 1);
    });
}

/// Requirement: at the end all who wait for an outcome are let go.
#[test]
fn all_who_wait_are_let_go_at_the_end() {
    check(3, || {
        let (_disk, core, thread) = haul(1);
        let other = {
            let core = core.clone();
            thread::spawn(move || assert!(core.next().is_none()))
        };
        core.close(false);
        assert!(core.next().is_none());
        other.join().unwrap();
        thread.join().unwrap();
    });
}

/// Two threads that read, in the pool, for a file whose pages have each a byte
/// of their own.
fn pool(path: &Path) -> (Arc<store::Store>, std::sync::Arc<dyn Door>, Box<dyn System>) {
    let memory = memory::Memory::new(2).unwrap();
    let store = Arc::new(store::Store::new(memory, Box::new(|| ())));
    let (door, make) = pool::threads(2);
    door.open(path).unwrap();
    let system = make(&store).unwrap();
    (store, door, system)
}

/// The read of a page of the file to the same page of the arena.
fn piece(id: u32) -> Piece {
    Piece {
        id,
        file: 0,
        at: u64::from(id) * PAGE as u64,
        len: PAGE as u32,
        page: id,
    }
}

fn first_byte(store: &store::Store, page: u32) -> u8 {
    // SAFETY: the read of the page has ended, or none was ever started.
    unsafe { *store.as_ptr().as_ptr().add(page as usize * PAGE) }
}

/// A file of two pages, of ones and of twos; gone at the end.
struct Pages(std::path::PathBuf);

impl Pages {
    fn new(name: &str) -> Self {
        let name = format!("haul-loom-{name}-{}", std::process::id());
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, [[1; PAGE], [2; PAGE]].concat()).unwrap();
        Self(path)
    }
}

impl Drop for Pages {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Requirement: the pool ends each read once, with its bytes there, and hears a
/// call at any time.
#[test]
fn the_pool_ends_each_read_once() {
    let file = Pages::new("once");
    let path = file.0.clone();
    check(2, move || {
        let (store, door, mut system) = pool(&path);
        // SAFETY: the pages are of nobody else.
        unsafe { system.start(&[piece(0), piece(1)]) };
        let other = {
            let door = door.clone();
            thread::spawn(move || door.wake())
        };
        let mut ended = Vec::with_capacity(4);
        while ended.len() < 2 {
            let before = ended.len();
            system.wait(&mut ended, true);
            for Ended { id, got } in &ended[before..] {
                assert_eq!(*got, Ok(PAGE as u32));
                assert_eq!(first_byte(&store, *id), *id as u8 + 1);
            }
        }
        ended.sort_by_key(|e| e.id);
        assert_eq!((ended.len(), ended[0].id, ended[1].id), (2, 0, 1));
        other.join().unwrap();
    });
}

/// Requirement: after the drop of the pool, with reads not ended and some called
/// back, no thread of it is left to write.
#[test]
fn the_pool_leaves_nobody_behind() {
    let file = Pages::new("behind");
    let path = file.0.clone();
    for called_back in [false, true] {
        let path = path.clone();
        check(2, move || {
            let (store, _door, mut system) = pool(&path);
            // SAFETY: the pages are of nobody else.
            unsafe { system.start(&[piece(0), piece(1)]) };
            if called_back {
                system.abort();
            }
            drop(system);
            // Each has a clone of it.
            assert_eq!(Arc::strong_count(&store), 1);
        });
    }
}

/// Requirement: what is called back ends like the rest, once, read or not.
#[test]
fn what_the_pool_is_told_to_leave_ends_too() {
    let file = Pages::new("leave");
    let path = file.0.clone();
    check(2, move || {
        let (_store, _door, mut system) = pool(&path);
        // SAFETY: the pages are of nobody else.
        unsafe { system.start(&[piece(0), piece(1)]) };
        system.abort();
        let mut ended = Vec::with_capacity(4);
        while ended.len() < 2 {
            system.wait(&mut ended, true);
        }
        ended.sort_by_key(|e| e.id);
        assert_eq!((ended.len(), ended[0].id, ended[1].id), (2, 0, 1));
        for Ended { got, .. } in ended {
            assert!([Ok(PAGE as u32), Err(pool::CANCELLED)].contains(&got));
        }
    });
}

/// Requirement: a call ends the wait of the pool, whichever comes first.
#[test]
fn the_pool_hears_who_calls() {
    let file = Pages::new("call");
    let path = file.0.clone();
    check(2, move || {
        let (_store, door, mut system) = pool(&path);
        let other = thread::spawn(move || door.wake());
        system.wait(&mut Vec::with_capacity(4), true);
        other.join().unwrap();
    });
}
