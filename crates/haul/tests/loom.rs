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
    pub(crate) use loom::sync::{Arc, Condvar, Mutex, MutexGuard};
}

/// No model has a real one.
mod os {
    pub(crate) fn system()
    -> std::io::Result<(std::sync::Arc<dyn crate::system::Door>, crate::hauler::Make)> {
        unimplemented!()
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

/// Every order with at most three switches from a thread that could go on.
fn check(model: impl Fn() + Sync + Send + 'static) {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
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
    check(|| {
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
    check(|| {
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
    check(|| {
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
    check(|| {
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
