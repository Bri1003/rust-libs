//! The whole of haul on a disk made up for the tests, one turn at a time, on
//! one thread: a seed that fails fails again the same way.

mod disk;
mod stops;
mod store;

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard};

use crate::block::Block;
use crate::engine::{Core, Engine};
use crate::error::Error;
use crate::fake::{ABORTED, BROKEN, Call, World, byte, disk, places};
use crate::hauler::{Config, Done, FileId, Read, Refused, Ticket, Window};
use crate::memory::Memory;
use crate::plan::{Limits, PAGE, Piece, Rank};
use crate::rng::{Rng, Seed};
use crate::store::Store;

/// Seeds of the tests with everything at random.
const SEEDS: u64 = if cfg!(miri) { 6 } else { 10_000 };

/// Fails if it does not end, instead of never ending.
pub(crate) fn soon(test: impl FnOnce() + Send + 'static) {
    let thread = std::thread::spawn(test);
    let from = std::time::Instant::now();
    while !thread.is_finished() {
        assert!(from.elapsed().as_secs() < 60, "it waits for ever");
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    thread.join().unwrap();
}

struct Rig {
    world: Arc<Mutex<World>>,
    engine: Engine,
    core: Arc<Core>,
    store: Arc<Store>,
}

impl Rig {
    fn new(world: World, pages: u32, queue: usize, window: Window) -> Self {
        let world = Arc::new(Mutex::new(world));
        let door = Arc::new(Call(world.clone()));
        let wake = {
            let door = door.clone();
            Box::new(move || crate::system::Door::wake(&*door))
        };
        let store = Arc::new(Store::new(Memory::new(pages).unwrap(), wake));
        let config = Config {
            arena: 0,
            queue,
            window,
        };
        let engine = Engine::new(&config, store.clone(), door, disk(&world, &store));
        let core = engine.core().clone();
        Self {
            world,
            engine,
            core,
            store,
        }
    }

    fn world(&self) -> MutexGuard<'_, World> {
        self.world.lock().unwrap()
    }

    fn open(&self, bytes: u64) -> FileId {
        let path = bytes.to_string();
        self.core.open(Path::new(&path), false).unwrap()
    }

    fn submit(&self, reads: &[Read]) -> Vec<Ticket> {
        let mut tickets = Vec::new();
        self.core.submit(reads, &mut tickets).unwrap();
        tickets
    }

    /// Turns until nothing can happen without a call.
    fn run(&mut self) {
        loop {
            assert!(self.engine.turn());
            if self.world().blocked {
                return;
            }
        }
    }

    fn collect(&self) -> Vec<Done> {
        std::iter::from_fn(|| self.core.try_next()).collect()
    }

    fn unused(&self) -> usize {
        self.store.pages().unused() as usize * PAGE
    }
}

const BACKGROUND: Rank = Rank {
    urgent: false,
    order: 0,
};

const URGENT: Rank = Rank {
    urgent: true,
    order: 0,
};

fn read(file: FileId, at: u64, len: u32, tag: u64) -> Read {
    Read {
        file,
        at,
        len,
        rank: BACKGROUND,
        tag,
    }
}

#[track_caller]
fn is_right(read: &Read, block: &Block) {
    is_of(read.file.number, read, block);
}

/// The block has what was read of the file whose bytes are those of this number.
#[track_caller]
fn is_of(file: u32, read: &Read, block: &Block) {
    assert_eq!(block.len(), read.len as usize);
    assert_eq!(block.offset() % PAGE, (read.at % PAGE as u64) as usize);
    for at in places(read.at, read.len.into()) {
        let there = block[(at - read.at) as usize];
        assert_eq!(there, byte(file, at), "{at} of {read:?}");
    }
}

/// Outcomes in the order they came: whose, and where the bytes are.
type Trace = Vec<(u64, Result<u32, Error>)>;

/// What a program may do, at random, with what must hold whatever it does.
struct Program {
    rig: Rig,
    rng: Rng,
    files: Vec<(FileId, u64)>,
    closed_files: Vec<(FileId, u64)>,
    longest: u32,
    /// Reads without an outcome, and whether they were cancelled.
    open: HashMap<u64, (Read, Ticket, bool)>,
    /// Tickets of all, also with one.
    tickets: Vec<(u64, Ticket)>,
    blocks: Vec<(Read, Block)>,
    queue: usize,
    trace: Trace,
    closed: bool,
}

impl Program {
    fn new(seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut world = World::new(rng.next());
        world.limits = Limits {
            gap: rng.below(4) as u32,
            most: 1 + rng.below(16) as u32,
            depth: 1 + rng.below(20) as u32,
        };
        world.jitter = rng.below(300);
        if rng.one_in(2) {
            world.broken = rng.below(30);
            world.short = rng.below(30);
            world.stuck = rng.below(60);
        }
        let pages = 8 + rng.below(120) as u32;
        let queue = 1 + rng.below(80) as usize;
        let window = if rng.one_in(2) {
            Window::Measured
        } else {
            Window::Fixed(rng.below(40) as usize * PAGE)
        };
        let rig = Rig::new(world, pages, queue, window);
        let files = (0..1 + rng.below(3)).map(|_| {
            let bytes = rng.below(300 * PAGE as u64);
            (rig.open(bytes), bytes)
        });
        Self {
            files: files.collect(),
            closed_files: Vec::new(),
            longest: rig.store.longest(),
            rig,
            rng,
            open: HashMap::new(),
            tickets: Vec::new(),
            blocks: Vec::new(),
            queue,
            trace: Vec::new(),
            closed: false,
        }
    }

    fn rank(&mut self) -> Rank {
        Rank {
            urgent: self.rng.one_in(6),
            order: self.rng.below(5),
        }
    }

    fn read(&mut self, tag: u64) -> Read {
        let rng = &mut self.rng;
        let (file, bytes) = self.files[rng.below(self.files.len() as u64) as usize];
        // Mostly in the file, and many on the same pages or side by side.
        let mut at = rng.below(bytes + 2 * PAGE as u64);
        if rng.one_in(2) {
            at = at / PAGE as u64 * PAGE as u64;
        }
        let pages = [2, 12, 40, 200][rng.below(4) as usize];
        let len = match rng.below(20) {
            0 => 0,
            1 => PAGE as u64,
            _ => rng.below(pages * PAGE as u64),
        } as u32;
        if rng.one_in(200) {
            at = u64::MAX - rng.below(1 << 40);
        }
        Read {
            file,
            at,
            len,
            rank: self.rank(),
            tag,
        }
    }

    fn submit(&mut self) {
        let next = self.tickets.len() as u64;
        let count = 1 + self.rng.below(12);
        let reads: Vec<Read> = (0..count).map(|i| self.read(next + i)).collect();
        let mut tickets = Vec::new();
        let taken = self.rig.core.submit(&reads, &mut tickets);
        if self.closed {
            assert_eq!(taken, Err(Refused::Closed));
        } else if self.open.len() + reads.len() > self.queue {
            assert_eq!(taken, Err(Refused::Full));
        } else {
            assert_eq!(taken, Ok(()));
        }
        if taken.is_err() {
            assert!(tickets.is_empty());
            return;
        }
        assert_eq!(tickets.len(), reads.len());
        for (read, ticket) in reads.into_iter().zip(tickets) {
            self.tickets.push((read.tag, ticket));
            self.open.insert(read.tag, (read, ticket, false));
        }
    }

    /// Any tickets, of reads long gone too.
    fn some_tickets(&mut self) -> Vec<(u64, Ticket)> {
        let mut some = Vec::new();
        let count = self.tickets.len() as u64;
        for _ in 0..self.rng.below(10).min(count) {
            some.push(self.tickets[self.rng.below(count) as usize]);
        }
        some
    }

    fn cancel(&mut self) {
        let some = self.some_tickets();
        for (tag, _) in &some {
            if let Some((_, _, cancelled)) = self.open.get_mut(tag) {
                *cancelled = true;
            }
        }
        let tickets: Vec<Ticket> = some.into_iter().map(|(_, ticket)| ticket).collect();
        self.rig.core.cancel(&tickets).unwrap();
    }

    /// Closes a file, with whatever is asked of it, and opens another.
    fn change_file(&mut self) {
        let one = self.rng.below(self.files.len() as u64) as usize;
        let (file, bytes) = self.files[one];
        assert_eq!(self.rig.core.close_file(file), Ok(()));
        assert_eq!(self.rig.core.close_file(file), Err(Refused::FileClosed));
        let mut tickets = Vec::new();
        let late = self.rig.core.submit(&[read(file, 0, 1, 0)], &mut tickets);
        let refused = if self.closed {
            Refused::Closed
        } else {
            Refused::FileClosed
        };
        assert_eq!((late, tickets.len()), (Err(refused), 0));
        self.closed_files.push((file, bytes));
        let bytes = self.rng.below(300 * PAGE as u64);
        self.files[one] = (self.rig.open(bytes), bytes);
        assert!(
            self.closed_files
                .iter()
                .all(|(file, _)| *file != self.files[one].0)
        );
    }

    fn rerank(&mut self) {
        let some = self.some_tickets();
        let changes: Vec<_> = some.into_iter().map(|(_, t)| (t, self.rank())).collect();
        self.rig.core.rerank(&changes).unwrap();
    }

    /// One outcome for each read, and the right one.
    fn collect(&mut self, most: u64) {
        for _ in 0..most {
            let Some(Done { tag, data }) = self.rig.core.try_next() else {
                return;
            };
            let (read, _, cancelled) = self.open.remove(&tag).expect("one outcome each");
            self.trace.push((
                tag,
                data.as_ref().map(|b| b.offset() as u32).map_err(|e| *e),
            ));
            let mut files = self.files.iter().chain(&self.closed_files);
            let bytes = files.find(|f| f.0 == read.file).unwrap().1;
            let there = bytes.saturating_sub(read.at).min(read.len.into()) as u32;
            let first = read.at / PAGE as u64;
            let last = read.at.saturating_add(u64::from(read.len.max(1)) - 1) / PAGE as u64;
            let too_long = last - first >= self.longest.into();
            // A read that went wrong, of pages this one was of.
            let wronged = |world: &World| {
                world.wronged.iter().any(|piece| {
                    piece.file == read.file.number
                        && piece.at < (last + 1) * PAGE as u64
                        && piece.at + u64::from(piece.len) > first * PAGE as u64
                })
            };
            // The same, of no others but it.
            let wronged_alone = |world: &World| {
                world.wronged.iter().any(|piece| {
                    piece.file == read.file.number
                        && piece.at >= first * PAGE as u64
                        && piece.at + u64::from(piece.len) <= (last + 1) * PAGE as u64
                })
            };
            match data {
                Ok(block) => {
                    assert_eq!(there, read.len, "bytes that are not in the file");
                    is_right(&read, &block);
                    self.blocks.push((read, block));
                }
                Err(Error::Cancelled) => assert!(cancelled || self.closed),
                Err(Error::Broken) => unreachable!("the thread is this one"),
                Err(Error::TooLong) => assert!(too_long && read.at < 1 << 51),
                Err(Error::Short { got }) => {
                    // Even no bytes are not there, past the end of a file.
                    assert!(got <= there && (got < read.len || read.len == 0));
                    assert!(got == there || wronged(&self.rig.world()));
                    assert!(!too_long || read.at > 1 << 51);
                }
                Err(Error::Os(code)) => {
                    assert!(code == BROKEN || code == ABORTED && self.closed);
                    let world = self.rig.world();
                    // At the end nothing is read again.
                    let alone = wronged_alone(&world) || self.closed && wronged(&world);
                    assert!(code == ABORTED || alone);
                }
            }
        }
    }

    fn let_go(&mut self) {
        for _ in 0..self.rng.below(8) {
            if !self.blocks.is_empty() {
                let one = self.rng.below(self.blocks.len() as u64) as usize;
                let (read, block) = self.blocks.swap_remove(one);
                // Nothing was written there since.
                is_right(&read, &block);
            }
        }
    }

    fn step(&mut self) {
        if self.rng.one_in(40) {
            self.change_file();
        }
        match self.rng.below(12) {
            0..=2 => self.submit(),
            3 => self.cancel(),
            4 => self.rerank(),
            5 => {
                let most = self.rng.below(12);
                self.collect(most);
            }
            6 | 7 => self.let_go(),
            _ => {
                self.rig.engine.turn();
            }
        }
        assert!(self.rig.core.stats().queued <= self.open.len());
    }

    /// Whatever was going on, it comes to an end with nothing lost.
    fn end(mut self) -> (Trace, Vec<Piece>) {
        // As a program that goes on collecting.
        let without_stuck = self.rig.world().stuck == 0;
        if self.rng.one_in(2) && without_stuck {
            let mut turns = 0;
            // Those cancelled are still on the disk for a while.
            while !self.open.is_empty() || self.rig.world().flying() > 0 {
                self.rig.engine.turn();
                self.collect(u64::MAX);
                self.blocks.clear();
                turns += 1;
                assert!(turns < 10_000, "it does not end: {:?}", self.open);
            }
            // The last to end are told at the turn after, and files are closed
            // one at a turn.
            for _ in 0..=self.closed_files.len() {
                self.rig.engine.turn();
            }
            self.blocks.clear();
            assert_eq!(self.rig.unused(), self.rig.store.len());
            let stats = self.rig.core.stats();
            assert_eq!((stats.wanted, stats.late), (0, 0));
            // Those closed are, and only those.
            let open = self.rig.world().files.iter().flatten().count();
            assert_eq!((open, stats.files), (self.files.len(), open));
        }
        self.closed = true;
        self.rig.core.close(true);
        self.submit();
        let mut turns = 0;
        while self.rig.engine.turn() {
            turns += 1;
            assert!(turns < 1_000, "it does not close");
        }
        self.collect(u64::MAX);
        assert!(self.open.is_empty(), "no outcome: {:?}", self.open);
        assert_eq!(self.rig.world().flying(), 0);
        for (read, block) in self.blocks.drain(..) {
            is_right(&read, &block);
        }
        assert_eq!(self.rig.unused(), self.rig.store.len());
        let started = std::mem::take(&mut self.rig.world().started);
        (self.trace, started)
    }
}

/// Requirement: whatever a program asks for and whatever the disk does, each
/// read has one outcome, with the bytes of the file or why not; no pages are of
/// two at a time; the arena is whole at the end; and the same calls on the same
/// disk do the same.
#[test]
fn whatever_happens_each_read_has_one_right_outcome() {
    for seed in 0..SEEDS {
        let play = || {
            let mut program = Program::new(seed);
            for _ in 0..60 {
                program.step();
            }
            program.end()
        };
        let _seed = Seed(seed);
        assert_eq!(play(), play());
    }
}

/// Reads of a length far from each other, each with its number.
fn far(file: FileId, count: u64, len: u32, first: u64) -> Vec<Read> {
    (first..first + count)
        .map(|i| read(file, i * (1 << 20), len, i))
        .collect()
}

/// Requirement: with thousands of reads waiting the disk goes at nine tenths of
/// its speed or more, and at the same time an urgent one waits as long as the
/// window takes, not as long as the queue: 4 ms, and its own time on the disk.
#[test]
#[cfg_attr(miri, ignore = "long, and nothing unsafe is new in it")]
fn an_urgent_read_is_quick_with_the_disk_at_full_speed() {
    for len in [140 << 10, 16 << 10] {
        for seed in 0..2 {
            let _seed = Seed(seed);
            let mut rng = Rng::new(seed);
            let mut rig = Rig::new(World::new(seed), 64 << 8, 5000, Window::Measured);
            let file = rig.open(1 << 50);
            rig.submit(&far(file, 4000, len, 0));
            // Not from a disk that is still.
            while rig.world().clock < 20_000_000 {
                rig.engine.turn();
                rig.collect();
            }
            let (start, before) = (rig.world().clock, rig.core.stats().bytes);
            let mut waits = Vec::new();
            let mut asked: Option<(u64, u64)> = None;
            let mut next = 1 << 20;
            let mut background = 4000;
            while waits.len() < 200 {
                rig.engine.turn();
                let now = rig.world().clock;
                for done in rig.collect() {
                    assert!(done.data.is_ok());
                    if let Some((_, at)) = asked.take_if(|(tag, _)| *tag == done.tag) {
                        waits.push(now - at);
                    } else {
                        // The queue stays as long as it was.
                        rig.submit(&far(file, 1, len, background));
                        background += 1;
                    }
                }
                if asked.is_none() && rng.one_in(8) {
                    let urgent = Read {
                        rank: URGENT,
                        ..read(file, next << 20, len, next)
                    };
                    rig.submit(&[urgent]);
                    asked = Some((next, now));
                    next += 1;
                }
            }
            let world = rig.world();
            let speed = (rig.core.stats().bytes - before) as f64
                / (world.clock - start) as f64
                / (world.bandwidth as f64 / 1e9);
            assert!(speed >= 0.9, "{len}: {speed}");
            waits.sort_unstable();
            let p99 = waits[waits.len() * 99 / 100];
            assert!(p99 <= 4_600_000, "{len}: {p99} ns");
        }
    }
}

/// Requirement: a program that keeps all it is given stops the reads, not those
/// that are urgent; and all goes on when it lets go.
#[test]
fn blocks_nobody_lets_go_do_not_stop_the_urgent() {
    let mut rig = Rig::new(World::new(1), 64, 200, Window::Measured);
    let file = rig.open(1 << 50);
    rig.submit(&far(file, 100, 4 * PAGE as u32, 0));
    rig.run();
    let kept = rig.collect();
    // Seven eighths of it.
    assert_eq!((kept.len(), rig.unused()), (14, 8 * PAGE));
    let urgent = Read {
        rank: URGENT,
        ..read(file, 1 << 30, 8 * PAGE as u32, 1000)
    };
    rig.submit(&[urgent]);
    rig.run();
    let done = rig.collect();
    assert_eq!((done.len(), done[0].tag), (1, 1000));
    is_right(&urgent, done[0].data.as_ref().unwrap());
    drop((kept, done));
    let mut more = 0;
    while more < 86 {
        rig.run();
        let some = rig.collect().len();
        assert_ne!(some, 0);
        more += some;
    }
    assert_eq!((rig.core.stats().queued, rig.unused()), (0, 64 * PAGE));
}

/// Requirement: a read that is cancelled on the disk has its outcome at once,
/// and its memory is nobody else's until the disk is done with it.
#[test]
fn what_is_cancelled_on_the_disk_keeps_its_memory() {
    let mut world = World::new(1);
    world.stuck = 1;
    let mut rig = Rig::new(world, 64, 100, Window::Fixed(1 << 20));
    let file = rig.open(1 << 50);
    let tickets = rig.submit(&far(file, 14, 4 * PAGE as u32, 0));
    rig.run();
    assert_eq!((rig.world().flying(), rig.unused()), (14, 8 * PAGE));
    rig.core.cancel(&tickets).unwrap();
    let done = rig.collect();
    assert_eq!(done.len(), 14);
    assert!(done.iter().all(|d| matches!(d.data, Err(Error::Cancelled))));
    assert_eq!(rig.unused(), 8 * PAGE);
    // The disk made for the tests stops at a page two reads have.
    rig.submit(&far(file, 14, 4 * PAGE as u32, 100));
    rig.run();
    assert!(rig.collect().is_empty());
    rig.core.close(true);
    while rig.engine.turn() {}
    assert_eq!((rig.collect().len(), rig.unused()), (14, 64 * PAGE));
}

/// Requirement: reads that never end do not stop the urgent, which do not wait
/// for the window they fill.
#[test]
fn reads_that_never_end_do_not_stop_the_urgent() {
    let mut world = World::new(1);
    world.stuck = 1;
    let mut rig = Rig::new(world, 256, 100, Window::Fixed(64 * PAGE));
    let file = rig.open(1 << 50);
    rig.submit(&far(file, 50, 16 * PAGE as u32, 0));
    rig.run();
    assert_eq!(rig.world().flying(), 4);
    rig.world().stuck = 0;
    let urgent = Read {
        rank: URGENT,
        ..read(file, 1 << 30, 100, 1000)
    };
    rig.submit(&[urgent]);
    rig.run();
    assert_eq!(rig.collect().len(), 1);
}

/// Requirement: thousands of reads cancelled while they wait: none is started.
#[test]
fn none_of_the_cancelled_is_started() {
    let count = if cfg!(miri) { 100 } else { 4000 };
    let mut rig = Rig::new(World::new(1), 256, 4000, Window::Fixed(1 << 20));
    let file = rig.open(1 << 50);
    let tickets = rig.submit(&far(file, count, 100, 0));
    rig.core.cancel(&tickets).unwrap();
    rig.run();
    assert_eq!(rig.world().started, []);
    assert_eq!(rig.collect().len(), count as usize);
}

/// Requirement: with a fixed window nobody looks at the time.
#[test]
fn a_fixed_window_needs_no_clock() {
    for (window, looks) in [(Window::Fixed(1 << 20), false), (Window::Measured, true)] {
        let mut rig = Rig::new(World::new(1), 256, 100, window);
        let file = rig.open(1 << 50);
        rig.submit(&far(file, 50, 100, 0));
        rig.run();
        assert_eq!(rig.world().asked_time, looks);
    }
}

/// Requirement: the time the calls that start reads take is told, for who has
/// files that are read within them.
#[test]
fn the_time_to_start_reads_is_told() {
    let mut rig = Rig::new(World::new(1), 4096, 100, Window::Measured);
    let file = rig.open(1 << 50);
    rig.submit(&far(file, 50, 100, 0));
    rig.run();
    let stats = rig.core.stats();
    assert_eq!((stats.reads, stats.starting.as_micros()), (50, 50 * 3));
}

/// Requirement: a place in the queue is free again when the outcome is
/// collected, not before: neither the queue nor the outcomes ever grow.
#[test]
fn a_place_is_taken_until_the_outcome_is_collected() {
    let rig = Rig::new(World::new(1), 64, 3, Window::Measured);
    let file = rig.open(1 << 50);
    let tickets = rig.submit(&far(file, 3, 100, 0));
    rig.core.cancel(&tickets).unwrap();
    let one = far(file, 1, 100, 9);
    let mut tickets = Vec::new();
    assert_eq!(rig.core.submit(&one, &mut tickets), Err(Refused::Full));
    assert!(rig.core.try_next().is_some());
    assert_eq!(rig.core.submit(&one, &mut tickets), Ok(()));
    assert_eq!(rig.core.submit(&one, &mut tickets), Err(Refused::Full));
}
