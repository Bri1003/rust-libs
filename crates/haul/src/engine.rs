//! The thread that reads, a turn at a time, and what it shares with the others.

use std::io;
use std::path::Path;
use std::time::Duration;

use crate::block::Block;
use crate::error::Error;
use crate::gauge::{Gauge, WAIT};
use crate::hauler::{Config, Done, FileId, Read, Refused, Stats, Ticket, Window};
use crate::locks::lock;
use crate::outbox::Outbox;
use crate::plan::{Ask, Event, FILES, PAGE, Piece, Plan, Rank, Stop};
use crate::store::Store;
use crate::sync::{Arc, AtomicUsize, Mutex, MutexGuard, Ordering::Relaxed};
use crate::system::{Door, Ended, System};

/// Reads started before those that have ended are looked at: a call to start
/// one takes microseconds, and one more urgent may come.
const BATCH: usize = 32;

/// The most bytes on the disk when they are measured: eight reads of 1 MiB, which is
/// how those who make SSDs measure the best they do. On faster ones an urgent read
/// waits less for it.
const WIDEST: usize = 8 << 20;

/// Nanoseconds in which no read may end for the sake of the place kept for one
/// that waits. A program that is done with its blocks in a few frames has let
/// them go by then; one that keeps them until it has others never would.
const STALL: u64 = 250_000_000;

/// What the thread that reads and the others share.
pub(crate) struct Core {
    /// In its files and tickets: no other hauler of the process has it.
    id: u32,
    desk: Mutex<Desk>,
    outbox: Outbox<Done>,
    store: Arc<Store>,
    door: std::sync::Arc<dyn Door>,
    queue: usize,
    /// Reads taken in whose outcome is not collected: no more than `queue`, so
    /// neither the plan nor the outbox ever needs more room.
    pending: AtomicUsize,
    /// Those that are open.
    files: AtomicUsize,
}

struct Desk {
    plan: Plan,
    /// The thread that reads looks again only when called, or when a read ends.
    asleep: bool,
    closed: bool,
    /// What is on the disk is to end early.
    abort: bool,
    seen: Seen,
}

/// What only the thread that reads knows, as it was at its last turn.
#[derive(Clone, Copy, Default)]
struct Seen {
    window: usize,
    bandwidth: u64,
    /// Nanoseconds.
    starting: u64,
}

impl Core {
    fn desk(&self) -> MutexGuard<'_, Desk> {
        lock(&self.desk)
    }

    /// Lets the desk go after a change the thread that reads has to see.
    fn call(&self, mut desk: MutexGuard<'_, Desk>) {
        let asleep = std::mem::replace(&mut desk.asleep, false);
        drop(desk);
        if asleep {
            self.door.wake();
        }
    }

    /// What an event of the plan is to the program.
    fn outcome(&self, event: Event) -> Option<Done> {
        let (tag, data) = match event {
            Event::Done(tag, Ok(view)) => (tag, Ok(Block::new(&self.store, view))),
            Event::Done(tag, Err(error)) => (tag, Err(error)),
            Event::Free { first, pages } => {
                // Whoever has the desk looks for what to read next.
                self.store.pages().let_go(first, pages);
                return None;
            }
        };
        Some(Done { tag, data })
    }

    pub(crate) fn open(&self, path: &Path, cached: bool) -> io::Result<FileId> {
        let number = self.door.open(path, cached)?;
        assert!(number < FILES, "no system has so many files open");
        self.files.fetch_add(1, Relaxed);
        Ok(FileId {
            hauler: self.id,
            number,
            turn: self.desk().plan.open(number),
        })
    }

    pub(crate) fn close_file(&self, file: FileId) -> Result<(), Refused> {
        self.own([file.hauler])?;
        let mut desk = self.desk();
        if !desk.plan.is_open(file.number, file.turn) {
            return Err(Refused::FileClosed);
        }
        desk.plan.shut(file.number);
        self.call(desk);
        Ok(())
    }

    /// Closes the files, once the thread that reads is gone: a block that is
    /// still out keeps the memory, not them.
    pub(crate) fn close_files(&self) {
        self.door.close_all();
    }

    fn own(&self, haulers: impl IntoIterator<Item = u32>) -> Result<(), Refused> {
        let own = haulers.into_iter().all(|id| id == self.id);
        own.then_some(()).ok_or(Refused::Foreign)
    }

    pub(crate) fn submit(&self, reads: &[Read], tickets: &mut Vec<Ticket>) -> Result<(), Refused> {
        self.own(reads.iter().map(|read| read.file.hauler))?;
        let mut desk = self.desk();
        if desk.closed {
            return Err(Refused::Closed);
        }
        let is_open = |read: &Read| desk.plan.is_open(read.file.number, read.file.turn);
        if !reads.iter().all(is_open) {
            return Err(Refused::FileClosed);
        }
        if reads.is_empty() {
            return Ok(());
        }
        // Without the desk it only goes down.
        if reads.len() > self.queue - self.pending.load(Relaxed) {
            return Err(Refused::Full);
        }
        self.pending.fetch_add(reads.len(), Relaxed);
        tickets.reserve(reads.len());
        for read in reads {
            let ask = Ask {
                file: read.file.number,
                at: read.at,
                len: read.len,
                rank: read.rank,
                tag: read.tag,
            };
            let request = desk.plan.add(&ask, |event| {
                if let Some(done) = self.outcome(event) {
                    self.outbox.putting().put(done);
                }
            });
            tickets.push(Ticket {
                hauler: self.id,
                request,
            });
        }
        self.call(desk);
        Ok(())
    }

    pub(crate) fn rerank(&self, changes: &[(Ticket, Rank)]) -> Result<(), Refused> {
        self.own(changes.iter().map(|(ticket, _)| ticket.hauler))?;
        if changes.is_empty() {
            return Ok(());
        }
        let mut desk = self.desk();
        for (ticket, rank) in changes {
            desk.plan.rerank(ticket.request, *rank);
        }
        self.call(desk);
        Ok(())
    }

    pub(crate) fn cancel(&self, tickets: &[Ticket]) -> Result<(), Refused> {
        self.own(tickets.iter().map(|ticket| ticket.hauler))?;
        if tickets.is_empty() {
            return Ok(());
        }
        let mut desk = self.desk();
        let mut outbox = self.outbox.putting();
        for ticket in tickets {
            desk.plan.cancel(ticket.request, |event| {
                if let Some(done) = self.outcome(event) {
                    outbox.put(done);
                }
            });
        }
        self.call(desk);
        Ok(())
    }

    /// Takes no more reads, and drops those that wait; if `abort`, those on the
    /// disk are to end early.
    pub(crate) fn close(&self, abort: bool) {
        let mut desk = self.desk();
        desk.closed = true;
        desk.abort |= abort;
        let mut outbox = self.outbox.putting();
        desk.plan.clear(abort, |event| {
            if let Some(done) = self.outcome(event) {
                outbox.put(done);
            }
        });
        self.call(desk);
    }

    pub(crate) fn next(&self) -> Option<Done> {
        self.collected(self.outbox.next())
    }

    pub(crate) fn try_next(&self) -> Option<Done> {
        self.collected(self.outbox.try_next())
    }

    fn collected(&self, done: Option<Done>) -> Option<Done> {
        if done.is_some() {
            self.pending.fetch_sub(1, Relaxed);
        }
        done
    }

    pub(crate) fn system(&self) -> &'static str {
        self.door.name()
    }

    pub(crate) fn store(&self) -> &Arc<Store> {
        &self.store
    }

    pub(crate) fn stats(&self) -> Stats {
        let free = self.store.pages().unused() as usize * PAGE;
        let desk = self.desk();
        let (plan, seen) = (&desk.plan, desk.seen);
        let totals = plan.totals();
        Stats {
            queued: plan.queued(),
            flying: plan.pieces(),
            flying_bytes: plan.flying(),
            late: plan.late(),
            free,
            wanted: plan.wants() as usize * PAGE,
            window: seen.window,
            bandwidth: seen.bandwidth,
            asked: totals.asked,
            joined: totals.joined,
            cancelled: totals.cancelled,
            failed: totals.failed,
            reads: totals.reads,
            bytes: totals.bytes,
            files: self.files.load(Relaxed),
            starting: Duration::from_nanos(seen.starting),
        }
    }
}

/// The thread that reads: it alone starts reads and is told when they end.
pub(crate) struct Engine {
    core: Arc<Core>,
    system: Box<dyn System>,
    /// None with a fixed window: then there is nothing to measure.
    gauge: Option<Gauge>,
    window: usize,
    /// Nanoseconds in the calls that start reads.
    starting: u64,
    /// Since when no read has ended, with none that can start but for a place that
    /// is kept.
    stalled: Option<u64>,
    /// Those started at a turn, those ended before it and their outcomes: with
    /// room for all from the start. All that have ended are told at once: with some
    /// left out, a disk that has nothing more to read would seem at work.
    batch: Vec<Piece>,
    ended: Vec<Ended>,
    done: Vec<Done>,
}

impl Engine {
    pub(crate) fn new(
        config: &Config,
        store: Arc<Store>,
        door: std::sync::Arc<dyn Door>,
        system: Box<dyn System>,
    ) -> Self {
        static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let limits = system.limits();
        let plan = Plan::new(config.queue, store.longest(), limits);
        let (gauge, window) = match config.window {
            Window::Fixed(bytes) => (None, bytes),
            Window::Measured => {
                let longest = limits.most as usize * PAGE;
                (Some(Gauge::new(longest, WIDEST.min(store.len() / 2))), 0)
            }
        };
        let core = Core {
            id: NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            desk: Mutex::new(Desk {
                plan,
                asleep: false,
                closed: false,
                abort: false,
                seen: Seen::default(),
            }),
            outbox: Outbox::new(config.queue),
            store,
            door,
            queue: config.queue,
            pending: AtomicUsize::new(0),
            files: AtomicUsize::new(0),
        };
        Self {
            core: Arc::new(core),
            system,
            gauge,
            window,
            starting: 0,
            stalled: None,
            batch: Vec::with_capacity(BATCH),
            ended: Vec::with_capacity(limits.depth as usize),
            done: Vec::with_capacity(config.queue),
        }
    }

    pub(crate) fn core(&self) -> &Arc<Core> {
        &self.core
    }

    /// 0 with a fixed window: then there is nothing to measure.
    fn now(&self) -> u64 {
        self.gauge.as_ref().map_or(0, |_| self.system.now())
    }

    /// Tells what has ended, starts what comes next and waits for something to
    /// happen; false once closed, with nothing left on the disk.
    pub(crate) fn turn(&mut self) -> bool {
        let now = self.now();
        let core = &*self.core;
        let mut desk = core.desk();
        let still = self.ended.is_empty();
        for Ended { id, got } in self.ended.drain(..) {
            if let Some(gauge) = &mut self.gauge {
                gauge.ended(got.unwrap_or(0));
            }
            desk.plan
                .end(id, got, |event| self.done.extend(core.outcome(event)));
        }
        if let Some(gauge) = &mut self.gauge {
            gauge.turn(now, desk.plan.flying() == 0);
            desk.plan.tell_time(now);
        }
        let window = self.gauge.as_ref().map_or(self.window, Gauge::window);
        core.store.pages().look_again();
        let stop = loop {
            if self.batch.len() == BATCH {
                break None;
            }
            match desk.plan.next(window, &*core.store) {
                Ok(piece) => self.batch.push(piece),
                Err(stop) => break Some(stop),
            }
        };
        if let Some(gauge) = &mut self.gauge {
            let held = matches!(stop, None | Some(Stop::Window | Stop::Depth));
            gauge.held(now, held);
        }
        desk.seen = Seen {
            window,
            bandwidth: self.gauge.as_ref().map_or(0, Gauge::bandwidth),
            starting: self.starting,
        };
        let gone = desk.plan.gone();
        // One file at a turn: there may be others, and reads to start before.
        let more = stop.is_none() || gone.is_some();
        let mut patience = if more { 0 } else { u64::MAX };
        if stop.is_some() && core.store.pages().keeps_place() {
            let now = self.system.now();
            // What is on the disk may never end.
            let since = self.stalled.filter(|_| still).unwrap_or(now);
            self.stalled = Some(since);
            let left = STALL.saturating_sub(now - since);
            if left == 0 {
                core.store.pages().give_way();
                self.stalled = None;
            }
            patience = patience.min(left);
        } else {
            self.stalled = None;
        }
        if desk.plan.queued() > 0 {
            // Then others may go, though nothing ends.
            let late = match &self.gauge {
                // The window will be the least there is, soon after it is known that
                // nothing does.
                Some(gauge) if matches!(stop, Some(Stop::Window | Stop::Depth)) => {
                    desk.plan.until_late(gauge.least()).max(WAIT)
                }
                _ => desk.plan.until_late(window),
            };
            patience = patience.min(late);
        }
        let over = desk.closed && desk.plan.is_empty() && gone.is_none();
        let told = desk.closed && desk.plan.owes_nothing();
        let abort = std::mem::take(&mut desk.abort);
        // A call from here on is seen by the wait below.
        desk.asleep = !more;
        drop(desk);

        if !self.done.is_empty() {
            let mut outbox = core.outbox.putting();
            self.done.drain(..).for_each(|done| outbox.put(done));
        }
        if told {
            // What is still on the disk may never end: nobody waits for it.
            core.outbox.finish();
        }
        if over {
            return false;
        }
        if !self.batch.is_empty() {
            let from = self.now();
            // SAFETY: the plan has just had these pages from the store for
            // these pieces, and lets them go only when they end.
            unsafe { self.system.start(&self.batch) };
            self.starting += self.now() - from;
            self.batch.clear();
        }
        if abort {
            self.system.abort();
        }
        if let Some(file) = gone {
            // It may take the system a while.
            core.door.close(file);
            core.files.fetch_sub(1, Relaxed);
        }
        self.system.wait(&mut self.ended, patience);
        true
    }
}

impl Drop for Engine {
    /// The program must not wait for outcomes that will not come, however the
    /// thread ends: each read that has none has one here.
    fn drop(&mut self) {
        let core = &*self.core;
        let mut desk = core.desk();
        desk.closed = true;
        let mut outbox = core.outbox.putting();
        self.done.drain(..).for_each(|done| outbox.put(done));
        desk.plan.abandon(|tag| {
            let data = Err(Error::Broken);
            outbox.put(Done { tag, data });
        });
        drop((desk, outbox));
        core.outbox.finish();
    }
}
