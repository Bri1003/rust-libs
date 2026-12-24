//! The thread that reads, a turn at a time, and what it shares with the others.

use std::io;
use std::path::Path;
use std::time::Duration;

use crate::block::Block;
use crate::gauge::Gauge;
use crate::hauler::{Config, Done, Read, Refused, Stats, Window};
use crate::outbox::Outbox;
use crate::plan::{Ask, Event, FILES, PAGE, Piece, Plan, Rank, Stop, Ticket};
use crate::store::Store;
use crate::sync::{Arc, AtomicUsize, Mutex, MutexGuard, Ordering::Relaxed};
use crate::system::{Door, Ended, System};

/// Reads started before those that have ended are looked at: a call to start
/// one takes microseconds, and one more urgent may come.
const BATCH: usize = 32;

/// Reads that have ended told at a time.
const ENDED: usize = 64;

/// What the thread that reads and the others share.
pub(crate) struct Core {
    desk: Mutex<Desk>,
    outbox: Outbox<Done>,
    store: Arc<Store>,
    door: std::sync::Arc<dyn Door>,
    queue: usize,
    /// Reads taken in whose outcome is not collected: no more than `queue`, so
    /// neither the plan nor the outbox ever needs more room.
    pending: AtomicUsize,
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
    /// Nanoseconds, as the next.
    latency: u64,
    starting: u64,
}

impl Core {
    fn desk(&self) -> MutexGuard<'_, Desk> {
        self.desk.lock().unwrap()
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

    pub(crate) fn open(&self, path: &Path) -> io::Result<u32> {
        let file = self.door.open(path)?;
        assert!(file < FILES, "no system has so many files open");
        // From here on reads may name it.
        self.files.fetch_max(file as usize + 1, Relaxed);
        Ok(file)
    }

    /// Closes the files, once the thread that reads is gone: a block that is
    /// still out keeps the memory, not them.
    pub(crate) fn shut(&self) {
        self.door.shut();
    }

    pub(crate) fn submit(&self, reads: &[Read], tickets: &mut Vec<Ticket>) -> Result<(), Refused> {
        let files = self.files.load(Relaxed);
        for read in reads {
            assert!((read.file.0 as usize) < files, "a file of another hauler");
        }
        let mut desk = self.desk();
        if desk.closed {
            return Err(Refused::Closed);
        }
        // Without the desk it only goes down.
        if reads.len() > self.queue - self.pending.load(Relaxed) {
            return Err(Refused::Full);
        }
        self.pending.fetch_add(reads.len(), Relaxed);
        tickets.reserve(reads.len());
        for read in reads {
            let ask = Ask {
                file: read.file.0,
                at: read.at,
                len: read.len,
                rank: read.rank,
                tag: read.tag,
            };
            tickets.push(desk.plan.add(&ask, |event| {
                if let Some(done) = self.outcome(event) {
                    self.outbox.putting().put(done);
                }
            }));
        }
        self.call(desk);
        Ok(())
    }

    pub(crate) fn rerank(&self, changes: &[(Ticket, Rank)]) {
        let mut desk = self.desk();
        for (ticket, rank) in changes {
            desk.plan.rerank(*ticket, *rank);
        }
        self.call(desk);
    }

    pub(crate) fn cancel(&self, tickets: &[Ticket]) {
        let mut desk = self.desk();
        let mut outbox = self.outbox.putting();
        for ticket in tickets {
            desk.plan.cancel(*ticket, |event| {
                if let Some(done) = self.outcome(event) {
                    outbox.put(done);
                }
            });
        }
        self.call(desk);
    }

    /// Takes no more reads, and drops those that wait; if `abort`, those on the
    /// disk are to end early.
    pub(crate) fn close(&self, abort: bool) {
        let mut desk = self.desk();
        desk.closed = true;
        desk.abort |= abort;
        let mut outbox = self.outbox.putting();
        desk.plan.clear(|event| {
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
            free,
            window: seen.window,
            bandwidth: seen.bandwidth,
            latency: Duration::from_nanos(seen.latency),
            asked: totals.asked,
            joined: totals.joined,
            cancelled: totals.cancelled,
            failed: totals.failed,
            reads: totals.reads,
            bytes: totals.bytes,
            starting: Duration::from_nanos(seen.starting),
        }
    }
}

/// The thread that reads: it alone starts reads and is told when they end.
pub(crate) struct Engine {
    core: Arc<Core>,
    system: Box<dyn System>,
    /// None with a fixed window: then no clock is read.
    gauge: Option<Gauge>,
    window: usize,
    /// Nanoseconds in the calls that start reads.
    starting: u64,
    /// Those started at a turn, those ended before it and their outcomes: with
    /// room for all from the start.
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
        let limits = system.limits();
        let plan = Plan::new(config.queue, store.longest(), limits);
        let (gauge, window) = match config.window {
            Window::Fixed(bytes) => (None, bytes),
            Window::Measured => {
                let least = 2 * limits.most as usize * PAGE;
                (Some(Gauge::new(least, store.len() / 2)), 0)
            }
        };
        let core = Core {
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
            batch: Vec::with_capacity(BATCH),
            ended: Vec::with_capacity(ENDED),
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
        for Ended { id, got } in self.ended.drain(..) {
            if let Some(gauge) = &mut self.gauge {
                gauge.ended(now, id, got.unwrap_or(0));
            }
            desk.plan
                .end(id, got, |event| self.done.extend(core.outcome(event)));
        }
        let before = desk.plan.pieces();
        let window = self.gauge.as_ref().map_or(self.window, Gauge::window);
        let stop = loop {
            if self.batch.len() == BATCH {
                break None;
            }
            let take = |pages, urgent| core.store.pages().take(pages, urgent);
            match desk.plan.next(window, take) {
                Ok(piece) => self.batch.push(piece),
                Err(stop) => break Some(stop),
            }
        };
        if let Some(gauge) = &mut self.gauge {
            let id = self.batch.first().map_or(0, |piece| piece.id);
            let held = matches!(stop, None | Some(Stop::Window | Stop::Depth));
            gauge.started(now, id, self.batch.len(), before, held);
        }
        let gauge = self.gauge.as_ref();
        desk.seen = Seen {
            window: gauge.map_or(self.window, Gauge::target),
            bandwidth: gauge.map_or(0, Gauge::bandwidth),
            latency: gauge.and_then(Gauge::latency).unwrap_or(0),
            starting: self.starting,
        };
        let over = desk.closed && desk.plan.is_empty();
        let abort = std::mem::take(&mut desk.abort);
        // A call from here on is seen by the wait below.
        desk.asleep = stop.is_some();
        drop(desk);

        if !self.done.is_empty() {
            let mut outbox = core.outbox.putting();
            self.done.drain(..).for_each(|done| outbox.put(done));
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
        self.system.wait(&mut self.ended, stop.is_some());
        true
    }
}

impl Drop for Engine {
    /// The program must not wait for outcomes that will not come, however the
    /// thread ends.
    fn drop(&mut self) {
        self.core.outbox.finish();
    }
}
