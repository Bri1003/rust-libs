//! What to read next: a queue of requests in, reads for the system out.
//!
//! It knows no clock, no thread and no system, and allocates nothing after it
//! is made: the same calls give the same reads.
//!
//! A request waits in the queue, by its rank, and in the index, by its place
//! on the disk. When its turn comes it takes with it the ones next to it: that
//! is a *load*, pages of one file in a row for a run of the arena. A load goes
//! to the system as one *piece*, or, for a request longer than a piece, as
//! several, each in its turn.
//!
//! The order is strict, but for two cases. The urgent have a window of their own:
//! when it is full the others go on in theirs. And requests are in classes by
//! their length: one there is no memory for is passed by those of the shorter
//! classes, that may find some. So that they do not take it all, for ever,
//! [`Room`] keeps a place for the first that waits.

#![forbid(unsafe_code)]

use crate::error::Error;
use crate::heap::{CLASSES, Heaps, Key};
use crate::index::{Index, NONE};

/// Reads start at a multiple of this and are as long as one, on the disk and
/// in memory.
pub(crate) const PAGE: usize = 4 << 10;

/// Bytes past any file there is, and within what `place` can say.
const END: u64 = 1 << 52;

/// Files a plan tells apart.
pub(crate) const FILES: u32 = 1 << 24;

/// Pages of the longest request of each class but the last: 16, 64 and 256 KiB.
const CLASS: [u32; CLASSES - 1] = [4, 16, 64];

/// How many windows the system reads before a piece that was there already is
/// late: it does not count any more, or those that never end would take the
/// window for themselves.
const LATE: u64 = 4;

/// Nanoseconds it is there before that, by who has a clock: what is read from memory
/// goes past it, however soon it would have its turn at the disk. The largest window
/// that is measured, 8 MiB, lasts less than this on all but the slowest disks: a hard
/// disk with short reads all over it gives 10 MB/s or more.
const AGE: u64 = 1_000_000_000;

/// One over the part of the depth, and of the arena, that only urgent reads
/// may take.
pub(crate) const RESERVE: u32 = 8;

/// Which reads go first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Rank {
    /// Goes before all that is not, has a window of its own, and memory kept
    /// for it.
    pub urgent: bool,
    /// The lower goes first; of equals, the one that came first.
    pub order: u64,
}

/// A request, until its outcome is out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Ticket {
    slot: u32,
    turn: u32,
}

/// What suits the system the reads go to.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Limits {
    /// Pages nobody asked for that it is worth reading to make one read of
    /// two.
    pub(crate) gap: u32,
    /// Pages of the longest piece.
    pub(crate) most: u32,
    /// Pieces it has at a time.
    pub(crate) depth: u32,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Ask {
    pub(crate) file: u32,
    pub(crate) at: u64,
    pub(crate) len: u32,
    pub(crate) rank: Rank,
    pub(crate) tag: u64,
}

/// A read for the system.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Piece {
    /// Its number until it ends, under the depth.
    pub(crate) id: u32,
    pub(crate) file: u32,
    /// Bytes: whole pages, both.
    pub(crate) at: u64,
    pub(crate) len: u32,
    /// The first page of the arena it fills.
    pub(crate) page: u32,
}

/// The arena, for the reads that need some of it.
pub(crate) trait Room {
    /// The first of some pages in a row, if there are, for an urgent read or for
    /// another; `waited` if it is the one of [`wait`](Self::wait).
    fn take(&mut self, pages: u32, urgent: bool, waited: bool) -> Option<u32>;

    /// The first that has to wait for its pages, and whether it is urgent: the
    /// others are not to have them all. None if there is no such read any more.
    fn wait(&mut self, _: Option<(u32, bool)>) {}
}

/// Why there is no other read now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Stop {
    /// Nobody asked for more.
    Idle,
    /// The bytes on the disk are as many as they may be: of the first, though it
    /// is for memory that the others do not go, or of who may go before it.
    Window,
    /// The pieces are.
    Depth,
    /// The arena has no room for the first in the queue, nor for any that may
    /// pass it.
    Memory,
}

/// Bytes in the arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct View {
    pub(crate) at: usize,
    pub(crate) len: u32,
}

impl View {
    /// The pages it is in, one at least: the first, and how many.
    pub(crate) fn pages(self) -> (u32, u32) {
        let (first, pages) = span(self.at as u64, self.len);
        (first as u32, pages)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Event {
    /// The outcome of the request with this tag.
    Done(u64, Result<View, Error>),
    /// The system is done with these pages of the arena, and the plan too.
    Free { first: u32, pages: u32 },
}

/// Counts from the start.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Totals {
    pub(crate) asked: u64,
    pub(crate) joined: u64,
    pub(crate) cancelled: u64,
    pub(crate) failed: u64,
    pub(crate) reads: u64,
    pub(crate) bytes: u64,
}

#[derive(Debug, Clone, Copy)]
struct Slot {
    at: u64,
    tag: u64,
    key: Key,
    len: u32,
    file: u32,
    /// The load it is in, once it has begun.
    load: u32,
    /// The requests next to it in the load.
    next_to: [u32; 2],
    /// Odd while the slot has a request; a ticket has the number of its own.
    turn: u32,
    /// What it was read with had an error: it goes by itself.
    alone: bool,
}

#[derive(Debug, Clone, Copy)]
struct Load {
    /// Its first request, if any is still wanted.
    first: u32,
    file: u32,
    /// Its first page in the file.
    from: u64,
    /// Its first page in the arena.
    run: u32,
    pages: u32,
    /// Pages given to the system.
    sent: u32,
    /// Pieces the system has.
    out: u32,
    /// Bytes from its start that are good, once a piece came back with less
    /// than it was to.
    good: u64,
    /// Why they are not more, if not for the end of the file.
    code: Option<i32>,
}

#[derive(Debug, Clone, Copy)]
struct Flight {
    load: u32,
    /// Bytes from the start of the load.
    skip: u64,
    len: u32,
    urgent: bool,
    late: bool,
    /// Bytes the system had read when it started, and what time it was.
    since: u64,
    began: u64,
    /// The ones that started before it and after it, of those not late.
    next_to: [u32; 2],
}

#[derive(Debug, Clone, Copy, Default)]
struct File {
    /// How many times its number was given to a file.
    turn: u32,
    /// Requests that have not begun, and loads.
    users: u32,
    /// Others may ask for it.
    open: bool,
}

/// Requests that go together: from one to another in the index.
#[derive(Debug, Clone, Copy)]
struct Group {
    first: u32,
    last: u32,
    from: u64,
    pages: u32,
}

#[derive(Debug)]
pub(crate) struct Plan {
    limits: Limits,
    longest: u32,
    slots: Vec<Slot>,
    free_slots: Vec<u32>,
    loads: Vec<Load>,
    free_loads: Vec<u32>,
    flights: Vec<Flight>,
    free_flights: Vec<u32>,
    /// The requests with something still to be given to the system.
    queue: Heaps,
    /// Those of them that have not begun.
    index: Index,
    /// The others.
    halves: Vec<u32>,
    arrivals: u64,
    /// Bytes the system has, but for the late: of the others, and of the urgent.
    flying: [usize; 2],
    /// Pieces that are late.
    late: usize,
    /// Bytes the system has read.
    read: u64,
    /// Nanoseconds, if there is a clock.
    now: Option<u64>,
    /// Of the pieces that are not late, the first that started and the last.
    ends: [u32; 2],
    /// The request [`Room`] keeps a place for; and whether it keeps any.
    waiter: u32,
    keeps: bool,
    files: Vec<File>,
    /// Those to be closed.
    gone: Vec<u32>,
    /// What goes wrong from here on is not tried again.
    last: bool,
    totals: Totals,
}

/// The page `at` is in, and in how many `len` bytes from there are.
fn span(at: u64, len: u32) -> (u64, u32) {
    let first = at / PAGE as u64;
    let last = (at + u64::from(len.max(1)) - 1) / PAGE as u64;
    (first, (last - first + 1) as u32)
}

const fn place(file: u32, page: u64) -> u64 {
    ((file as u64) << 40) | page
}

fn class(pages: u32) -> usize {
    let class = CLASS.iter().position(|most| pages <= *most);
    class.unwrap_or(CLASSES - 1)
}

impl Plan {
    /// For up to `requests` at a time, none of them of more than `longest`
    /// pages.
    pub(crate) fn new(requests: usize, longest: u32, limits: Limits) -> Self {
        let depth = limits.depth as usize;
        let slot = Slot {
            at: 0,
            tag: 0,
            key: Key::new(false, 0, 0),
            len: 0,
            file: 0,
            load: NONE,
            next_to: [NONE; 2],
            turn: 0,
            alone: false,
        };
        let load = Load {
            first: NONE,
            file: 0,
            from: 0,
            run: 0,
            pages: 0,
            sent: 0,
            out: 0,
            good: 0,
            code: None,
        };
        let flight = Flight {
            load: NONE,
            skip: 0,
            len: 0,
            urgent: false,
            late: false,
            since: 0,
            began: 0,
            next_to: [NONE; 2],
        };
        let backwards = |n: usize| (0..n as u32).rev().collect();
        Self {
            limits,
            longest,
            slots: vec![slot; requests],
            free_slots: backwards(requests),
            // Each has a request, or a piece with the system, or both.
            loads: vec![load; requests + depth],
            free_loads: backwards(requests + depth),
            flights: vec![flight; depth],
            free_flights: backwards(depth),
            queue: Heaps::new(requests),
            index: Index::new(requests),
            halves: Vec::with_capacity(requests),
            arrivals: 0,
            flying: [0; 2],
            late: 0,
            read: 0,
            now: None,
            ends: [NONE; 2],
            waiter: NONE,
            keeps: false,
            files: Vec::new(),
            gone: Vec::new(),
            last: false,
            totals: Totals::default(),
        }
    }

    /// What time it is: for who has a clock, before [`next`](Self::next).
    pub(crate) fn tell_time(&mut self, now: u64) {
        self.now = Some(now);
    }

    /// Requests that wait for the system, or for it to have all of them.
    pub(crate) fn queued(&self) -> usize {
        self.queue.len()
    }

    /// Pieces the system has.
    pub(crate) fn pieces(&self) -> usize {
        self.flights.len() - self.free_flights.len()
    }

    /// Their bytes, but for the late ones.
    pub(crate) fn flying(&self) -> usize {
        self.flying[0] + self.flying[1]
    }

    /// Pieces the system seems to have forgotten.
    pub(crate) fn late(&self) -> usize {
        self.late
    }

    /// Pages in a row the first request without memory waits for; 0 if there is
    /// none.
    pub(crate) fn wants(&self) -> u32 {
        match self.slots.get(self.waiter as usize) {
            Some(slot) => span(slot.at, slot.len).1,
            None => 0,
        }
    }

    /// A file has this number from here on: which of those that had it.
    pub(crate) fn open(&mut self, file: u32) -> u32 {
        if file as usize >= self.files.len() {
            self.files.resize(file as usize + 1, File::default());
            // For all at once, later.
            self.gone.reserve(self.files.len());
        }
        let file = &mut self.files[file as usize];
        file.open = true;
        file.turn = file.turn.wrapping_add(1);
        file.turn
    }

    /// Whether the file that had this number at that turn can be asked for.
    pub(crate) fn is_open(&self, file: u32, turn: u32) -> bool {
        let file = self.files.get(file as usize);
        file.is_some_and(|file| file.open && file.turn == turn)
    }

    /// Nobody will ask for a file any more: it is `gone` when nobody that did is
    /// left.
    pub(crate) fn shut(&mut self, file: u32) {
        self.files[file as usize].open = false;
        if self.files[file as usize].users == 0 {
            self.gone.push(file);
        }
    }

    /// A file that is to be closed: the system has no piece of it.
    pub(crate) fn gone(&mut self) -> Option<u32> {
        self.gone.pop()
    }

    fn leave_file(&mut self, file: u32, users: u32) {
        let left = &mut self.files[file as usize];
        left.users -= users;
        if left.users == 0 && !left.open {
            self.gone.push(file);
        }
    }

    pub(crate) fn totals(&self) -> Totals {
        self.totals
    }

    /// Nothing waits and nothing is with the system.
    pub(crate) fn is_empty(&self) -> bool {
        self.queued() == 0 && self.pieces() == 0
    }

    /// Every request has its outcome: what the system still has is of nobody.
    pub(crate) fn owes_nothing(&self) -> bool {
        self.free_slots.len() == self.slots.len()
    }

    /// Takes a request in. One that can never be read is not, and its outcome
    /// comes at once. There is room: the caller counts.
    pub(crate) fn add(&mut self, ask: &Ask, mut each: impl FnMut(Event)) -> Ticket {
        self.totals.asked += 1;
        let refused = if ask.at >= END - u64::from(u32::MAX) {
            Some(Error::Short { got: 0 })
        } else if span(ask.at, ask.len).1 > self.longest {
            Some(Error::TooLong)
        } else {
            None
        };
        if let Some(error) = refused {
            self.totals.failed += 1;
            each(Event::Done(ask.tag, Err(error)));
            return Ticket { slot: 0, turn: 0 };
        }
        let id = self.free_slots.pop().expect("the caller counts them");
        let slot = &mut self.slots[id as usize];
        slot.at = ask.at;
        slot.tag = ask.tag;
        slot.key = Key::new(ask.rank.urgent, ask.rank.order, self.arrivals);
        slot.len = ask.len;
        slot.file = ask.file;
        slot.turn = slot.turn.wrapping_add(1);
        slot.alone = false;
        let turn = slot.turn;
        self.arrivals += 1;
        self.enter(id);
        Ticket { slot: id, turn }
    }

    /// Puts a request in the queue, from its start.
    fn enter(&mut self, id: u32) {
        let slot = &mut self.slots[id as usize];
        slot.load = NONE;
        let (page, pages) = span(slot.at, slot.len);
        self.files[slot.file as usize].users += 1;
        self.index.put(id, place(slot.file, page));
        self.queue.put(id, class(pages), slot.key);
    }

    /// Another rank for a request, as far as the system does not have it yet.
    pub(crate) fn rerank(&mut self, ticket: Ticket, rank: Rank) {
        if let Some(id) = self.live(ticket) {
            let slot = &mut self.slots[id as usize];
            let was_urgent = slot.key.is_urgent();
            slot.key = slot.key.ranked(rank.urgent, rank.order);
            if self.queue.key(id).is_some() {
                self.queue.change(id, slot.key);
            }
            if rank.urgent != was_urgent {
                // It does not wait for memory in the same way.
                self.wait_no_more(id);
            }
        }
    }

    /// Drops a request, whose outcome comes at once. What the system has of it
    /// keeps its pages until it ends.
    pub(crate) fn cancel(&mut self, ticket: Ticket, each: impl FnMut(Event)) {
        if let Some(id) = self.live(ticket) {
            self.drop_request(id, each);
        }
    }

    /// Drops every request the system does not have whole. If `last`, those it
    /// has are not asked for again, whatever becomes of them.
    pub(crate) fn clear(&mut self, last: bool, mut each: impl FnMut(Event)) {
        self.last |= last;
        while let Some((_, id)) = self.queue.first(CLASSES, true) {
            self.drop_request(id, &mut each);
        }
    }

    /// Tells the tag of each request, and forgets them all. The plan may be
    /// broken: after this it only counts.
    pub(crate) fn abandon(&mut self, mut each: impl FnMut(u64)) {
        self.queue.clear();
        self.waiter = NONE;
        for slot in &mut self.slots {
            if slot.turn % 2 == 1 {
                slot.turn = slot.turn.wrapping_add(1);
                self.totals.failed += 1;
                each(slot.tag);
            }
        }
    }

    fn live(&self, ticket: Ticket) -> Option<u32> {
        let slot = self.slots.get(ticket.slot as usize)?;
        (slot.turn == ticket.turn && ticket.turn % 2 == 1).then_some(ticket.slot)
    }

    fn drop_request(&mut self, id: u32, mut each: impl FnMut(Event)) {
        let slot = self.slots[id as usize];
        self.totals.cancelled += 1;
        each(Event::Done(slot.tag, Err(Error::Cancelled)));
        if slot.load == NONE {
            self.queue.take(id);
            self.index.take(id);
            self.leave_file(slot.file, 1);
        } else {
            let [before, after] = slot.next_to;
            match before {
                NONE => self.loads[slot.load as usize].first = after,
                _ => self.slots[before as usize].next_to[1] = after,
            }
            if after != NONE {
                self.slots[after as usize].next_to[0] = before;
            }
            self.send_no_more(slot.load, id);
            self.close(slot.load, each);
        }
        self.free(id);
    }

    fn free(&mut self, id: u32) {
        let slot = &mut self.slots[id as usize];
        slot.turn = slot.turn.wrapping_add(1);
        self.free_slots.push(id);
        self.wait_no_more(id);
    }

    /// If it was this one that waited for memory, nobody does.
    fn wait_no_more(&mut self, id: u32) {
        if self.waiter == id {
            self.waiter = NONE;
        }
    }

    /// The next read for the system, with so many bytes there at most: of all when one
    /// that is not urgent starts, of the urgent when one of them does.
    ///
    /// While the first in the queue has to wait, so do the others, but for these:
    /// if it is urgent and waits for the window, those that are not urgent; if it
    /// waits for memory, those of a shorter class, and what has begun, since it
    /// has its own and will give it back.
    pub(crate) fn next(&mut self, window: usize, mut room: impl Room) -> Result<Piece, Stop> {
        self.leave_late(window);
        if self.keeps && self.waiter == NONE {
            room.wait(None);
            self.keeps = false;
        }
        // Who may go: the classes under one, and whether the urgent of them.
        let (mut under, mut quick) = (CLASSES, true);
        let mut stop = Stop::Idle;
        loop {
            let mut first = self.queue.first(under, quick);
            if under < CLASSES {
                let halves = self.halves.iter();
                let halves = halves.filter_map(|id| Some((self.queue.key(*id)?, *id)));
                let halves = halves.filter(|(key, _)| quick || !key.is_urgent());
                first = first.into_iter().chain(halves).min();
            }
            let Some((key, id)) = first else {
                return Err(stop);
            };
            let urgent = key.is_urgent();
            let depth = self.limits.depth;
            let depth = depth - if urgent { 0 } else { depth / RESERVE };
            if self.pieces() >= depth as usize {
                return Err(Stop::Depth);
            }
            let mut group = None;
            // Before looking for neighbours, which takes longer.
            let fits = self.fits(PAGE, urgent, window) && {
                let pages = match self.slots[id as usize].load {
                    NONE => group.insert(self.gather(id)).pages,
                    load => {
                        let load = &self.loads[load as usize];
                        load.pages - load.sent
                    }
                };
                let pages = pages.min(self.limits.most);
                self.fits(pages as usize * PAGE, urgent, window)
            };
            if !fits {
                if !urgent {
                    return Err(Stop::Window);
                }
                quick = false;
                if stop == Stop::Idle {
                    stop = Stop::Window;
                }
                continue;
            }
            if group.is_none_or(|group| self.begin(id, group, &mut room)) {
                return Ok(self.send(id));
            }
            if stop == Stop::Idle {
                stop = Stop::Memory;
            }
            let slot = &self.slots[id as usize];
            let (_, pages) = span(slot.at, slot.len);
            // The first of all, not one there for want of window for the first.
            if under == CLASSES && quick && self.waiter != id {
                (self.waiter, self.keeps) = (id, true);
                room.wait(Some((pages, urgent)));
                // The place kept for the one before may be what it needs.
                continue;
            }
            under = class(pages);
        }
    }

    /// Whether there may be so many bytes more: one read of its kind always.
    fn fits(&self, bytes: usize, urgent: bool, window: usize) -> bool {
        let own = self.flying[usize::from(urgent)];
        let there = if urgent { own } else { self.flying() };
        own == 0 || there + bytes <= window
    }

    /// Nanoseconds until the first that started is late, if nothing ends before: 0 if it
    /// is, and without end if it takes more than time.
    pub(crate) fn until_late(&self, window: usize) -> u64 {
        let longest = self.limits.most as usize * PAGE;
        let most = LATE.saturating_mul(window.max(longest) as u64);
        match self.flights.get(self.ends[0] as usize) {
            Some(flight) if self.read - flight.since >= most => self
                .now
                .map_or(0, |now| AGE.saturating_sub(now - flight.began)),
            _ => u64::MAX,
        }
    }

    /// Those that started so long ago that they may never end do not count.
    fn leave_late(&mut self, window: usize) {
        while self.until_late(window) == 0 {
            let id = self.ends[0];
            self.count_no_more(id);
            self.flights[id as usize].late = true;
            self.late += 1;
        }
    }

    /// A piece that was not late is, or has ended.
    fn count_no_more(&mut self, piece: u32) {
        let flight = self.flights[piece as usize];
        self.flying[usize::from(flight.urgent)] -= flight.len as usize;
        self.link(flight.next_to[0], flight.next_to[1]);
    }

    /// Makes one piece the next that started after another, or the first, or the
    /// last.
    fn link(&mut self, before: u32, after: u32) {
        match self.flights.get_mut(before as usize) {
            Some(flight) => flight.next_to[1] = after,
            None => self.ends[0] = after,
        }
        match self.flights.get_mut(after as usize) {
            Some(flight) => flight.next_to[0] = before,
            None => self.ends[1] = before,
        }
    }

    /// The request and those next to it that make one piece with it: of its
    /// file, as urgent as it is, with few pages between them.
    fn gather(&self, id: u32) -> Group {
        let head = &self.slots[id as usize];
        let (mut from, pages) = span(head.at, head.len);
        let mut to = from + u64::from(pages);
        let (gap, most) = (u64::from(self.limits.gap), u64::from(self.limits.most));
        let joins = |id: u32| {
            let slot = &self.slots[id as usize];
            let (first, pages) = span(slot.at, slot.len);
            let like = slot.file == head.file && slot.key.is_urgent() == head.key.is_urgent();
            (like && !slot.alone && !head.alone).then_some((first, first + u64::from(pages)))
        };
        let [mut first, mut last] = [id; 2];
        loop {
            let after = self.index.after(last);
            if after == NONE {
                break;
            }
            match joins(after) {
                Some((a, b)) if a <= to + gap && b.max(to) - from <= most => {
                    (last, to) = (after, b.max(to));
                }
                _ => break,
            }
        }
        loop {
            let before = self.index.before(first);
            if before == NONE {
                break;
            }
            match joins(before) {
                Some((a, b)) if b + gap >= from && b.max(to) - a <= most => {
                    (first, from, to) = (before, a, b.max(to));
                }
                _ => break,
            }
        }
        Group {
            first,
            last,
            from,
            pages: (to - from) as u32,
        }
    }

    /// Makes a load of a group, or of the request alone if there is no memory
    /// for more; false if there is not even for that.
    fn begin(&mut self, id: u32, mut group: Group, room: &mut impl Room) -> bool {
        let head = self.slots[id as usize];
        let urgent = head.key.is_urgent();
        let mut run = None;
        if group.first != group.last {
            run = room.take(group.pages, urgent, false);
        }
        if run.is_none() {
            let (from, pages) = span(head.at, head.len);
            group = Group {
                first: id,
                last: id,
                from,
                pages,
            };
            run = room.take(pages, urgent, self.waiter == id);
        }
        let Some(run) = run else {
            return false;
        };
        let mut requests = 0;
        let load = self.free_loads.pop().expect("one for each request");
        self.loads[load as usize] = Load {
            first: group.first,
            file: head.file,
            from: group.from,
            run,
            pages: group.pages,
            sent: 0,
            out: 0,
            good: u64::MAX,
            code: None,
        };
        let (mut before, mut at) = (NONE, group.first);
        loop {
            let after = self.index.after(at);
            let after = if at == group.last { NONE } else { after };
            self.index.take(at);
            if at != id {
                self.queue.take(at);
            }
            let slot = &mut self.slots[at as usize];
            slot.load = load;
            slot.next_to = [before, after];
            requests += 1;
            self.wait_no_more(at);
            if group.first != group.last {
                self.totals.joined += 1;
            }
            if after == NONE {
                break;
            }
            (before, at) = (at, after);
        }
        self.files[head.file as usize].users += 1;
        self.leave_file(head.file, requests);
        if group.pages > self.limits.most {
            self.halves.push(id);
        }
        true
    }

    /// The next piece of the load of `id`, the one of its requests that is
    /// still in the queue.
    fn send(&mut self, id: u32) -> Piece {
        let of = self.slots[id as usize].load;
        let urgent = self.slots[id as usize].key.is_urgent();
        let load = &mut self.loads[of as usize];
        let pages = (load.pages - load.sent).min(self.limits.most);
        let bytes = pages as usize * PAGE;
        let flight = self.free_flights.pop().expect("under the depth");
        let piece = Piece {
            id: flight,
            file: load.file,
            at: (load.from + u64::from(load.sent)) * PAGE as u64,
            len: bytes as u32,
            page: load.run + load.sent,
        };
        self.flights[flight as usize] = Flight {
            load: of,
            skip: u64::from(load.sent) * PAGE as u64,
            len: piece.len,
            urgent,
            late: false,
            since: self.read,
            began: self.now.unwrap_or(0),
            next_to: [NONE; 2],
        };
        load.sent += pages;
        load.out += 1;
        if load.sent == load.pages {
            self.send_no_more(of, id);
        }
        self.link(self.ends[1], flight);
        self.link(flight, NONE);
        self.flying[usize::from(urgent)] += bytes;
        self.totals.reads += 1;
        self.totals.bytes += bytes as u64;
        piece
    }

    /// The system has all it is to have of a load, whose request `id` leaves
    /// the queue.
    fn send_no_more(&mut self, load: u32, id: u32) {
        if self.queue.take(id)
            && let Some(at) = self.halves.iter().position(|half| *half == id)
        {
            self.halves.swap_remove(at);
        }
        let load = &mut self.loads[load as usize];
        load.sent = load.pages;
    }

    /// The system is done with a piece: `got` bytes of it are there, or its
    /// code says why none.
    pub(crate) fn end(&mut self, piece: u32, got: Result<u32, i32>, each: impl FnMut(Event)) {
        let Flight {
            load,
            skip,
            len,
            late,
            ..
        } = self.flights[piece as usize];
        self.free_flights.push(piece);
        if late {
            self.late -= 1;
        } else {
            self.count_no_more(piece);
        }
        self.read += u64::from(len);
        let of = &mut self.loads[load as usize];
        of.out -= 1;
        let (got, code) = match got {
            Ok(got) => (got.min(len), None),
            Err(code) => (0, Some(code)),
        };
        if got < len {
            let good = skip + u64::from(got);
            if good < of.good {
                (of.good, of.code) = (good, code);
            }
            // What follows would be of no use.
            if of.sent < of.pages {
                let first = of.first;
                self.send_no_more(load, first);
            }
        }
        self.close(load, each);
    }

    /// The outcomes of a load, if the system has given all of it back. An error
    /// may be of any of its pages: a request that has only some of them is read
    /// again, by itself.
    fn close(&mut self, id: u32, mut each: impl FnMut(Event)) {
        let load = self.loads[id as usize];
        if load.out > 0 || load.sent < load.pages {
            return;
        }
        let mut at = load.first;
        while at != NONE {
            let slot = self.slots[at as usize];
            let own = span(slot.at, slot.len) == (load.from, load.pages);
            if load.code.is_some() && !own && !self.last {
                self.slots[at as usize].alone = true;
                self.enter(at);
                at = slot.next_to[1];
                continue;
            }
            let skip = slot.at - load.from * PAGE as u64;
            let data = if skip + u64::from(slot.len) <= load.good {
                Ok(View {
                    at: load.run as usize * PAGE + skip as usize,
                    len: slot.len,
                })
            } else {
                self.totals.failed += 1;
                Err(load.code.map_or_else(
                    || Error::Short {
                        got: load.good.saturating_sub(skip) as u32,
                    },
                    Error::Os,
                ))
            };
            self.free(at);
            each(Event::Done(slot.tag, data));
            at = slot.next_to[1];
        }
        self.free_loads.push(id);
        self.leave_file(load.file, 1);
        each(Event::Free {
            first: load.run,
            pages: load.pages,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::{Rng, Seed};
    use std::collections::HashMap;

    const LIMITS: Limits = Limits {
        gap: 2,
        most: 64,
        depth: 32,
    };

    const LATER: Rank = Rank {
        urgent: false,
        order: 9,
    };

    const URGENT: Rank = Rank {
        urgent: true,
        order: 9,
    };

    /// A request of whole pages, with its first one as the tag.
    fn ask(page: u64, pages: u32, rank: Rank) -> Ask {
        Ask {
            file: 0,
            at: page * PAGE as u64,
            len: pages * PAGE as u32,
            rank,
            tag: page,
        }
    }

    /// Pages from anywhere, for who has no arena.
    impl<F: FnMut(u32, bool) -> Option<u32>> Room for F {
        fn take(&mut self, pages: u32, urgent: bool, _: bool) -> Option<u32> {
            self(pages, urgent)
        }
    }

    fn no_event(event: Event) {
        panic!("{event:?}");
    }

    /// The first page and how many, of each read there is until it stops.
    fn all(plan: &mut Plan, window: usize) -> (Vec<(u64, u32)>, Stop) {
        let mut memory = 0;
        let mut out = Vec::new();
        loop {
            let next = plan.next(window, |pages, _| {
                memory += pages;
                Some(memory - pages)
            });
            match next {
                Ok(piece) => out.push((piece.at / PAGE as u64, piece.len / PAGE as u32)),
                Err(stop) => return (out, stop),
            }
        }
    }

    fn plan(asks: &[Ask]) -> (Plan, Vec<Ticket>) {
        // With room for some more.
        let mut plan = Plan::new(asks.len() + 9, 1 << 20, LIMITS);
        for file in 0..2 {
            assert_eq!(plan.open(file), 1);
        }
        let tickets = asks.iter().map(|ask| plan.add(ask, no_event)).collect();
        (plan, tickets)
    }

    const WIDE: usize = usize::MAX / 2;

    /// Requirement: those with at most two pages between them are one read, also
    /// if they overlap, whichever was the first.
    #[test]
    fn neighbours_are_one_read() {
        for order in [[0, 1, 2, 3], [3, 2, 1, 0], [2, 0, 3, 1]] {
            let parts = [
                ask(10, 4, LATER),
                ask(16, 4, LATER),
                ask(18, 5, LATER),
                ask(26, 1, LATER),
            ];
            let (mut plan, _) = plan(&order.map(|i| parts[i]));
            let (mut reads, _) = all(&mut plan, WIDE);
            reads.sort_unstable();
            assert_eq!(reads, [(10, 13), (26, 1)]);
            assert_eq!(plan.totals().joined, 3);
        }
    }

    /// Requirement: only of one file, and only as urgent.
    #[test]
    fn only_likes_are_one_read() {
        let other = Ask {
            file: 1,
            ..ask(4, 4, LATER)
        };
        let (mut plan, _) = plan(&[
            ask(0, 4, LATER),
            other,
            ask(8, 4, URGENT),
            ask(12, 4, LATER),
        ]);
        assert_eq!(all(&mut plan, WIDE).0, [(8, 4), (0, 4), (4, 4), (12, 4)]);
    }

    /// Requirement: a read is not longer than the system likes: neighbours stop
    /// there, and one longer goes in pieces, in a row on the disk and in memory.
    #[test]
    fn a_read_is_not_too_long() {
        let asks: Vec<Ask> = (0..40).map(|i| ask(i * 4, 4, LATER)).collect();
        let (mut few, _) = plan(&asks);
        assert_eq!(all(&mut few, WIDE).0, [(0, 64), (64, 64), (128, 32)]);

        let (mut long, _) = plan(&[ask(7, 150, LATER)]);
        let pieces: Vec<Piece> =
            std::iter::from_fn(|| long.next(WIDE, |_, _| Some(100)).ok()).collect();
        let parts = pieces
            .iter()
            .map(|p| (p.at / PAGE as u64, p.len / PAGE as u32, p.page));
        assert_eq!(
            parts.collect::<Vec<_>>(),
            [(7, 64, 100), (71, 64, 164), (135, 22, 228)]
        );
        // One outcome, with the last.
        for piece in &pieces[..2] {
            long.end(piece.id, Ok(piece.len), no_event);
        }
        let mut events = Vec::new();
        long.end(pieces[2].id, Ok(pieces[2].len), |event| events.push(event));
        let view = View {
            at: 100 * PAGE,
            len: 150 * PAGE as u32,
        };
        let free = Event::Free {
            first: 100,
            pages: 150,
        };
        assert_eq!(events, [Event::Done(7, Ok(view)), free]);
    }

    /// Requirement: of a long read with a part that went wrong the rest is not
    /// read, and the outcome says what is good from its start.
    #[test]
    fn what_follows_an_error_is_not_read() {
        for (got, error) in [
            (Err(5), Error::Os(5)),
            (
                Ok(100),
                Error::Short {
                    got: 64 * PAGE as u32 + 100,
                },
            ),
        ] {
            let (mut plan, _) = plan(&[ask(0, 300, LATER)]);
            // Two in the window.
            let window = 128 * PAGE;
            let take = |_, _| Some(0);
            let pieces = [
                plan.next(window, take).unwrap(),
                plan.next(window, take).unwrap(),
            ];
            assert_eq!(plan.next(window, take), Err(Stop::Window));
            plan.end(pieces[1].id, got, no_event);
            assert_eq!(plan.next(window, take), Err(Stop::Idle));
            let mut events = Vec::new();
            plan.end(pieces[0].id, Ok(pieces[0].len), |event| events.push(event));
            let free = Event::Free {
                first: 0,
                pages: 300,
            };
            assert_eq!(events, [Event::Done(0, Err(error)), free]);
            assert!(plan.is_empty());
        }
    }

    /// Requirement: the urgent do not wait for what the others have on the disk,
    /// and what they have there is in the window of the others.
    #[test]
    fn the_urgent_go_past_the_others() {
        let far = |i: u64, rank| ask(i * 100, 16, rank);
        let later: Vec<Ask> = (0..10).map(|i| far(i, LATER)).collect();
        let (mut plan, _) = plan(&later);
        let window = 40 * PAGE;
        let (reads, stop) = all(&mut plan, window);
        assert_eq!((reads, stop), (vec![(0, 16), (100, 16)], Stop::Window));
        plan.add(&far(10, URGENT), no_event);
        plan.add(&far(11, URGENT), no_event);
        let (reads, stop) = all(&mut plan, window);
        assert_eq!((reads, stop), (vec![(1000, 16), (1100, 16)], Stop::Window));
        // One of the four ends: three are still too many. Then two, and one more
        // fits.
        for (piece, reads) in [(2, vec![]), (3, vec![]), (0, vec![(200, 16)])] {
            plan.end(piece, Ok(0), |_| ());
            assert_eq!(all(&mut plan, window).0, reads);
        }
    }

    /// Requirement: the urgent have as many bytes on the disk as the others may,
    /// and the rest of them wait in order; the others do not wait for that.
    #[test]
    fn the_urgent_have_a_window_too() {
        let far = |i: u64, order| {
            let urgent = true;
            ask(i * 100, 16, Rank { urgent, order })
        };
        let (mut plan, _) = plan(&(0..5).map(|i| far(i, 5)).collect::<Vec<_>>());
        let window = 40 * PAGE;
        let (reads, stop) = all(&mut plan, window);
        assert_eq!((reads, stop), (vec![(0, 16), (100, 16)], Stop::Window));
        plan.add(&far(10, 4), no_event);
        plan.end(0, Ok(0), |_| ());
        assert_eq!(all(&mut plan, window).0, [(1000, 16)]);
        // Then there is more for them.
        assert!(plan.next(48 * PAGE, |_, _| Some(0)).is_ok());
        // Two urgent ones wait. Of the others there is always one.
        plan.add(&ask(2000, 100, LATER), no_event);
        plan.add(&ask(3000, 3, LATER), no_event);
        assert_eq!(all(&mut plan, window), (vec![(2000, 64)], Stop::Window));
        plan.end(3, Ok(64 * PAGE as u32), no_event);
        assert_eq!(all(&mut plan, window), (vec![(2064, 36)], Stop::Window));
        assert_eq!(plan.next(window, |_, _| None), Err(Stop::Window));
        assert_eq!(plan.queued(), 3);
    }

    /// Requirement: memory is kept for the first of all alone: not for one that may go
    /// before it only because the window has no place for the first.
    #[test]
    fn memory_is_kept_for_the_first_of_all() {
        /// None is left, and who waits for some.
        #[derive(Default)]
        struct Full(Vec<Option<(u32, bool)>>);
        impl Room for &mut Full {
            fn take(&mut self, _: u32, _: bool, _: bool) -> Option<u32> {
                None
            }

            fn wait(&mut self, first: Option<(u32, bool)>) {
                self.0.push(first);
            }
        }
        let (mut plan, _) = plan(&[ask(0, 16, URGENT), ask(100, 16, URGENT), ask(200, 9, LATER)]);
        let window = 16 * PAGE;
        let first = plan.next(window, |_, _| Some(0)).unwrap();
        let mut full = Full::default();
        assert_eq!(plan.next(window, &mut full), Err(Stop::Window));
        assert_eq!(full.0, []);
        plan.end(first.id, Ok(first.len), |_| ());
        assert_eq!(plan.next(window, &mut full), Err(Stop::Memory));
        assert_eq!(full.0, [Some((16, true))]);
    }

    /// Requirement: a piece there while four windows of others were read is late:
    /// it leaves its place in the window, and ends as any other.
    #[test]
    fn what_never_ends_leaves_its_place() {
        for urgent in [false, true] {
            let rank = Rank { urgent, order: 0 };
            let asks: Vec<Ask> = (0..30).map(|i| ask(i * 100, 64, rank)).collect();
            let (mut plan, _) = plan(&asks);
            let window = 128 * PAGE;
            assert_eq!(all(&mut plan, window).0.len(), 2);
            // The first stays: the others are one at a time.
            for others in 1..=8 {
                assert_eq!((plan.late(), plan.flying()), (0, window), "{others}");
                plan.end(1, Ok(0), |_| ());
                let more = if others == 8 { 2 } else { 1 };
                assert_eq!(all(&mut plan, window).0.len(), more, "{others}");
            }
            assert_eq!((plan.late(), plan.flying(), plan.pieces()), (1, window, 3));
            let mut events = Vec::new();
            plan.end(0, Ok(64 * PAGE as u32), |event| events.push(event));
            assert_eq!(events.len(), 2);
            assert_eq!((plan.late(), plan.flying(), plan.pieces()), (0, window, 2));
        }
    }

    /// Requirement: an error of reads that went together is of none of them until
    /// each has been read by itself, and then only of those that have it again;
    /// but at the end, when nothing is asked for again.
    #[test]
    fn an_error_is_of_who_has_it_alone() {
        for last in [false, true] {
            let asks = [ask(0, 2, LATER), ask(2, 1, LATER), ask(3, 2, LATER)];
            let (mut plan, _) = plan(&asks);
            assert_eq!(all(&mut plan, WIDE).0, [(0, 5)]);
            if last {
                plan.clear(true, |_| ());
            }
            let mut events = Vec::new();
            plan.end(0, Err(7), |event| events.push(event));
            let free = Event::Free { first: 0, pages: 5 };
            let bad = |tag| Event::Done(tag, Err(Error::Os(7)));
            if last {
                assert_eq!(events, [bad(0), bad(2), bad(3), free]);
                continue;
            }
            assert_eq!(events, [free]);
            assert_eq!(all(&mut plan, WIDE).0, [(0, 2), (2, 1), (3, 2)]);
            events.clear();
            let there = (0..LIMITS.depth).filter(|id| !plan.free_flights.contains(id));
            for piece in there.collect::<Vec<_>>() {
                let len = plan.flights[piece as usize].len;
                let got = if len == PAGE as u32 { Err(7) } else { Ok(len) };
                plan.end(piece, got, |event| events.push(event));
            }
            let wrong = events
                .iter()
                .filter(|event| matches!(event, Event::Done(_, Err(_))));
            assert_eq!(wrong.collect::<Vec<_>>(), [&bad(2)]);
            assert_eq!((events.len(), plan.is_empty()), (6, true));
        }
    }

    /// Requirement: one whose span is all that was read has the error at once;
    /// what else was there does not.
    #[test]
    fn an_error_of_a_long_one_is_its_own() {
        let (mut plan, _) = plan(&[ask(0, 9, LATER), ask(4, 1, LATER)]);
        assert_eq!(all(&mut plan, WIDE).0, [(0, 9)]);
        let mut events = Vec::new();
        plan.end(0, Err(7), |event| events.push(event));
        assert_eq!(events[0], Event::Done(0, Err(Error::Os(7))));
        assert_eq!((events.len(), all(&mut plan, WIDE).0), (2, vec![(4, 1)]));
    }

    /// Requirement: a file is to be closed when nobody asks for it any more and
    /// the system has nothing of it; its number, given again, is of another.
    #[test]
    fn a_file_is_closed_after_its_reads() {
        let (mut plan, tickets) = plan(&[ask(0, 1, LATER), ask(1, 1, LATER), ask(9, 1, LATER)]);
        assert_eq!(all(&mut plan, WIDE).0, [(0, 2), (9, 1)]);
        assert!(plan.is_open(0, 1) && !plan.is_open(0, 2) && !plan.is_open(7, 1));
        plan.shut(1);
        assert_eq!((plan.gone(), plan.gone()), (Some(1), None));
        plan.shut(0);
        assert!(!plan.is_open(0, 1));
        // Cancelled or not, they are on the disk; one goes there again.
        tickets[1..]
            .iter()
            .for_each(|ticket| plan.cancel(*ticket, |_| ()));
        plan.end(0, Err(7), |_| ());
        plan.end(1, Ok(0), |_| ());
        assert_eq!(plan.gone(), None);
        assert_eq!(all(&mut plan, WIDE).0, [(0, 1)]);
        assert_eq!(plan.gone(), None);
        plan.end(1, Err(7), |_| ());
        assert_eq!((plan.gone(), plan.is_empty()), (Some(0), true));
        assert_eq!(plan.open(0), 2);
        assert!(plan.is_open(0, 2) && !plan.is_open(0, 1));
    }

    /// Requirement: a request without memory lets those of the shorter classes
    /// go, and no other; the first of all is the one that keeps a place, until it
    /// goes or is given up.
    #[test]
    fn only_the_shorter_pass() {
        struct Little(u32, Vec<Option<(u32, bool)>>);
        impl Room for &mut Little {
            fn take(&mut self, pages: u32, _: bool, waited: bool) -> Option<u32> {
                (pages <= self.0 || waited && self.0 == 0).then_some(0)
            }

            fn wait(&mut self, first: Option<(u32, bool)>) {
                self.1.push(first);
            }
        }
        let far = |i: u64, pages| ask(i * 100, pages, LATER);
        // The second is as long as the first, or nearly: it would never wait.
        let asks = [far(0, 60), far(1, 17), far(2, 20), far(3, 15), far(4, 3)];
        let (mut plan, tickets) = plan(&asks);
        let mut room = Little(17, Vec::new());
        let mut next = |plan: &mut Plan, pages| {
            room.0 = pages;
            let next = plan.next(WIDE, &mut room);
            (
                next.map(|piece| piece.at / PAGE as u64),
                std::mem::take(&mut room.1),
            )
        };
        let first = vec![Some((60, false))];
        assert_eq!(next(&mut plan, 17), (Ok(300), first));
        assert_eq!((next(&mut plan, 17), plan.wants()), ((Ok(400), vec![]), 60));
        assert_eq!(next(&mut plan, 17), (Err(Stop::Memory), vec![]));
        // Its place is ready.
        assert_eq!((next(&mut plan, 0), plan.wants()), ((Ok(0), vec![]), 0));
        let second = vec![None, Some((17, false))];
        assert_eq!(next(&mut plan, 2), (Err(Stop::Memory), second));
        plan.cancel(tickets[1], |_| ());
        assert_eq!(plan.wants(), 0);
        assert_eq!(next(&mut plan, 20), (Ok(200), vec![None]));
        assert_eq!(next(&mut plan, 17), (Err(Stop::Idle), vec![]));
        // One that comes before who waits has the place at once, if it is ready.
        let sixth = plan.add(&far(5, 60), no_event);
        let third = vec![Some((60, false))];
        assert_eq!(next(&mut plan, 2), (Err(Stop::Memory), third));
        // It has another rank, and waits as that does.
        for rank in [URGENT, LATER] {
            plan.rerank(sixth, rank);
            let again = vec![None, Some((60, rank.urgent))];
            assert_eq!(next(&mut plan, 2), (Err(Stop::Memory), again));
        }
        plan.add(&ask(600, 50, URGENT), no_event);
        let fourth = vec![Some((50, true))];
        assert_eq!(next(&mut plan, 0), (Ok(600), fourth));
        // And keeps it when it is the window that is full for it.
        plan.add(&ask(700, 40, URGENT), no_event);
        let fifth = vec![None, Some((40, true))];
        assert_eq!(next(&mut plan, 2), (Err(Stop::Memory), fifth));
        assert_eq!(plan.next(50 * PAGE, &mut room), Err(Stop::Window));
        assert_eq!(room.1, []);
        // What the first waits for is told, not what a shorter one does, too much
        // for the window with who is next to it.
        plan.add(&ask(800, 3, URGENT), no_event);
        plan.add(&ask(803, 40, URGENT), no_event);
        assert_eq!(plan.next(91 * PAGE, &mut room), Err(Stop::Memory));
    }

    /// Requirement: one read goes even with no window, or the queue would never
    /// move.
    #[test]
    fn one_read_always_goes() {
        let (mut plan, _) = plan(&[ask(0, 64, LATER), ask(100, 1, LATER)]);
        assert_eq!(all(&mut plan, 0), (vec![(0, 64)], Stop::Window));
    }

    /// Requirement: some of the depth is for the urgent alone.
    #[test]
    fn the_urgent_have_a_part_of_the_depth() {
        let later: Vec<Ask> = (0..40).map(|i| ask(i * 100, 1, LATER)).collect();
        let (mut plan, _) = plan(&later);
        let (reads, stop) = all(&mut plan, WIDE);
        assert_eq!((reads.len(), stop), (28, Stop::Depth));
        for i in 0..5 {
            plan.add(&ask(9000 + i * 100, 1, URGENT), no_event);
        }
        let (reads, stop) = all(&mut plan, WIDE);
        assert_eq!((reads.len(), stop), (4, Stop::Depth));
    }

    /// Requirement: with no memory for the neighbours it goes by itself; with
    /// none for any, what has begun goes on.
    #[test]
    fn without_memory_what_has_begun_goes_on() {
        let first = Rank {
            urgent: true,
            order: 0,
        };
        let (mut plan, _) = plan(&[ask(0, 150, LATER), ask(200, 2, first), ask(203, 9, first)]);
        let none = |_: u32, _: bool| None;
        assert_eq!(plan.next(WIDE, none), Err(Stop::Memory));
        // Room for the two pages, not for the twelve.
        let little = |pages: u32, _: bool| (pages <= 2).then_some(0);
        let piece = plan.next(WIDE, little).unwrap();
        assert_eq!((piece.at / PAGE as u64, piece.len), (200, 2 * PAGE as u32));
        assert_eq!(plan.totals().joined, 0);
        // The long one begins, then something goes before it, for which there
        // is no room.
        plan.clear(false, |_| ());
        plan.add(&ask(0, 150, LATER), no_event);
        assert_eq!(plan.next(WIDE, |_, _| Some(50)).unwrap().page, 50);
        plan.add(&ask(200, 2, first), no_event);
        plan.add(&ask(300, 2, LATER), no_event);
        assert_eq!(plan.next(WIDE, none).unwrap().page, 50 + 64);
        assert_eq!(plan.next(WIDE, none).unwrap().page, 50 + 128);
        assert_eq!(plan.next(WIDE, none), Err(Stop::Memory));
    }

    /// Requirement: the ticket of a read that has its outcome does nothing to the
    /// one that has its place in the queue.
    #[test]
    fn a_ticket_is_of_one_read() {
        let (mut plan, _) = plan(&[]);
        let old = plan.add(&ask(0, 1, LATER), no_event);
        plan.cancel(old, |_| ());
        let new = plan.add(&ask(100, 1, LATER), no_event);
        assert_eq!(new.slot, old.slot);
        plan.add(&ask(200, 1, LATER), no_event);
        plan.rerank(old, Rank { order: 99, ..LATER });
        plan.cancel(old, no_event);
        assert_eq!(all(&mut plan, WIDE).0, [(100, 1), (200, 1)]);
    }

    /// Requirement: of the reads cancelled while they wait none goes to the disk.
    #[test]
    fn what_is_cancelled_in_the_queue_is_never_read() {
        for seed in 0..if cfg!(miri) { 1 } else { 50 } {
            let _seed = Seed(seed);
            let mut rng = Rng::new(seed);
            // Far from each other: a read covers no page nobody asked for.
            let count = if cfg!(miri) { 200 } else { 4000 };
            let asks: Vec<Ask> = (0..count).map(|i| ask(i * 4, 1, LATER)).collect();
            let (mut plan, tickets) = plan(&asks);
            let part = seed % 3;
            let mut wanted: Vec<(u64, u32)> = Vec::new();
            let mut cancelled = 0;
            for (ask, ticket) in asks.iter().zip(tickets) {
                if part > 0 && rng.one_in(part) {
                    wanted.push((ask.tag, 1));
                } else {
                    plan.cancel(ticket, |event| {
                        assert_eq!(event, Event::Done(ask.tag, Err(Error::Cancelled)));
                        cancelled += 1;
                    });
                    // Again, it is nobody's.
                    plan.cancel(ticket, no_event);
                }
            }
            assert_eq!(cancelled + wanted.len(), asks.len());
            let mut reads = Vec::new();
            loop {
                let (some, stop) = all(&mut plan, WIDE);
                reads.extend(some);
                if stop == Stop::Idle {
                    break;
                }
                for id in 0..LIMITS.depth {
                    if !plan.free_flights.contains(&id) {
                        plan.end(id, Ok(0), |_| ());
                    }
                }
            }
            assert_eq!(reads, wanted);
        }
    }

    /// Requirement: whatever is asked, changed and cancelled, the first by rank
    /// goes first, alone or with its neighbours; only for want of memory does the
    /// first of the shorter ones and of those that have begun, and for want of
    /// window the first that is not urgent before one that is; and no more is on
    /// the disk than there may be.
    #[test]
    fn the_first_by_rank_goes_first() {
        for seed in 0..if cfg!(miri) { 2 } else { 3000 } {
            let _seed = Seed(seed);
            let mut rng = Rng::new(seed);
            let limits = Limits {
                gap: rng.below(3) as u32,
                most: 1 + rng.below(12) as u32,
                depth: 1 + rng.below(12) as u32,
            };
            let mut plan = Plan::new(60, 40, limits);
            plan.open(0);
            // The ones that have something to be sent, with their rank and when
            // they came.
            let mut model: HashMap<u32, (bool, u64, u64)> = HashMap::new();
            let mut tickets: Vec<Ticket> = Vec::new();
            let mut out: Vec<Piece> = Vec::new();
            for step in 0..300 {
                match rng.below(8) {
                    0..=2 if plan.free_slots.is_empty() => {}
                    0..=2 => {
                        let rank = Rank {
                            urgent: rng.one_in(4),
                            order: rng.below(4),
                        };
                        let ask = ask(rng.below(200), 1 + rng.below(30) as u32, rank);
                        let ticket = plan.add(&ask, no_event);
                        model.insert(ticket.slot, (!rank.urgent, rank.order, step));
                        tickets.push(ticket);
                    }
                    3 if !tickets.is_empty() => {
                        let ticket = tickets[rng.below(tickets.len() as u64) as usize];
                        let rank = Rank {
                            urgent: rng.one_in(4),
                            order: rng.below(4),
                        };
                        if plan.live(ticket).is_some() {
                            let entry = model.entry(ticket.slot);
                            entry.and_modify(|e| *e = (!rank.urgent, rank.order, e.2));
                        }
                        plan.rerank(ticket, rank);
                    }
                    4 if !tickets.is_empty() => {
                        let ticket = tickets[rng.below(tickets.len() as u64) as usize];
                        if plan.live(ticket).is_some() {
                            model.remove(&ticket.slot);
                        }
                        plan.cancel(ticket, |_| ());
                    }
                    5 if !out.is_empty() => {
                        let piece = out.swap_remove(rng.below(out.len() as u64) as usize);
                        let got = if rng.one_in(9) { 0 } else { piece.len };
                        plan.end(piece.id, Ok(got), |_| ());
                        // It ends the ones that had begun.
                        model.retain(|slot, _| plan.queue.key(*slot).is_some());
                    }
                    _ => {
                        let window = rng.below(40) as usize * PAGE;
                        let room = rng.below(40) as u32;
                        plan.leave_late(window);
                        let pages = |slot: u32| {
                            let slot = &plan.slots[slot as usize];
                            span(slot.at, slot.len).1
                        };
                        let load =
                            |slot: u32| plan.loads.get(plan.slots[slot as usize].load as usize);
                        let fits = |slot: u32| {
                            let left = match load(slot) {
                                Some(load) => load.pages - load.sent,
                                None => plan.gather(slot).pages,
                            };
                            let bytes = left.min(limits.most) as usize * PAGE;
                            plan.fits(bytes, !model[&slot].0, window)
                        };
                        // Who goes: for those before there is no memory, or they
                        // are urgent and there is no window.
                        let (mut under, mut quick) = (CLASSES, true);
                        let mut cause = None;
                        let leader = loop {
                            let some = model.iter().filter(|(slot, (later, ..))| {
                                let class = class(pages(**slot));
                                (quick || *later) && (class < under || load(**slot).is_some())
                            });
                            let first = some.min_by_key(|(_, rank)| **rank);
                            let Some((slot, (later, ..))) = first else {
                                break None;
                            };
                            if !fits(*slot) && !later {
                                quick = false;
                                cause = cause.or(Some(Stop::Window));
                            } else if fits(*slot) && load(*slot).is_none() && pages(*slot) > room {
                                cause = cause.or(Some(Stop::Memory));
                                under = class(pages(*slot));
                            } else {
                                break Some(*slot);
                            }
                        };
                        let begun = leader.is_some_and(|slot| load(slot).is_some());
                        let nobody = model.is_empty();
                        let pieces = plan.pieces();
                        let mut refused = false;
                        let next = plan.next(window, |pages, _| {
                            refused = pages > room;
                            (!refused).then_some(0)
                        });
                        let Ok(piece) = next else {
                            let stop = next.unwrap_err();
                            assert_eq!(stop == Stop::Idle, nobody);
                            // The window is full for who would go, or it is what
                            // the first waits for.
                            let cause = match leader {
                                Some(_) => Stop::Window,
                                None => cause.unwrap_or(Stop::Idle),
                            };
                            assert!(stop == Stop::Depth || stop == cause, "{stop:?}");
                            // Something is there whose end moves the others on.
                            if matches!(stop, Stop::Window | Stop::Depth) {
                                assert_ne!(pieces, 0);
                            }
                            continue;
                        };
                        let load = plan.flights[piece.id as usize].load;
                        let leader = leader.unwrap();
                        assert_eq!(plan.slots[leader as usize].load, load);
                        assert!(refused || begun || plan.loads[load as usize].sent <= limits.most);
                        let urgent = !model[&leader].0;
                        let bytes = piece.len as usize;
                        // With it, but for those that are late.
                        let own = plan.flying[usize::from(urgent)];
                        let there = if urgent { own } else { plan.flying() };
                        assert!(own == bytes || there <= window);
                        assert!(bytes <= limits.most as usize * PAGE);
                        assert!(pieces < limits.depth as usize);
                        // Those that went with it are as urgent as it is.
                        let mut at = plan.loads[load as usize].first;
                        while at != NONE {
                            if let Some((later, ..)) = model.get(&at) {
                                assert_eq!(!later, urgent);
                            }
                            at = plan.slots[at as usize].next_to[1];
                        }
                        model.retain(|slot, _| plan.queue.key(*slot).is_some());
                        out.push(piece);
                    }
                }
                assert_eq!(plan.queued(), model.len());
                let late = |piece: &&Piece| plan.flights[piece.id as usize].late;
                assert_eq!(plan.late(), out.iter().filter(late).count());
                let there = out.iter().filter(|piece| !late(piece));
                assert_eq!(plan.flying(), there.map(|piece| piece.len as usize).sum());
            }
        }
    }
}
