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

#![forbid(unsafe_code)]

use crate::error::Error;
use crate::heap::{Heap, Key};
use crate::index::{Index, NONE};

/// Reads start at a multiple of this and are as long as one, on the disk and
/// in memory.
pub(crate) const PAGE: usize = 4 << 10;

/// Bytes past any file there is, and within what `place` can say.
const END: u64 = 1 << 52;

/// Files a plan tells apart.
pub(crate) const FILES: u32 = 1 << 24;

/// One over the part of the depth, and of the arena, that only urgent reads
/// may take.
pub(crate) const RESERVE: u32 = 8;

/// Which reads go first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Rank {
    /// Goes before all that is not, does not wait for the window, and has
    /// memory kept for it.
    pub urgent: bool,
    /// The lower goes first; of equals, the one that came first.
    pub order: u64,
}

/// A read asked for, to change it or cancel it. One whose outcome is out does
/// nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Ticket {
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

/// Why there is no other read now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Stop {
    /// Nobody asked for more.
    Idle,
    /// The bytes on the disk are as many as they may be.
    Window,
    /// The pieces are.
    Depth,
    /// The arena has no room for the first in the queue.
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
    arrival: u64,
    len: u32,
    file: u32,
    /// The load it is in, once it has begun.
    load: u32,
    /// The requests next to it in the load.
    next_to: [u32; 2],
    /// Odd while the slot has a request; a ticket has the number of its own.
    turn: u32,
    urgent: bool,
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
    queue: Heap,
    /// Those of them that have not begun.
    index: Index,
    /// The others.
    halves: Vec<u32>,
    arrivals: u64,
    /// Bytes the system has.
    flying: usize,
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

impl Plan {
    /// For up to `requests` at a time, none of them of more than `longest`
    /// pages.
    pub(crate) fn new(requests: usize, longest: u32, limits: Limits) -> Self {
        let depth = limits.depth as usize;
        let slot = Slot {
            at: 0,
            tag: 0,
            arrival: 0,
            len: 0,
            file: 0,
            load: NONE,
            next_to: [NONE; 2],
            turn: 0,
            urgent: false,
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
            queue: Heap::new(requests),
            index: Index::new(requests),
            halves: Vec::with_capacity(requests),
            arrivals: 0,
            flying: 0,
            totals: Totals::default(),
        }
    }

    /// Requests that wait for the system, or for it to have all of them.
    pub(crate) fn queued(&self) -> usize {
        self.queue.len()
    }

    /// Pieces the system has.
    pub(crate) fn pieces(&self) -> usize {
        self.flights.len() - self.free_flights.len()
    }

    /// Their bytes.
    pub(crate) fn flying(&self) -> usize {
        self.flying
    }

    pub(crate) fn totals(&self) -> Totals {
        self.totals
    }

    /// Nothing waits and nothing is with the system.
    pub(crate) fn is_empty(&self) -> bool {
        self.queued() == 0 && self.pieces() == 0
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
        slot.arrival = self.arrivals;
        slot.len = ask.len;
        slot.file = ask.file;
        slot.load = NONE;
        slot.turn = slot.turn.wrapping_add(1);
        slot.urgent = ask.rank.urgent;
        let turn = slot.turn;
        self.index.put(id, place(ask.file, ask.at / PAGE as u64));
        self.queue
            .put(id, Key::new(ask.rank.urgent, ask.rank.order, self.arrivals));
        self.arrivals += 1;
        Ticket { slot: id, turn }
    }

    /// Another rank for a request, as far as the system does not have it yet.
    pub(crate) fn rerank(&mut self, ticket: Ticket, rank: Rank) {
        if let Some(id) = self.live(ticket)
            && self.queue.key(id).is_some()
        {
            let slot = &mut self.slots[id as usize];
            slot.urgent = rank.urgent;
            self.queue
                .change(id, Key::new(rank.urgent, rank.order, slot.arrival));
        }
    }

    /// Drops a request, whose outcome comes at once. What the system has of it
    /// keeps its pages until it ends.
    pub(crate) fn cancel(&mut self, ticket: Ticket, each: impl FnMut(Event)) {
        if let Some(id) = self.live(ticket) {
            self.drop_request(id, each);
        }
    }

    /// Drops every request the system does not have whole.
    pub(crate) fn clear(&mut self, mut each: impl FnMut(Event)) {
        while let Some((_, id)) = self.queue.first() {
            self.drop_request(id, &mut each);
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
    }

    /// The next read for the system, with no more than `window` bytes there
    /// unless it is urgent or alone. `take` gives pages of the arena in a row,
    /// if it has them, for an urgent read or for another.
    ///
    /// The order is strict: while the first in the queue has to wait, so do the
    /// others. Only for want of memory does what has begun go on before it,
    /// since it has its own, and will give it back.
    pub(crate) fn next(
        &mut self,
        window: usize,
        take: impl FnMut(u32, bool) -> Option<u32>,
    ) -> Result<Piece, Stop> {
        let (key, mut id) = self.queue.first().ok_or(Stop::Idle)?;
        let urgent = key.is_urgent();
        let depth = self.limits.depth;
        let depth = depth - if urgent { 0 } else { depth / RESERVE };
        if self.pieces() >= depth as usize {
            return Err(Stop::Depth);
        }
        if self.slots[id as usize].load == NONE {
            // Before looking for neighbours, which takes longer.
            if !urgent && !self.fits(PAGE, window) {
                return Err(Stop::Window);
            }
            let group = self.gather(id);
            let bytes = group.pages.min(self.limits.most) as usize * PAGE;
            if !urgent && !self.fits(bytes, window) {
                return Err(Stop::Window);
            }
            if !self.begin(id, group, take) {
                let halves = self.halves.iter().copied();
                id = halves
                    .min_by_key(|id| self.queue.key(*id))
                    .ok_or(Stop::Memory)?;
            }
        }
        self.send(id, window)
    }

    fn fits(&self, bytes: usize, window: usize) -> bool {
        self.flying == 0 || self.flying + bytes <= window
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
            (slot.file == head.file && slot.urgent == head.urgent)
                .then_some((first, first + u64::from(pages)))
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
    fn begin(
        &mut self,
        id: u32,
        mut group: Group,
        mut take: impl FnMut(u32, bool) -> Option<u32>,
    ) -> bool {
        let head = self.slots[id as usize];
        let mut run = take(group.pages, head.urgent);
        if run.is_none() && group.first != group.last {
            let (from, pages) = span(head.at, head.len);
            group = Group {
                first: id,
                last: id,
                from,
                pages,
            };
            run = take(pages, head.urgent);
        }
        let Some(run) = run else {
            return false;
        };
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
            if group.first != group.last {
                self.totals.joined += 1;
            }
            if after == NONE {
                break;
            }
            (before, at) = (at, after);
        }
        if group.pages > self.limits.most {
            self.halves.push(id);
        }
        true
    }

    /// The next piece of the load of `id`, the one of its requests that is
    /// still in the queue.
    fn send(&mut self, id: u32, window: usize) -> Result<Piece, Stop> {
        let of = self.slots[id as usize].load;
        let load = &self.loads[of as usize];
        let pages = (load.pages - load.sent).min(self.limits.most);
        let bytes = pages as usize * PAGE;
        if !self.slots[id as usize].urgent && !self.fits(bytes, window) {
            return Err(Stop::Window);
        }
        let load = &mut self.loads[of as usize];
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
        };
        load.sent += pages;
        load.out += 1;
        if load.sent == load.pages {
            self.send_no_more(of, id);
        }
        self.flying += bytes;
        self.totals.reads += 1;
        self.totals.bytes += bytes as u64;
        Ok(piece)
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
        let Flight { load, skip, len } = self.flights[piece as usize];
        self.free_flights.push(piece);
        self.flying -= len as usize;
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

    /// The outcomes of a load, if the system has given all of it back.
    fn close(&mut self, id: u32, mut each: impl FnMut(Event)) {
        let load = self.loads[id as usize];
        if load.out > 0 || load.sent < load.pages {
            return;
        }
        let mut at = load.first;
        while at != NONE {
            let slot = self.slots[at as usize];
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

    /// Requirement: the urgent do not wait for the window, and what they have on
    /// the disk is in it for the others.
    #[test]
    fn the_urgent_go_past_the_window() {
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
        for (piece, reads) in [(0, vec![]), (1, vec![]), (2, vec![(200, 16)])] {
            plan.end(piece_at(&plan, piece), Ok(0), |_| ());
            assert_eq!(all(&mut plan, window).0, reads);
        }
    }

    /// The number of the piece of the first that is still out, of those from
    /// `from` on.
    fn piece_at(plan: &Plan, from: u32) -> u32 {
        (from..).find(|id| !plan.free_flights.contains(id)).unwrap()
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
    /// none for it, what has begun goes on, and nothing else.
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
        let piece = plan
            .next(WIDE, |pages, _| (pages <= 2).then_some(0))
            .unwrap();
        assert_eq!((piece.at / PAGE as u64, piece.len), (200, 2 * PAGE as u32));
        assert_eq!(plan.totals().joined, 0);
        // The long one begins, then something goes before it, for which there
        // is no room.
        plan.clear(|_| ());
        plan.add(&ask(0, 150, LATER), no_event);
        assert_eq!(plan.next(WIDE, |_, _| Some(50)).unwrap().page, 50);
        plan.add(&ask(200, 2, first), no_event);
        plan.add(&ask(300, 2, LATER), no_event);
        assert_eq!(plan.next(WIDE, none).unwrap().page, 50 + 64);
        assert_eq!(plan.next(WIDE, none).unwrap().page, 50 + 128);
        assert_eq!(plan.next(WIDE, none), Err(Stop::Memory));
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
    /// goes first, alone or with its neighbours; only for want of memory does
    /// something that has begun; and no more is on the disk than there may be.
    #[test]
    fn the_first_by_rank_goes_first() {
        for seed in 0..if cfg!(miri) { 3 } else { 3000 } {
            let _seed = Seed(seed);
            let mut rng = Rng::new(seed);
            let limits = Limits {
                gap: rng.below(3) as u32,
                most: 1 + rng.below(12) as u32,
                depth: 1 + rng.below(12) as u32,
            };
            let mut plan = Plan::new(60, 40, limits);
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
                        // An error ends the ones that had begun.
                        model.retain(|slot, _| plan.queue.key(*slot).is_some());
                    }
                    _ => {
                        let window = rng.below(40) as usize * PAGE;
                        let room = rng.below(40) as u32;
                        let first = model.iter().min_by_key(|(_, rank)| **rank);
                        let first = first.map(|(slot, rank)| (*slot, *rank));
                        let begun =
                            first.is_some_and(|(slot, _)| plan.slots[slot as usize].load != NONE);
                        let half = plan.halves.iter().copied().min_by_key(|slot| model[slot]);
                        let (flying, pieces) = (plan.flying(), plan.pieces());
                        let mut refused = false;
                        let next = plan.next(window, |pages, urgent| {
                            assert_eq!(urgent, !first.unwrap().1.0);
                            refused = pages > room;
                            (!refused).then_some(0)
                        });
                        let Ok(piece) = next else {
                            let stop = next.unwrap_err();
                            assert_eq!(stop == Stop::Idle, first.is_none());
                            assert_eq!(stop == Stop::Memory, refused && half.is_none());
                            // Something is there whose end moves the others on.
                            if matches!(stop, Stop::Window | Stop::Depth) {
                                assert_ne!(pieces, 0);
                            }
                            continue;
                        };
                        let (slot, _) = first.unwrap();
                        let load = plan.flights[piece.id as usize].load;
                        let leader = if refused { half.unwrap() } else { slot };
                        assert_eq!(plan.slots[leader as usize].load, load);
                        assert!(refused || begun || plan.loads[load as usize].sent <= limits.most);
                        let urgent = !model[&leader].0;
                        let bytes = piece.len as usize;
                        assert!(urgent || flying == 0 || flying + bytes <= window);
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
                assert_eq!(plan.flying(), out.iter().map(|p| p.len as usize).sum());
            }
        }
    }
}
