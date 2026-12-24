//! Whose the pages of the arena are.
//!
//! A page is free, or has holders: the read that fills it, then each block
//! with bytes in it. The last to let it go frees it. A part of the pages is
//! kept for urgent reads, which go there when the rest is full: so many blocks
//! nobody has collected yet do not stop them.
//!
//! A read may find no pages in a row though there are enough, and shorter ones
//! after it go on. Not to be passed for ever, once they have had some pages it
//! keeps a *place*: a run of pages nobody else gets any more, which it has when
//! all who are in it have gone. The place is the one with the fewest pages held
//! by the time of the choice, those held for long counting most, in a part of the
//! arena, if it is large. Who is in it may never go: when the others have had twice
//! as many pages as the arena and none of it was let go, it is chosen again, in the
//! next part. One that empties is not left: in another it would all begin again. An
//! urgent read has a place as soon as it waits: the others would have what is let go
//! before it. A read is no longer than half of the arena, so there is always some
//! for the others. If those that hold pages leave none of that either, the place is
//! what stops all: then it is given up for a while, each time for longer.

use std::ptr::NonNull;

use crate::locks::lock;
use crate::memory::Memory;
use crate::plan::{PAGE, RESERVE, Room, View};
use crate::runs::Runs;
use crate::sync::{Mutex, MutexGuard};

pub(crate) struct Store {
    memory: Memory,
    pages: Mutex<Pages>,
    /// Has the thread that reads look again: it may be waiting for memory.
    wake: Box<dyn Fn() + Send + Sync>,
}

pub(crate) struct Pages {
    /// For every read.
    main: Runs,
    /// For the urgent ones, after the others.
    spare: Runs,
    /// Of each page.
    holders: Vec<u32>,
    /// Of each page, what `taken` was when it was taken last.
    since: Vec<u64>,
    /// Pages taken so far.
    taken: u64,
    /// The fewest pages in a row somebody asked for in vain since the last
    /// [`look_again`](Self::look_again): for a read that is not urgent, and for
    /// one that is.
    wanted: [u32; 2],
    waiting: Option<Waiting>,
    /// The first of the pages among which the next place is chosen.
    look: u32,
    #[cfg(test)]
    guard: Option<crate::memory::Guard>,
}

/// The first read that waits for its pages.
#[derive(Clone, Copy)]
struct Waiting {
    count: u32,
    /// `taken`, when it began to wait, when its place was chosen or when some of it
    /// was let go last; after how many pages more there is another choice.
    from: u64,
    patience: u64,
    /// The first page of its place.
    place: Option<u32>,
    /// Pages of the place nobody holds: they are not in the runs.
    free: u32,
    /// How many times a place was given up.
    given_up: u32,
}

/// How many times the pages of the arena go to others, with none of the place let
/// go, before it is left for another. A block let go in any order is there for that
/// long once in seven times.
const PATIENCE: u64 = 2;

/// Nobody asked for so few pages.
const NOTHING: u32 = u32::MAX;

/// Pages among which a place is chosen, if four times those it wants are not more:
/// with all of them the choice would take a millisecond for each GiB of the arena.
pub(crate) const LOOK: u32 = 1 << 14;

impl Store {
    pub(crate) fn new(memory: Memory, wake: Box<dyn Fn() + Send + Sync>) -> Self {
        let pages = (memory.len() / PAGE) as u32;
        let spare = pages / RESERVE;
        Self {
            pages: Mutex::new(Pages {
                main: Runs::new(pages - spare),
                spare: Runs::new(spare),
                holders: vec![0; pages as usize],
                since: vec![0; pages as usize],
                taken: 0,
                wanted: [NOTHING; 2],
                waiting: None,
                look: 0,
                #[cfg(test)]
                guard: None,
            }),
            memory,
            wake,
        }
    }

    pub(crate) fn as_ptr(&self) -> NonNull<u8> {
        self.memory.as_ptr()
    }

    pub(crate) fn len(&self) -> usize {
        self.memory.len()
    }

    /// Pages of the longest read there may be: with one that waits for so many
    /// there is still room for the others.
    pub(crate) fn longest(&self) -> u32 {
        ((self.len() / PAGE) as u32 / 2).max(1)
    }

    pub(crate) fn pages(&self) -> MutexGuard<'_, Pages> {
        lock(&self.pages)
    }

    /// The bytes of a view.
    ///
    /// # Safety
    /// The caller holds its pages for as long as it has the bytes, and no read
    /// is filling them.
    pub(crate) unsafe fn bytes(&self, view: View) -> &[u8] {
        // SAFETY: inside the memory, which was zeroed when it was made; by the
        // caller, nobody writes there.
        unsafe {
            let at = self.as_ptr().as_ptr().add(view.at);
            std::slice::from_raw_parts(at, view.len as usize)
        }
    }

    /// A holder of a view lets it go, from any thread.
    pub(crate) fn let_go(&self, view: View) {
        let (first, count) = view.pages();
        let wanted = self.pages().let_go(first, count);
        if wanted {
            (self.wake)();
        }
    }
}

impl Room for &Store {
    fn take(&mut self, pages: u32, urgent: bool, waited: bool) -> Option<u32> {
        let mut all = self.pages();
        if waited {
            all.take_place(pages, urgent)
        } else {
            all.take(pages, urgent)
        }
    }

    fn wait(&mut self, first: Option<(u32, bool)>) {
        self.pages().wait(first);
    }
}

impl Pages {
    /// The first of `count` pages in a row, with one holder each.
    pub(crate) fn take(&mut self, count: u32, urgent: bool) -> Option<u32> {
        let mut first = self.main.take(count);
        if first.is_none() && urgent {
            first = self.spare.take(count).map(|at| at + self.main.len());
        }
        let Some(first) = first else {
            let wanted = &mut self.wanted[usize::from(urgent)];
            *wanted = count.min(*wanted);
            return None;
        };
        self.hand_out(first, count);
        if let Some(waiting) = self.waiting
            && self.taken - waiting.from >= waiting.patience
        {
            self.choose_place();
        }
        Some(first)
    }

    /// The same for the read that waits: in its place, or anywhere.
    pub(crate) fn take_place(&mut self, count: u32, urgent: bool) -> Option<u32> {
        if let Some(waiting) = self.waiting
            && let Some(place) = waiting.place
            && waiting.free == count
        {
            self.waiting = None;
            self.hand_out(place, count);
            return Some(place);
        }
        self.take(count, urgent)
    }

    fn hand_out(&mut self, first: u32, count: u32) {
        #[cfg(test)]
        self.shut(first, count, false);
        let pages = first as usize..(first + count) as usize;
        self.holders[pages.clone()].fill(1);
        self.since[pages].fill(self.taken);
        self.taken += u64::from(count);
    }

    /// What was asked for in vain so far is asked for again, or wanted no more.
    pub(crate) fn look_again(&mut self) {
        self.wanted = [NOTHING; 2];
    }

    /// The pages in a row the first read without wants, if there is one, and
    /// whether it is urgent. Another first does not wait from the start again, or
    /// none would ever be there for long enough.
    pub(crate) fn wait(&mut self, first: Option<(u32, bool)>) {
        let at_once = self.keeps_place() || first.is_some_and(|(_, urgent)| urgent);
        let count = first.map(|(count, _)| count);
        if self.waiting.map(|waiting| waiting.count) != count {
            self.leave_place();
            let new = Waiting {
                count: 0,
                from: self.taken,
                patience: self.first_patience(),
                place: None,
                free: 0,
                given_up: 0,
            };
            let waiting = self.waiting.unwrap_or(new);
            self.waiting = count.map(|count| Waiting { count, ..waiting });
        }
        if at_once && !self.keeps_place() {
            self.choose_place();
        }
    }

    /// Whether some pages are only for the read that waits.
    pub(crate) fn keeps_place(&self) -> bool {
        self.waiting.is_some_and(|waiting| waiting.place.is_some())
    }

    /// Gives up the place, and chooses another only after twice as many pages as
    /// before went to others.
    pub(crate) fn give_way(&mut self) {
        self.leave_place();
        let first = self.first_patience();
        if let Some(waiting) = &mut self.waiting {
            waiting.given_up = (waiting.given_up + 1).min(16);
            waiting.patience = first << waiting.given_up;
            waiting.from = self.taken;
        }
    }

    /// How many pages go to others before there is a place.
    fn first_patience(&self) -> u64 {
        self.holders.len() as u64 / u64::from(RESERVE)
    }

    /// Pages nobody holds from one on, up to another.
    fn unheld(&self, from: u32, to: u32) -> u32 {
        let holders = &self.holders[from as usize..to as usize];
        holders.iter().take_while(|holders| **holders == 0).count() as u32
    }

    /// Gives the free pages of the place back to all.
    fn leave_place(&mut self) {
        if let Some(waiting) = &mut self.waiting
            && let Some(mut at) = waiting.place.take()
        {
            waiting.free = 0;
            let to = at + waiting.count;
            while at < to {
                let free = self.unheld(at, to);
                if free > 0 {
                    self.main.give(at, free);
                }
                at += free + 1;
            }
        }
    }

    /// Keeps a place, or another, for the read that waits.
    fn choose_place(&mut self) {
        self.leave_place();
        let Some(waiting) = self.waiting else {
            return;
        };
        let count = waiting.count;
        // For each arena's worth of pages taken since it was, a page counts 256 times
        // more: one that is there after four is likely to stay.
        let arena = self.holders.len().ilog2();
        let weight = |page: u32| match self.holders[page as usize] {
            0 => 0,
            _ => 1u64 << (8 * ((self.taken - self.since[page as usize]) >> arena).min(4)),
        };
        let last = self.main.len() - count;
        let some = LOOK.max(count.saturating_mul(4)) - count;
        let start = self.look.min(last.saturating_sub(some));
        let end = last.min(start + some);
        let mut sum: u64 = (start..start + count).map(weight).sum();
        let mut best = (sum, start);
        for first in start + 1..=end {
            sum = sum + weight(first + count - 1) - weight(first - 1);
            best = best.min((sum, first));
        }
        self.look = if end == last { 0 } else { end + 1 };
        let place = best.1;
        let to = place + count;
        // A free run may begin before it.
        let before = self.holders[..place as usize].iter().rev();
        let before = before.take_while(|holders| **holders == 0).count() as u32;
        let (mut at, mut free) = (place, 0);
        while at < to {
            let some = self.unheld(at, to);
            if some > 0 {
                let run = if at == place { place - before } else { at };
                self.main.cut(run, at, some);
                free += some;
            }
            at += some + 1;
        }
        self.waiting = Some(Waiting {
            count,
            from: self.taken,
            patience: PATIENCE * self.holders.len() as u64,
            place: Some(place),
            free,
            ..waiting
        });
    }

    /// One more holder for the pages of a view.
    pub(crate) fn hold(&mut self, view: View) {
        let (first, count) = view.pages();
        for holders in &mut self.holders[first as usize..][..count as usize] {
            debug_assert_ne!(*holders, 0);
            *holders += 1;
        }
    }

    /// One holder less for some pages; true if what is free now is enough for
    /// one that was asked for in vain.
    pub(crate) fn let_go(&mut self, first: u32, count: u32) -> bool {
        let mut enough = false;
        let mut from = first;
        for page in first..first + count {
            let holders = &mut self.holders[page as usize];
            debug_assert_ne!(*holders, 0);
            *holders -= 1;
            if *holders > 0 {
                enough |= self.free(from, page);
                from = page + 1;
            }
        }
        enough |= self.free(from, first + count);
        if enough {
            // One wake is enough.
            self.look_again();
        }
        enough
    }

    /// Frees the pages from one to another, all of one part.
    fn free(&mut self, from: u32, to: u32) -> bool {
        if from == to {
            return false;
        }
        #[cfg(test)]
        self.shut(from, to - from, true);
        let main = self.main.len();
        let [any, urgent] = self.wanted;
        if from >= main {
            return self.spare.give(from - main, to - from) >= urgent;
        }
        let mut enough = false;
        let mut place = (to, to);
        if let Some(waiting) = &mut self.waiting
            && let Some(first) = waiting.place
        {
            place = (first, first + waiting.count);
            let inside = to.min(place.1).saturating_sub(from.max(first));
            waiting.free += inside;
            if inside > 0 {
                waiting.from = self.taken;
            }
            enough = inside > 0 && waiting.free == waiting.count;
        }
        for (from, to) in [(from, to.min(place.0)), (from.max(place.1), to)] {
            if from < to {
                enough |= self.main.give(from, to - from) >= any.min(urgent);
            }
        }
        enough
    }

    /// Pages nobody holds.
    pub(crate) fn unused(&self) -> u32 {
        let place = self.waiting.map_or(0, |waiting| waiting.free);
        self.main.free() + self.spare.free() + place
    }
}

/// In the tests of real reads what is free cannot be touched: not by a block
/// that is gone, nor by a read that starts there. One that had started already
/// goes on writing, for the system has the pages.
#[cfg(test)]
impl Store {
    pub(crate) fn guard(&self) {
        let mut pages = self.pages();
        let all = pages.unused();
        assert_eq!(all as usize * PAGE, self.len());
        pages.guard = Some(self.memory.guard());
        pages.shut(0, all, true);
    }
}

#[cfg(test)]
impl Pages {
    fn shut(&self, first: u32, count: u32, shut: bool) {
        if let Some(guard) = &self.guard {
            // SAFETY: free pages, before anybody has them or after; the memory
            // is there as long as the store, which these are of.
            unsafe { guard.shut(first, count, shut) };
        }
    }
}
