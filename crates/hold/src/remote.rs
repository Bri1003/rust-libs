//! The word by which a page of blocks is shared: who may touch it, and the
//! blocks given back by threads that do not own it.
//!
//! A page is in one of three states:
//!
//! - *owned*: a thread takes blocks from it. The others only push theirs on
//!   the word's list, which the owner takes whole.
//! - *full*: its owner found no block left in it and let it go. It is
//!   nobody's, and the word counts the blocks still out. The thread that
//!   gives back enough of them takes it on, in the same step.
//! - *listed*: nobody's, and to be found by whoever needs blocks of its
//!   class ([`Remote::take`]).
//!
//! Whoever gives back the last block of a page that is nobody's takes it on
//! too. So a page always has someone to look after it, nobody ever waits for
//! another thread, and a thread ended where it is leaves at most the page it
//! had in hand.

use crate::sync::{
    AtomicU64,
    Ordering::{AcqRel, Acquire, Relaxed, SeqCst},
};

/// The word: the state (2 bits), the first block of the list (16 bits: its
/// number from 1, 0 for none), a count (16 bits: of the blocks in the list
/// while owned, of those still out while not), and the times the page was let
/// go (30 bits), so that a word seen before is not taken for one of now.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Word(u64);

const OWNED: u64 = 0;
const FULL: u64 = 1;
const LISTED: u64 = 2;

impl Word {
    const TIMES: u64 = !0 << 34;

    fn state(self) -> u64 {
        self.0 & 3
    }

    fn first(self) -> u32 {
        (self.0 >> 2 & 0xFFFF) as u32
    }

    fn count(self) -> u32 {
        (self.0 >> 18 & 0xFFFF) as u32
    }

    fn with(self, state: u64, first: u32, count: u32) -> Self {
        Self(self.0 & Self::TIMES | u64::from(count) << 18 | u64::from(first) << 2 | state)
    }

    fn next_time(self) -> Self {
        Self(self.0.wrapping_add(1 << 34))
    }
}

/// What became of a block given back.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Given {
    /// It is in the page's list, for whoever has the page or takes it.
    Left,
    /// The page was nobody's and is the caller's now, with `live` blocks
    /// still out; the free ones are the list that starts at the block just
    /// given (and, if it was `listed`, those its last owner left).
    Taken { live: u32, listed: bool },
}

pub(crate) struct Remote(AtomicU64);

impl Remote {
    #[cfg(test)]
    pub(crate) fn new() -> Self {
        Self(AtomicU64::new(0))
    }

    /// Gives back block number `block`, which `link` links to the one it is
    /// told (0: none). A full page is taken on if `mine` (it was the
    /// caller's last), or with `enough` blocks out or fewer; both are looked
    /// at once the page is seen full, and hold for that time only.
    pub(crate) fn give(
        &self,
        block: u32,
        mine: impl Fn() -> bool,
        enough: impl Fn() -> u32,
        link: impl Fn(u32),
    ) -> Given {
        let mut w = Word(self.0.load(Acquire));
        loop {
            link(w.first());
            let (next, given) = if w.state() == OWNED {
                (w.with(OWNED, block, w.count() + 1), Given::Left)
            } else {
                let live = w.count() - 1;
                if live == 0 || w.state() == FULL && (mine() || live <= enough()) {
                    let listed = w.state() == LISTED;
                    (w.with(OWNED, 0, 0), Given::Taken { live, listed })
                } else {
                    (w.with(w.state(), block, live), Given::Left)
                }
            };
            match self.0.compare_exchange_weak(w.0, next.0, AcqRel, Acquire) {
                Ok(_) => return given,
                Err(now) => w = Word(now),
            }
        }
    }

    /// The owner takes the list: its first block and how many it has.
    pub(crate) fn collect(&self) -> Option<(u32, u32)> {
        let w = Word(self.0.load(Relaxed));
        if w.first() == 0 {
            return None;
        }
        // Only the owner changes the state and the times of an owned page.
        let w = Word(self.0.swap(w.with(OWNED, 0, 0).0, Acquire));
        Some((w.first(), w.count()))
    }

    /// The owner lets the page go, `live` blocks out: `listed` or full. False
    /// if a block came back in the meantime: it is still the caller's.
    pub(crate) fn let_go(&self, live: u32, listed: bool) -> bool {
        let w = Word(self.0.load(Relaxed));
        if w.first() != 0 {
            return false;
        }
        let state = if listed { LISTED } else { FULL };
        let next = w.next_time().with(state, 0, live);
        // `SeqCst`: see `mark`.
        self.0
            .compare_exchange(w.0, next.0, SeqCst, Relaxed)
            .is_ok()
    }

    /// Takes the page on if it is listed and `wanted` (looked at once it is
    /// seen listed): the first block of its list (0: none) and how many are
    /// still out.
    pub(crate) fn take(&self, wanted: impl Fn() -> bool) -> Option<(u32, u32)> {
        let mut w = Word(self.0.load(Acquire));
        while w.state() == LISTED && wanted() {
            let next = w.with(OWNED, 0, 0);
            match self.0.compare_exchange_weak(w.0, next.0, AcqRel, Acquire) {
                Ok(_) => return Some((w.first(), w.count())),
                Err(now) => w = Word(now),
            }
        }
        None
    }

    /// Whether the page is listed now.
    pub(crate) fn is_listed(&self) -> bool {
        Word(self.0.load(SeqCst)).state() == LISTED
    }

    /// The blocks out of a page that is nobody's; `None` of an owned one.
    pub(crate) fn live(&self) -> Option<u32> {
        let w = Word(self.0.load(Relaxed));
        (w.state() != OWNED).then(|| w.count())
    }
}

/// Sets `bit` of `sum`, which says that there may be something to find in a
/// place, after that something was put there. Written only when clear: every
/// thread reads this word.
///
/// Each side writes and then reads what the other writes ([`prune`]), all in
/// one order (`SeqCst`): either the mark is seen clear here and set again, or
/// the thing is seen there.
pub(crate) fn mark(sum: &AtomicU64, bit: u64) {
    if sum.load(SeqCst) & bit == 0 {
        sum.fetch_or(bit, SeqCst);
    }
}

/// Clears `bit` of `sum` after a look that found nothing in its place, unless
/// something is `still` to be found there.
pub(crate) fn prune(sum: &AtomicU64, bit: u64, still: impl Fn() -> bool) {
    sum.fetch_and(!bit, SeqCst);
    if still() {
        sum.fetch_or(bit, SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A full page of `n` blocks, let go.
    fn full(n: u32) -> Remote {
        let r = Remote::new();
        assert!(r.let_go(n, false));
        r
    }

    fn give(r: &Remote, block: u32, mine: bool, enough: u32) -> (Given, u32) {
        let link = std::cell::Cell::new(u32::MAX);
        let given = r.give(block, || mine, || enough, |next| link.set(next));
        (given, link.get())
    }

    /// Requirement: what comes back to an owned page waits for its owner, in
    /// a list, last in first out.
    #[test]
    fn an_owned_page_gathers_what_comes_back() {
        let r = Remote::new();
        assert_eq!(r.collect(), None);
        assert_eq!(give(&r, 5, true, 99), (Given::Left, 0));
        assert_eq!(give(&r, 9, true, 99), (Given::Left, 5));
        // Not let go over them.
        assert!(!r.let_go(3, false));
        assert_eq!(r.collect(), Some((9, 2)));
        assert_eq!(r.collect(), None);
    }

    /// Requirement: a full page is taken on by its last owner at the first
    /// block, by the others once enough are back, by anybody at the last.
    #[test]
    fn a_full_page_is_taken_on_when_it_is_worth_it() {
        let r = full(10);
        let taken = |live| Given::Taken {
            live,
            listed: false,
        };
        assert_eq!(give(&r, 1, false, 8), (Given::Left, 0));
        assert_eq!(r.live(), Some(9));
        assert_eq!(give(&r, 2, false, 8), (taken(8), 1));
        assert_eq!(r.live(), None);

        assert_eq!(give(&full(10), 1, true, 0), (taken(9), 0));
        assert_eq!(give(&full(1), 1, false, 0), (taken(0), 0));
    }

    /// Requirement: a listed page is taken once, by who wants it, with the
    /// blocks that came back to it; with the last one it is the giver's.
    #[test]
    fn a_listed_page_is_taken_once() {
        let r = Remote::new();
        assert!(r.let_go(3, true) && r.is_listed());
        assert_eq!(give(&r, 4, true, 99), (Given::Left, 0));
        assert_eq!(r.take(|| false), None);
        assert_eq!(r.take(|| true), Some((4, 2)));
        assert_eq!(r.take(|| true), None);

        assert!(r.let_go(1, true));
        let last = Given::Taken {
            live: 0,
            listed: true,
        };
        assert_eq!(give(&r, 7, false, 0), (last, 0));
    }

    /// Requirement: a mark stays while there is something to find.
    #[test]
    fn a_mark_goes_only_with_nothing_left() {
        let sum = AtomicU64::new(0);
        mark(&sum, 4);
        prune(&sum, 4, || true);
        assert_eq!(sum.load(Relaxed), 4);
        prune(&sum, 4, || false);
        assert_eq!(sum.load(Relaxed), 0);
    }
}
