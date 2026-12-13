//! When what is held and not used goes back to the system, and who does it.
//!
//! A step of decay comes once per period. Doing it all at once would stop the
//! thread it falls on for as long as the system takes, tens of milliseconds
//! for some hundred megabytes: a step is only begun then, and goes on a piece
//! at a time on the slow paths of every thread, with a pause between one
//! piece and the next.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{
    AtomicBool, AtomicU64, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};
use std::time::{Duration, Instant};

use crate::large::{self, LISTS, PIECE, Step};
use crate::lock::{STALL, Wait};
use crate::segment::POOLS;
use crate::slab;

/// How often the held blocks decay when nobody reports ticks, or the one
/// who did has stopped, unless [`set_decay`] says otherwise.
pub const DECAY: Duration = Duration::from_secs(10);

static DECAY_NS: AtomicU64 = AtomicU64::new(DECAY.as_nanos() as u64);

/// The time between two decays from now on; `Duration::MAX` stops them.
pub fn set_decay(every: Duration) {
    DECAY_NS.store(u64::try_from(every.as_nanos()).unwrap_or(u64::MAX), Relaxed);
}

/// Ticks of the caller's clock between two decays, once it reports them
/// with [`advance_ticks`]. A clock of work done, not of the machine's time:
/// a slower machine runs the same work in the same ticks, so what a burst
/// that recurs uses is kept the same everywhere.
pub const DECAY_TICKS: u64 = 1200;

static TICKS: AtomicU64 = AtomicU64::new(0);

/// The caller reports its ticks: the clock is not looked at while it does.
static TICKED: AtomicBool = AtomicBool::new(false);

/// A step is owed by the ticks: the next slow path begins it.
static DUE: AtomicBool = AtomicBool::new(false);

/// The caller's clock advanced `n` ticks (a step of a loop, a request: any
/// unit of work that recurs). From the first call the decay follows these
/// ticks instead of the machine's clock, a step every [`DECAY_TICKS`]; the
/// allocator's slow paths do the work, not this call.
pub fn advance_ticks(n: u64) {
    if n == 0 {
        return;
    }
    TICKED.store(true, Relaxed);
    let before = TICKS.fetch_add(n, Relaxed);
    // Written so that no count of ticks overflows.
    if n >= DECAY_TICKS - before % DECAY_TICKS {
        DUE.store(true, Relaxed);
    }
}

/// Periods of the clock ([`set_decay`]) with no tick reported, past which
/// the ticking caller is taken as stopped (paused or ended) and the
/// clock decays again: a short pause keeps what the caller will use when
/// it goes on, a stopped one does not keep what it no longer uses.
pub const STOPPED_PERIODS: u64 = 3;

fn clock_ns() -> u64 {
    static FIRST: OnceLock<Instant> = OnceLock::new();
    u64::try_from(FIRST.get_or_init(Instant::now).elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// Whether the caller reports ticks and is not stopped, as far as the slow
/// paths, which look at the clock, have seen its count change.
fn ticking() -> bool {
    static SEEN_TICKS: AtomicU64 = AtomicU64::new(0);
    static SEEN_NS: AtomicU64 = AtomicU64::new(0);
    if !TICKED.load(Relaxed) {
        return false;
    }
    let (ticks, now) = (TICKS.load(Relaxed), clock_ns());
    if SEEN_TICKS.swap(ticks, Relaxed) != ticks {
        SEEN_NS.store(now, Relaxed);
        return true;
    }
    now.saturating_sub(SEEN_NS.load(Relaxed))
        < DECAY_NS.load(Relaxed).saturating_mul(STOPPED_PERIODS)
}

/// Whether `every` has passed on `clock` since the time `last` records, which
/// it then records: one winner a period. `last` is read before the clock: a
/// time read first could be older than another thread's record, and the
/// difference would wrap round.
fn passed(last: &AtomicU64, every: u64, clock: impl FnOnce() -> u64) -> bool {
    let at = last.load(Acquire);
    let now = clock();
    // The ticks may wrap round (`advance_ticks` takes any count).
    now.wrapping_sub(at) >= every && last.compare_exchange(at, now, Release, Relaxed).is_ok()
}

/// The share of a period for which a block has to be unused to make room for
/// another, with the limit full (10 s: 100 ms; [`DECAY_TICKS`]: 12 ticks).
const ROOM_SHARE: u64 = 100;

/// How often, at most, the caches are asked for the credit they do not use.
/// By the clock, whatever the decay goes by: that credit is nobody's blocks.
const CREDIT_NS: u64 = 10_000_000;

/// Whether that time has passed since it last had.
pub(crate) fn credit_is_due() -> bool {
    static LAST_NS: AtomicU64 = AtomicU64::new(0);
    passed(&LAST_NS, CREDIT_NS, clock_ns)
}

/// Whether the time of [`ROOM_SHARE`] has passed since it last had. The time is the caller's
/// while it ticks, as for the decay: a paused caller keeps what it holds.
pub(crate) fn room_is_due() -> bool {
    static LAST_NS: AtomicU64 = AtomicU64::new(0);
    static LAST_TICKS: AtomicU64 = AtomicU64::new(0);
    if ticking() {
        passed(&LAST_TICKS, DECAY_TICKS / ROOM_SHARE, || {
            TICKS.load(Relaxed)
        })
    } else {
        passed(&LAST_NS, DECAY_NS.load(Relaxed) / ROOM_SHARE, clock_ns)
    }
}

/// Where the step that goes on has come, written by who has the [`Turn`]: the
/// next list of large blocks to look at, past them the next segment of the
/// slab, or [`OVER`]. Every slow path reads it.
static AT: AtomicUsize = AtomicUsize::new(OVER);

/// No step goes on.
const OVER: usize = usize::MAX;

fn going() -> bool {
    AT.load(Relaxed) != OVER
}

/// The bytes of large blocks condemned at a time, at most.
const LOOK: usize = 16 << 20;

/// The right to go on with the step, one thread's at a time. Not a lock: a
/// thread may be gone with it, so after [`STALL`] it is another's to take. If
/// the first was only slow the two do no harm: all they share has locks of
/// its own, and a list looked at twice only gives back more.
struct Turn(u64);

/// When it was taken, 0 while it is not.
static TAKEN: AtomicU64 = AtomicU64::new(0);

impl Turn {
    fn take() -> Option<Self> {
        let taken = TAKEN.load(Relaxed);
        let now = clock_ns().max(1);
        if taken != 0 && u128::from(now.saturating_sub(taken)) < STALL.as_nanos() {
            return None;
        }
        TAKEN
            .compare_exchange(taken, now, Acquire, Relaxed)
            .is_ok()
            // Not `then_some`: one made and dropped would give it back.
            .then(|| Self(now))
    }

    fn begin(&self) {
        slab::next_step();
        AT.store(0, Relaxed);
    }

    /// Goes on until the step is over or `most` bytes have gone back to the
    /// system.
    fn go_on(&self, most: &mut usize) {
        loop {
            large::release_condemned(most);
            if *most == 0 {
                return;
            }
            // Nothing is condemned: on to the next lists, until one has some.
            let mut look = LOOK;
            let mut at = AT.load(Relaxed);
            while at < LISTS && look == LOOK {
                if large::condemn(at, Step::Period, &mut look) {
                    at += 1;
                }
            }
            AT.store(at, Relaxed);
            if look == LOOK {
                break;
            }
        }
        let Some(segment) = AT.load(Relaxed).checked_sub(LISTS) else {
            return;
        };
        if going() {
            let from = (segment % POOLS.len(), segment / POOLS.len());
            let next = slab::purge(from, most, false);
            AT.store(
                next.map_or(OVER, |(pool, n)| LISTS + n * POOLS.len() + pool),
                Relaxed,
            );
        }
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        // Unless it is another's by now.
        let _ = TAKEN.compare_exchange(self.0, 0, Release, Relaxed);
    }
}

/// The pause between a piece and the next: pieces of about ten microseconds
/// take a fiftieth of a thread's time, and give back half a gigabyte a second.
const PAUSE_NS: u64 = 500_000;

/// A piece of the step that goes on, if the pause is over.
#[cold]
fn piece() {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    if clock_ns() < NEXT.load(Relaxed) {
        return;
    }
    let Some(turn) = Turn::take() else {
        return;
    };
    turn.go_on(&mut { PIECE });
    NEXT.store(clock_ns() + PAUSE_NS, Relaxed);
}

/// Slow paths of a thread between two looks at the clock.
const LOOK_EVERY: u32 = 64;

/// What each slow path of the allocator does for the decay: goes on with the
/// step begun, and now and then (true) looks whether one is due. The first of
/// a thread looks: there may be no thread that lasts.
#[inline]
pub(crate) fn turn() -> bool {
    thread_local! {
        static TURNS: Cell<u32> = const { Cell::new(LOOK_EVERY - 1) };
    }
    let turns = TURNS.with(|t| {
        t.set(t.get().wrapping_add(1));
        t.get()
    });
    let look = turns.is_multiple_of(LOOK_EVERY);
    if look {
        tick();
    } else if going() {
        piece();
    }
    look
}

/// Begins the step that is due, by the caller's ticks or else by the clock,
/// and goes on with the one begun. The allocator does so now and then on its
/// slow paths (takes and gives of large blocks, takes of small ones that find
/// no free block at hand).
pub fn tick() {
    static LAST_NS: AtomicU64 = AtomicU64::new(0);
    if crate::exit::exiting() {
        return;
    }
    let due = DUE.load(Relaxed) && DUE.swap(false, Relaxed)
        || !ticking() && passed(&LAST_NS, DECAY_NS.load(Relaxed), clock_ns);
    // One still going on is the step of this period too.
    if due
        && !going()
        && let Some(turn) = Turn::take()
    {
        turn.begin();
    }
    if going() {
        piece();
    }
}

/// One whole step of decay, now: of every class of large blocks, those nobody
/// took since the last step go back to the system (what a recurring burst
/// uses stays, what one event left goes), and so does the memory of the pages
/// of smaller blocks free since before the last step. The allocator does as
/// much by itself, a piece at a time, once per [`DECAY`], and if it is in the
/// middle of a step this call ends that one. It takes as long as the system
/// takes for what there is to give back.
pub fn decay() {
    if crate::exit::exiting() {
        return;
    }
    let mut wait = Wait::new();
    let turn = loop {
        if let Some(turn) = Turn::take() {
            break turn;
        }
        wait.pause();
    };
    // One that goes on is ended instead: what is left of it and then another
    // at once would take all that is free for unused.
    if !going() {
        turn.begin();
    }
    turn.go_on(&mut { usize::MAX });
}

/// The system has no memory: gives it all that is held and no block uses.
#[cold]
pub(crate) fn relieve() {
    large::release();
    slab::purge((0, 0), &mut { usize::MAX }, true);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Requirement: a thread that is gone in the middle of a step does not stop
    /// the decay for good.
    #[test]
    fn a_step_left_by_a_thread_that_is_gone_is_taken_on() {
        let left = loop {
            // Another test's thread may have it now.
            if let Some(turn) = Turn::take() {
                break turn;
            }
        };
        let taken = left.0;
        std::mem::forget(left);
        assert!(Turn::take().is_none(), "two at once");
        decay();
        assert_ne!(TAKEN.load(Relaxed), taken);
    }

    /// Requirement: with several threads, one step a period: a thread whose
    /// time is older than the last step's makes none.
    #[test]
    fn a_time_older_than_the_last_step_makes_no_step() {
        let last = AtomicU64::new(1000);
        // Another thread's step while this one reads the clock: its time is
        // later than the one this thread gets.
        let due = passed(&last, 10, || {
            last.store(2000, Relaxed);
            1500
        });
        assert!(!due, "a second step in the same period");
        assert_eq!(last.load(Relaxed), 2000, "the last step went back");
    }
}
