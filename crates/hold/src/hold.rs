//! The allocator that holds the large blocks and makes the small ones in
//! pages of its own.
//!
//! The system allocator of Windows gives back the pages of a freed block
//! and makes them again, zeroed, at the next take: taking and filling
//! 192 KiB costs 31-37 µs every time, about 0.18 µs per KiB, against about
//! 2 µs with a block used again. Every burst of work that allocates its
//! scratch pays it. [`Hold`] keeps the freed
//! large blocks in the process, one free list per size class, and hands
//! them out again with their pages already made.
//!
//! - A block is *large* from [`MIN`] to [`MAX`] bytes with an alignment up
//!   to [`ALIGN`]; a block under a page with an alignment up to a page is
//!   small (below); the rest is the system's as it is.
//! - A large block is rounded up to its class: four classes per doubling,
//!   so at most a quarter of it is room it was not asked for, and a block
//!   that grows a little stays where it is.
//! - A freed large block goes first to its thread's cache (a list per
//!   class only that thread uses, as jemalloc's and mimalloc's), up to
//!   [`CACHE_SHARE`] of the limit; past it, or on a thread with no cache,
//!   to the shared lists, in 16 parts. A take looks in its cache, then in
//!   the parts, then in the other threads' caches, and only then asks the
//!   system. When a thread ends its cache goes to the parts.
//! - The large blocks held free are at most [`hold_limit`] bytes (a share
//!   of the machine's memory between a floor and a ceiling, unless
//!   [`set_hold_limit`] says otherwise). When a freed block does not fit,
//!   held blocks nobody took for a hundredth of the decay period make room
//!   for it, up to an eighth of the limit at a time (more for a block larger
//!   than that); with none, it goes back to the system.
//!   [`held`] says how many bytes the process holds this way, so an account
//!   of the process's memory still adds up, and [`release`] gives them all
//!   back. They also decay, once per period ([`DECAY`], or
//!   [`DECAY_TICKS`] of the caller's clock, see [`advance_ticks`]):
//!   a list, in a part or in a cache, gives back as many blocks as it never
//!   went below in that time (its low-water mark, as jemalloc's decay), so
//!   the blocks of a burst that recurs stay and those of a past event go.
//! - A *small* block comes from the pages of `slab`, a heap per thread
//!   with free lists per page and the blocks other threads free sent back
//!   to the page's owner, as mimalloc does. [`flush_thread`] gives up the
//!   calling thread's pages early (a thread does it anyway when it ends).
//!
//! Whether a block is large or small and its class come from its layout,
//! which the caller gives back at `dealloc` and `realloc`: no header, no
//! lookup.

use std::alloc::{GlobalAlloc, Layout, System};

use crate::bias::Biased;
use crate::lock::{Mutex, lock, try_lock};
use crate::slab;
use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{
    AtomicBool, AtomicI64, AtomicU32, AtomicU64, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release, SeqCst},
};
use std::time::{Duration, Instant};

/// The smallest large block: a page. The heap of Windows gives back the
/// pages of a free range from 4 KiB up even under the largest class of its
/// low-fragmentation heap (16 KiB), so blocks of 4-16 KiB pay the faults
/// too: in the burst this was measured on they were 60 takes of about 600,
/// and 400 KB of about 2.2 MB.
pub const MIN: usize = 4 << 10;

/// The largest large block: past it a block is rare enough that the system
/// can make its pages.
pub const MAX: usize = 256 << 20;

/// The largest alignment of a large block, and the alignment the system
/// is asked for every large block, so any block of a class serves any
/// request of the class.
pub const ALIGN: usize = 64;

/// The most bytes held free, on any machine.
pub const HOLD_LIMIT: u64 = 384 << 20;

/// The fewest bytes held free a machine is given.
pub const HOLD_FLOOR: u64 = 64 << 20;

/// The share of the machine's physical memory held free at most.
pub const HOLD_SHARE: u64 = 32;

/// 0 until set or first read: then the machine's.
static LIMIT: AtomicU64 = AtomicU64::new(0);

/// Bytes held free at most from now on (0: the machine's, see
/// [`hold_limit`]); the blocks already held stay until taken or released.
pub fn set_hold_limit(bytes: u64) {
    LIMIT.store(bytes, Relaxed);
}

/// Bytes held free at most: unless set, a `HOLD_SHARE`th of the machine's
/// physical memory, between [`HOLD_FLOOR`] and [`HOLD_LIMIT`] (12 GiB and
/// more: 384 MiB; 8 GiB: 256 MiB; 4 GiB: 128 MiB), so a smaller machine
/// holds less.
#[must_use]
pub fn hold_limit() -> u64 {
    let set = LIMIT.load(Relaxed);
    if set != 0 {
        return set;
    }
    let machine = crate::physical_bytes().map_or(HOLD_LIMIT, |p| {
        (p / HOLD_SHARE).clamp(HOLD_FLOOR, HOLD_LIMIT)
    });
    let _ = LIMIT.compare_exchange(0, machine, Relaxed, Relaxed);
    LIMIT.load(Relaxed)
}

/// The alignment of a small block of the plain classes; more aligned, up to
/// a page, it takes a class of a power of two.
const SMALL_ALIGN: usize = 16;

/// Classes per doubling.
const STEPS: usize = 4;

/// `log2` of the largest power of two under the smallest large block.
const LOW: u32 = MIN.trailing_zeros() - 1;

/// The classes: from `MIN` (in the doubling above 2^LOW) to `MAX`.
const CLASSES: usize = (MAX.trailing_zeros() - LOW) as usize * STEPS;

/// The free blocks of a class: the head of a list threaded through the
/// blocks themselves (the first word of a free block is the next one).
struct Free {
    head: usize,
    /// Blocks in the list.
    len: usize,
    /// By [`Step`]: the fewest blocks in the list since the last step of
    /// that kind, so that many nobody needed in the whole time.
    low: [usize; 2],
}

/// A step of decay of the large blocks, each kind with its low-water mark:
/// one that came just before another's does not make a block look unused.
#[derive(Clone, Copy)]
enum Step {
    /// Once per decay period.
    Period,
    /// The limit is full ([`make_room`]).
    Room,
}

impl Free {
    const EMPTY: Self = Self {
        head: 0,
        len: 0,
        low: [0; 2],
    };

    /// Puts `block`, its first `made` bytes made, at the front.
    ///
    /// # Safety
    /// `block` is a free large block, ours, at least `MIN` bytes and
    /// aligned to `ALIGN`: its first two words hold the next block and what
    /// is made of it.
    unsafe fn push(&mut self, block: *mut u8, made: usize) {
        // SAFETY: by the caller.
        unsafe {
            block.cast::<usize>().write(self.head);
            block.cast::<usize>().add(1).write(made);
        }
        self.head = block as usize;
        self.len += 1;
    }

    /// Takes out the blocks the list kept the whole time since the last
    /// step of this kind (its low-water mark), linked through their first
    /// word, and starts that mark again. Stops once their made bytes have
    /// used up `most`, and takes them off it.
    fn take_low(&mut self, step: Step, most: &mut usize) -> usize {
        let unused = self.low[step as usize];
        let (mut out, mut n) = (0, 0);
        while n < unused && *most > 0 {
            let block = self.head;
            *most = most.saturating_sub(made_of(block));
            n += 1;
            // SAFETY: as in `Free::pop`.
            self.head = unsafe { (block as *const usize).read() };
            // SAFETY: the block is out of the list and ours: its first word
            // links the blocks to give back (the second, what is made of
            // it, stays).
            unsafe { (block as *mut usize).write(out) };
            out = block;
        }
        self.len -= n;
        // The blocks gone were unused ones: the other kind's mark counts
        // them no more.
        self.low = self.low.map(|low| low.saturating_sub(n));
        self.low[step as usize] = self.len;
        out
    }

    /// Pops the first block, if any.
    fn pop(&mut self) -> Option<usize> {
        let block = self.head;
        if block == 0 {
            return None;
        }
        // SAFETY: a block in the list is free, ours and at least a word
        // long; its first word is the next block.
        self.head = unsafe { (block as *const usize).read() };
        self.len -= 1;
        self.low = self.low.map(|low| low.min(self.len));
        Some(block)
    }

    /// [`Free::pop`] on the list of `class` in part `k`, its lock held: the
    /// part is unmarked when its last block goes.
    fn pop_marked(&mut self, class: usize, k: usize) -> Option<usize> {
        let block = self.pop();
        if block.is_some() && self.len == 0 {
            HAS[class].fetch_and(!(1 << k), Relaxed);
        }
        block
    }
}

/// What is made of a free large block (its second word).
fn made_of(block: usize) -> usize {
    // SAFETY: a free large block's second word is what is made of it.
    unsafe { (block as *const usize).add(1).read() }
}

/// Gives a free block of `class`, out of its list, back to the system; the
/// bytes that were made of it.
fn forget(block: usize, class: usize) -> i64 {
    let made = made_of(block);
    // SAFETY: the block came from `fresh` for its class, and is out of the
    // lists: nobody uses it.
    unsafe { unmake(block as *mut u8, class) };
    made as i64
}

/// Bytes made of the blocks of a chain from [`Free::take_low`].
fn chain_made(mut out: usize) -> i64 {
    let mut made = 0;
    while out != 0 {
        made += made_of(out) as i64;
        // SAFETY: as in `Free::take_low`: its first word links the chain.
        out = unsafe { (out as *const usize).read() };
    }
    made
}

/// [`forget`] on every block of a chain from [`Free::take_low`].
fn forget_chain(mut out: usize, class: usize) -> i64 {
    let mut made = 0;
    while out != 0 {
        // SAFETY: as in `Free::take_low`: its first word links the chain.
        let next = unsafe { (out as *const usize).read() };
        made += forget(out, class);
        out = next;
    }
    made
}

/// Parts the lists are split in: a thread takes and gives in its own,
/// and goes to the others only when its part has no block of the class
/// (free list sharding, as tcmalloc and mimalloc do), so threads in a
/// burst do not queue on one lock.
const SHARDS: usize = 16;

/// A part: a list per class, and the bytes it holds. On its own cache
/// lines, so two threads in two parts do not share one.
#[repr(align(128))]
struct Shard {
    lists: [Mutex<Free>; CLASSES],
    /// Bytes made for the live large blocks past what they asked for.
    rounding: AtomicI64,
}

/// Bytes of the large blocks held free, every part: one counter, so a give
/// checks the limit with one read, not one per part. On a line of its own:
/// the parts write it, and the caches' gives read the counters near it.
static HELD: Padded = Padded(AtomicI64::new(0));

#[repr(align(64))]
struct Padded(AtomicI64);

impl std::ops::Deref for Padded {
    type Target = AtomicI64;
    fn deref(&self) -> &AtomicI64 {
        &self.0
    }
}

/// [`hold_limit`] as the signed count compares it.
fn limit_bytes() -> i64 {
    i64::try_from(hold_limit()).unwrap_or(i64::MAX)
}

/// Per class, the parts whose list has a block (bit `k` for part `k`),
/// changed under that list's lock as the list goes empty or not: a take
/// that finds its own part empty locks only the parts with a block, and
/// the decay only the lists with one. Read without the lock, it may be a
/// moment late: a take then misses a block, as it would a moment earlier.
static HAS: [AtomicU32; CLASSES] = [const { AtomicU32::new(0) }; CLASSES];

const _: () = assert!(SHARDS <= 32);

/// Marks the list of `class` in part `k`, its lock held, by whether it has
/// a block.
fn mark(class: usize, k: usize, free: &Free) {
    if free.len == 0 {
        HAS[class].fetch_and(!(1 << k), Relaxed);
    } else {
        HAS[class].fetch_or(1 << k, Relaxed);
    }
}

static SHARD: [Shard; SHARDS] = [const {
    Shard {
        lists: [const { Mutex::new(Free::EMPTY) }; CLASSES],
        rounding: AtomicI64::new(0),
    }
}; SHARDS];

static NEXT_SHARD: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// The calling thread's part (`usize::MAX` until its first large block).
    static SHARD_OF: Cell<usize> = const { Cell::new(usize::MAX) };
    /// Its takes and gives of large blocks since it last looked at the clock.
    static TURNS: Cell<u64> = const { Cell::new(0) };
}

/// The calling thread's part, given in turn at its first large block.
fn mine() -> usize {
    SHARD_OF
        .try_with(|s| {
            if s.get() == usize::MAX {
                s.set(NEXT_SHARD.fetch_add(1, Relaxed) % SHARDS);
            }
            s.get()
        })
        .unwrap_or(0)
}

/// Adds `bytes` to the rounding of the live large blocks.
fn note_large_rounding(bytes: i64) {
    // Only the thread that has the cache writes its count: no locked
    // instruction.
    if let Some(cache) = cache_had() {
        let count = &cache.rounding;
        count.store(count.load(Relaxed) + bytes, Relaxed);
    } else {
        SHARD[mine()].rounding.fetch_add(bytes, Relaxed);
    }
}

/// Ticks of the caller's clock between two decays, once it reports them
/// with [`advance_ticks`]. A clock of work done, not of the machine's time:
/// a slower machine runs the same work in the same ticks, so what a burst
/// that recurs uses is kept the same everywhere.
pub const DECAY_TICKS: u64 = 1200;

static TICKS: AtomicU64 = AtomicU64::new(0);

/// The caller reports its ticks: the clock is not looked at while it does.
static TICKED: AtomicBool = AtomicBool::new(false);

/// The count of ticks a slow path last saw change, and when, in ns of the
/// clock since the first look ([`clock_ns`]): the clock is read on the
/// allocator's slow paths, never in [`advance_ticks`].
static SEEN_TICKS: AtomicU64 = AtomicU64::new(0);
static SEEN_NS: AtomicU64 = AtomicU64::new(0);

/// Periods of the clock ([`set_decay`]) with no tick reported, past which
/// the ticking caller is taken as stopped (paused or ended) and the
/// clock decays again: a short pause keeps what the caller will use when
/// it goes on, a stopped one does not keep what it no longer uses.
pub const STOPPED_PERIODS: u64 = 3;

fn clock_ns() -> u64 {
    static FIRST: OnceLock<Instant> = OnceLock::new();
    u64::try_from(FIRST.get_or_init(Instant::now).elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// Whether the caller reports ticks and is not stopped: its count of
/// ticks changed within [`STOPPED_PERIODS`] periods of the clock, as the
/// slow paths see it.
fn ticking() -> bool {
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

/// A decay is owed: the next slow path of the allocator runs it, so
/// [`advance_ticks`] does not pay for it.
static DUE: AtomicBool = AtomicBool::new(false);

/// The caller's clock advanced `n` ticks (a step of a loop, a request: any
/// unit of work that recurs). From the first call the decay follows these
/// ticks instead of the machine's clock: every [`DECAY_TICKS`] a decay is
/// owed, run by the next slow path; if the last one is still owed a period
/// later (nothing allocated in the meantime), it runs here.
pub fn advance_ticks(n: u64) {
    if n == 0 {
        return;
    }
    TICKED.store(true, Relaxed);
    let before = TICKS.fetch_add(n, Relaxed);
    // Written so that no count of ticks overflows.
    if n >= DECAY_TICKS - before % DECAY_TICKS && DUE.swap(true, Relaxed) {
        DUE.store(false, Relaxed);
        decay();
    }
}

/// How often the held blocks decay when nobody reports ticks, or the one
/// who did has stopped, unless [`set_decay`] says otherwise: a block of a
/// class whose list never went below it in that time goes back to the
/// system.
pub const DECAY: Duration = Duration::from_secs(10);

static DECAY_NS: AtomicU64 = AtomicU64::new(DECAY.as_nanos() as u64);

/// The time between two decays from now on; `Duration::MAX` stops them.
pub fn set_decay(every: Duration) {
    DECAY_NS.store(u64::try_from(every.as_nanos()).unwrap_or(u64::MAX), Relaxed);
}

/// With the limit full, the held blocks nobody took for this share of a
/// decay period make room (10 s: 100 ms; [`DECAY_TICKS`]: 12 ticks).
const ROOM_SHARE: u64 = 100;

/// A step for room gives back this share of the limit, or the size of the
/// block it makes room for if that is more, and the last block it takes can
/// pass it: so two phases of a program that take turns do not empty each
/// other. The smallest classes go first, whatever their age.
const ROOM_BYTES_SHARE: usize = 8;

/// When a step was last made for room, in ns of [`clock_ns`] and in ticks.
static LAST_ROOM_NS: AtomicU64 = AtomicU64::new(0);
static LAST_ROOM_TICKS: AtomicU64 = AtomicU64::new(0);

/// Whether `every` has passed on `clock` since the step `last` records, which
/// it then records: one winner a period. `last` is read before the clock: a
/// time read first could be older than another thread's record, and the
/// difference would wrap round.
fn step_due(last: &AtomicU64, every: u64, clock: impl FnOnce() -> u64) -> bool {
    let at = last.load(Acquire);
    let now = clock();
    // The ticks may wrap round (`advance_ticks` takes any count).
    now.wrapping_sub(at) >= every && last.compare_exchange(at, now, Release, Relaxed).is_ok()
}

/// The limit turned a block away: a step of the large blocks' decay now, if
/// the last one made for room is old enough, so the blocks nobody took since
/// then go and those in use find their place. Else the limit would keep the
/// blocks of what is past and give back, to make anew at the next take, those
/// of what runs now. The time is the caller's while it ticks, as for the
/// decay: a paused caller keeps what it holds. Whether a step was made; none
/// with the clock's decay stopped ([`set_decay`]). No lock of hold may be
/// held.
#[cold]
fn make_room(block: usize, limit: i64) -> bool {
    let due = if ticking() {
        step_due(&LAST_ROOM_TICKS, DECAY_TICKS / ROOM_SHARE, || {
            TICKS.load(Relaxed)
        })
    } else {
        let every = DECAY_NS.load(Relaxed) / ROOM_SHARE;
        step_due(&LAST_ROOM_NS, every, clock_ns)
    };
    if !due {
        return false;
    }
    let share = usize::try_from(limit).unwrap_or(0) / ROOM_BYTES_SHARE;
    decay_large(Step::Room, share.max(block));
    true
}

/// Takes and gives of large blocks between two looks at the clock.
const LOOK_EVERY: u64 = 64;

static LAST_DECAY: Mutex<Option<Instant>> = Mutex::new(None);

/// One step of decay. In every class of large blocks, the blocks the list
/// kept for the whole time since the last step (its low-water mark) go
/// back to the system: what a recurring burst uses stays, what one event
/// left goes. In the pages of the small blocks, the memory of the pages
/// free since before the last step goes back, whoever owns them. The
/// allocator runs it by itself at most once per [`DECAY`] ([`tick`]); a
/// call does one step now.
pub fn decay() {
    if exiting() {
        return;
    }
    slab::decay();
    decay_large(Step::Period, usize::MAX);
}

/// The large blocks' part of [`decay`]: the parts' lists with a block, and
/// the threads' caches.
fn decay_large(step: Step, mut most: usize) {
    decay_parts(step, &mut most);
    decay_caches(step, &mut most);
}

/// The parts' lists with a block, by their low-water marks.
fn decay_parts(step: Step, most: &mut usize) {
    for (class, has) in HAS.iter().enumerate() {
        let mut parts = has.load(Relaxed);
        while parts != 0 && *most > 0 {
            let k = parts.trailing_zeros() as usize;
            parts &= parts - 1;
            decay_part(class, k, step, most);
        }
    }
}

/// The list of `class` in part `k`, by its low-water mark.
fn decay_part(class: usize, k: usize, step: Step, most: &mut usize) {
    let out = {
        let Some(mut free) = lock(&SHARD[k].lists[class]) else {
            return;
        };
        let out = free.take_low(step, most);
        mark(class, k, &free);
        out
    };
    HELD.fetch_sub(forget_chain(out, class), Relaxed);
}

/// The threads' caches, by the same rule: one lock each, skipped this time
/// if its thread holds it.
fn decay_caches(step: Step, most: &mut usize) {
    for (i, cache) in CACHE.iter().enumerate() {
        // A cache nobody has, or empty, has nothing to give; and nothing
        // more is asked once `most` is used up.
        if cache.bytes.load(Relaxed) == 0 || *most == 0 {
            continue;
        }
        if let Some(chains) = cache.decay(i, step, most) {
            for (class, chain) in chains.into_iter().enumerate() {
                forget_chain(chain, class);
            }
        }
    }
}

/// A decay if [`DECAY`] has passed, looked at once every `LOOK_EVERY`
/// takes and gives of large blocks.
fn maybe_decay() {
    let due = TURNS
        .try_with(|turns| {
            turns.set(turns.get() + 1);
            turns.get().is_multiple_of(LOOK_EVERY)
        })
        .unwrap_or(false);
    if due {
        tick();
    }
}

/// The owed decay, or, when nobody reports ticks or the one who did has
/// stopped ([`STOPPED_PERIODS`]), a decay if [`DECAY`] has passed since the
/// last. The allocator calls it on its slow paths (large takes and gives,
/// new pages of small blocks).
pub fn tick() {
    if DUE.load(Relaxed) && DUE.swap(false, Relaxed) {
        decay();
        return;
    }
    if ticking() {
        return;
    }
    let Some(mut last) = try_lock(&LAST_DECAY) else {
        return;
    };
    let now = Instant::now();
    let every = Duration::from_nanos(DECAY_NS.load(Relaxed));
    // The first look only starts the clock.
    match last.replace(now) {
        Some(at) if now.duration_since(at) >= every => {}
        Some(at) => {
            *last = Some(at);
            return;
        }
        None => return,
    }
    drop(last);
    decay();
}

/// The pages of the small blocks' walks for a free or orphaned page, those
/// that found nothing, and the segments looked at for a free one: a
/// diagnostic. A heap that grows walks while there is something to find
/// and then stops, and a walk looks only at the segments that had a free
/// page, so neither grows with the pages made or the heap.
#[must_use]
pub fn walks() -> (u64, u64, u64) {
    slab::walks()
}

/// Large takes the held blocks could not serve: the system made them.
static FRESH: AtomicU64 = AtomicU64::new(0);

/// What the allocator could not serve from what it holds so far: large
/// takes the system made, and pages of small blocks made (anew, or again
/// after a decay gave their memory back). A diagnostic: in a burst that
/// recurs, both should stay still.
#[must_use]
pub fn misses() -> (u64, u64) {
    (FRESH.load(Relaxed), slab::pages_made())
}

/// Bytes of the large blocks held free, as the limit counts them: the
/// parts exactly, the threads' caches in steps of [`STEP`].
fn held_bytes() -> i64 {
    HELD.load(SeqCst) + CACHED.load(SeqCst)
}

/// Bytes the allocator holds that no live block uses: the free large
/// blocks, and in the pages of the small ones the free blocks, the free
/// pages and the descriptors. Once a lock was given up on (a thread ended
/// where it was), the small ones' part may be off.
#[must_use]
pub fn held() -> u64 {
    // The small blocks' count takes a lock a dead thread may hold.
    held_large() + if exiting() { 0 } else { slab::held() }
}

/// Bytes of the large blocks held free: [`held`] without the pages of the
/// small ones.
#[must_use]
pub fn held_large() -> u64 {
    // A cache nobody has holds 0.
    let cached: i64 = CACHE.iter().map(|c| c.bytes.load(Relaxed)).sum();
    u64::try_from(HELD.load(Relaxed) + cached).unwrap_or(0)
}

/// Set by [`process_exiting`]; never cleared.
static EXITING: AtomicBool = AtomicBool::new(false);

/// Says that the process is ending and that other threads of it are about to
/// be ended where they are (`TerminateThread`). The call is not owed: no wait
/// of hold lasts for ever, so a lock left taken by an ended thread costs half a
/// second once. It avoids that and every call to the system heap: from this call on
/// hold waits for nothing, a free is ignored, a new block comes from new pages
/// of the system (small ones share them), and nothing is given back or
/// decayed. There is no way back. Call it before the first thread is ended,
/// from the thread that goes on.
pub fn process_exiting() {
    EXITING.store(true, Relaxed);
}

/// Whether [`process_exiting`] was called.
#[inline(always)]
pub(crate) fn exiting() -> bool {
    EXITING.load(Relaxed)
}

/// A block for a process that is ending, zeroed and never given back: on
/// Windows from pages of the system, so no lock of hold or of the process
/// heap is taken (elsewhere no thread is ended where it is).
#[cold]
#[inline(never)]
fn exit_block(layout: Layout) -> *mut u8 {
    #[cfg(windows)]
    // SAFETY: a non-zero size (the caller's layout).
    unsafe {
        os::leaked(layout.size(), layout.align())
    }
    #[cfg(not(windows))]
    // SAFETY: as above.
    unsafe {
        System.alloc_zeroed(layout)
    }
}

/// The calling thread gives up its pages of small blocks and its cache of
/// large ones now, instead of when it ends: what is free in them becomes
/// the other threads'. From then on its large blocks go by the parts.
pub fn flush_thread() {
    if exiting() {
        return;
    }
    slab::abandon();
    leave_cache();
}

/// Gives every held block back to the system.
pub fn release() {
    if exiting() {
        return;
    }
    for (k, shard) in SHARD.iter().enumerate() {
        for (class, list) in shard.lists.iter().enumerate() {
            while let Some(block) = pop_part(list, class, k) {
                HELD.fetch_sub(forget(block, class), Relaxed);
            }
        }
    }
    for (i, cache) in CACHE.iter().enumerate() {
        // A cache nobody has, or empty, has nothing to give.
        if cache.bytes.load(Relaxed) == 0 {
            continue;
        }
        // Out of the lists under the lock, back to the system after it.
        let Some(lists) = cache.drain(i) else {
            continue;
        };
        for (class, mut free) in lists.into_iter().enumerate() {
            while let Some(block) = free.pop() {
                forget(block, class);
            }
        }
    }
}

/// The class of a block: where its free blocks wait.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    /// In a page of `slab`.
    Small(usize),
    /// In the shared lists.
    Large(usize),
}

impl Class {
    /// The class of a block of `layout`, `None` if it is the system's.
    #[inline(always)]
    fn of(layout: Layout) -> Option<Self> {
        let size = layout.size();
        if size < MIN && layout.align() <= SMALL_ALIGN {
            Some(Self::Small(slab::class_of(size)))
        } else if size < MIN && layout.align() <= MIN {
            Some(Self::Small(slab::aligned_class(size, layout.align())))
        } else {
            class(layout).map(Self::Large)
        }
    }

    /// A block of the class for `size` bytes, its first `size` bytes zeroed
    /// if `zeroed`; null if the system has no memory. A large block made
    /// fresh comes zeroed from the system: only a block taken again is
    /// zeroed here, so the pages of a fresh one stay untouched.
    #[inline(always)]
    fn take(self, size: usize, zeroed: bool) -> *mut u8 {
        match self {
            Self::Small(c) => {
                let block = slab::alloc_for(c, slab::class_size(c) as i64 - size as i64);
                if zeroed && !block.is_null() {
                    // SAFETY: the block has at least `size` bytes.
                    unsafe { block.write_bytes(0, size) };
                }
                block
            }
            Self::Large(c) => take_large(c, size, zeroed),
        }
    }

    /// # Safety
    /// `block` came from `take` of this class for `size` bytes and nothing
    /// uses it any more.
    #[inline(always)]
    unsafe fn give(self, block: *mut u8, size: usize) {
        match self {
            Self::Small(c) => {
                // SAFETY: by the caller.
                unsafe { slab::free_for(block, slab::class_size(c) as i64 - size as i64) }
            }
            // SAFETY: by the caller.
            Self::Large(c) => unsafe { give_large(block, c, size) },
        }
    }
}

/// [`Class::take`] of a large block, out of line so that the small ones pay
/// nothing for it.
#[inline(never)]
fn take_large(c: usize, size: usize, zeroed: bool) -> *mut u8 {
    let block = match take(c, size) {
        Some(block) => {
            if zeroed {
                // SAFETY: the block is good for `size` bytes.
                unsafe { block.write_bytes(0, size) };
            }
            block
        }
        None => {
            FRESH.fetch_add(1, Relaxed);
            // SAFETY: a class has a non-zero size, `size` fits it.
            unsafe { fresh(c, size, zeroed) }
        }
    };
    if !block.is_null() {
        note_large_rounding((made_for(c, size) - size) as i64);
    }
    block
}

/// [`Class::give`] of a large block, out of line as [`take_large`].
///
/// # Safety
/// As [`Class::give`].
#[inline(never)]
unsafe fn give_large(block: *mut u8, c: usize, size: usize) {
    note_large_rounding(-((made_for(c, size) - size) as i64));
    // SAFETY: by the caller.
    unsafe { give(block, c) }
}

/// Bytes made for the live blocks past what they asked for: the rounding
/// to their classes (on Windows, a large block from 256 KiB has only the
/// pages it asked for made). Part of the process's private memory, not
/// in [`held`]; the small blocks' part lags by up to 64 KiB per thread.
#[must_use]
pub fn rounding() -> u64 {
    let shards = SHARD.iter().map(|s| s.rounding.load(Relaxed));
    let caches = CACHE.iter().map(|c| c.rounding.load(Relaxed));
    let large: i64 = shards.chain(caches).sum();
    u64::try_from(large + slab::rounding()).unwrap_or(0)
}

/// The size of a page of the system.
const OS_PAGE: usize = 4 << 10;

/// From this class size up, on Windows, a large block is address space
/// reserved for its class with only the pages its size asks for made:
/// the rounding to the class costs no memory, only addresses.
const RESERVED_FROM: usize = 256 << 10;

/// Whether the blocks of `class` are reserved and made to their size.
const fn reserved(class: usize) -> bool {
    cfg!(windows) && class_size(class) >= RESERVED_FROM
}

/// Bytes made for a block of `class` holding `size` bytes.
const fn made_for(class: usize, size: usize) -> usize {
    if reserved(class) {
        size.next_multiple_of(OS_PAGE)
    } else {
        class_size(class)
    }
}

/// Where a reserved block of `class` keeps how many of its bytes are made:
/// a page of its reservation past the class's size.
const fn mark_at(class: usize) -> usize {
    class_size(class).next_multiple_of(OS_PAGE)
}

/// The count of the made bytes of a reserved block.
///
/// # Safety
/// `block` came from `fresh` for `class`, a reserved one.
unsafe fn watermark(block: *mut u8, class: usize) -> *mut usize {
    // SAFETY: by the caller, inside the reservation.
    unsafe { block.add(mark_at(class)).cast() }
}

/// Bytes made of `block`, free or live, of `class`.
///
/// # Safety
/// `block` came from `fresh` for `class`.
unsafe fn made_now(block: *mut u8, class: usize) -> usize {
    if reserved(class) {
        // SAFETY: by the caller.
        unsafe { watermark(block, class).read() }
    } else {
        class_size(class)
    }
}

/// A new block of `class` for `size` bytes, zeroed if `zeroed` (reserved
/// memory always is), null if the system has none.
///
/// # Safety
/// `size` is at most the class's size.
unsafe fn fresh(class: usize, size: usize, zeroed: bool) -> *mut u8 {
    if reserved(class) {
        let made = made_for(class, size);
        // SAFETY: the pages of the block and of its watermark are in the
        // reservation; the watermark is written once its page is made.
        unsafe {
            let at = os::reserve(mark_at(class) + OS_PAGE, made, mark_at(class));
            if !at.is_null() {
                watermark(at, class).write(made);
            }
            at
        }
    } else if zeroed {
        // SAFETY: a class has a non-zero size.
        unsafe { System.alloc_zeroed(class_layout(class_size(class))) }
    } else {
        // SAFETY: a class has a non-zero size.
        unsafe { System.alloc(class_layout(class_size(class))) }
    }
}

/// Makes `block` of `class` good for `size` bytes; false if the system has no
/// memory.
///
/// # Safety
/// `block` came from `fresh` for `class`, nobody else uses it, and `size` is at most the class's size.
unsafe fn grow(block: *mut u8, class: usize, made: usize, size: usize) -> bool {
    let need = made_for(class, size);
    // A class that is not reserved is made whole.
    if need <= made {
        return true;
    }
    // SAFETY: by the caller; the range is inside the reservation. The pages
    // made stay made, up to the class's size at most.
    unsafe {
        if !os::make(block, need) {
            return false;
        }
        watermark(block, class).write(need);
    }
    true
}

/// Gives `block` of `class` back to the system.
///
/// # Safety
/// `block` came from `fresh` for `class` and nothing uses it any more.
unsafe fn unmake(block: *mut u8, class: usize) {
    if reserved(class) {
        // SAFETY: by the caller.
        unsafe { os::release(block) };
    } else {
        // SAFETY: by the caller.
        unsafe { System.dealloc(block, class_layout(class_size(class))) };
    }
}

/// Reserved memory for the large blocks (Windows).
mod os {
    /// What the system aligns the pages of a new reservation to.
    #[cfg(windows)]
    const GRANULARITY: usize = 64 << 10;

    /// `size` zeroed bytes aligned to `align`, never given back: small ones
    /// one after the other in shared pages, with a compare-and-swap, the
    /// others in pages of their own; null with no memory.
    #[cfg(windows)]
    pub(super) unsafe fn leaked(size: usize, align: usize) -> *mut u8 {
        use std::sync::atomic::AtomicUsize;
        use std::sync::atomic::Ordering::{Acquire, Release};
        // The first free byte; at a multiple of `GRANULARITY` there are no
        // pages left (as at the start).
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        if size.saturating_add(align) <= GRANULARITY / 4 {
            let mut at = NEXT.load(Acquire);
            loop {
                let end = at.next_multiple_of(GRANULARITY);
                let block = at.next_multiple_of(align);
                if at != end && block + size <= end {
                    match NEXT.compare_exchange(at, block + size, Release, Acquire) {
                        Ok(_) => return block as *mut u8,
                        Err(now) => at = now,
                    }
                    continue;
                }
                // SAFETY: a non-zero size.
                let new = unsafe { pages(GRANULARITY) };
                if new.is_null() {
                    return new;
                }
                match NEXT.compare_exchange(at, new as usize + size, Release, Acquire) {
                    Ok(_) => return new,
                    Err(now) => {
                        // SAFETY: just made, and nobody's.
                        unsafe { release(new) };
                        at = now;
                    }
                }
            }
        }
        // Past the system's alignment, room to align inside.
        let extra = if align > GRANULARITY { align } else { 0 };
        // SAFETY: a non-zero size; the offset stays within `extra`.
        unsafe {
            let base = pages(size.saturating_add(extra));
            if base.is_null() {
                return base;
            }
            base.add(base.align_offset(align))
        }
    }

    /// New pages for `bytes`, made and zeroed; null with no memory.
    #[cfg(windows)]
    unsafe fn pages(bytes: usize) -> *mut u8 {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        };
        let kind = MEM_RESERVE | MEM_COMMIT;
        // SAFETY: fresh address space, nothing of the process is touched.
        unsafe { VirtualAlloc(std::ptr::null(), bytes, kind, PAGE_READWRITE).cast() }
    }

    #[cfg(windows)]
    pub(super) unsafe fn reserve(bytes: usize, made: usize, mark: usize) -> *mut u8 {
        use windows_sys::Win32::System::Memory::{
            MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // SAFETY: fresh address space; its first `made` bytes are made below.
        unsafe {
            let at =
                VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE, PAGE_READWRITE).cast::<u8>();
            if at.is_null() {
                return at;
            }
            // The block's first pages, and the one of its watermark.
            if !make(at, made) || !make(at.add(mark), super::OS_PAGE) {
                VirtualFree(at.cast(), 0, MEM_RELEASE);
                return std::ptr::null_mut();
            }
            at
        }
    }

    #[cfg(windows)]
    pub(super) unsafe fn make(at: *mut u8, bytes: usize) -> bool {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, PAGE_READWRITE, VirtualAlloc};
        // SAFETY: by the caller, `at .. at + bytes` is inside a reservation;
        // making pages already made changes nothing.
        !unsafe { VirtualAlloc(at.cast(), bytes, MEM_COMMIT, PAGE_READWRITE) }.is_null()
    }

    #[cfg(windows)]
    pub(super) unsafe fn release(at: *mut u8) {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        // SAFETY: by the caller, `at` is a reservation of `reserve`.
        unsafe { VirtualFree(at.cast(), 0, MEM_RELEASE) };
    }

    // Elsewhere no class is reserved: never called.
    #[cfg(not(windows))]
    pub(super) unsafe fn reserve(_bytes: usize, _made: usize, _mark: usize) -> *mut u8 {
        std::ptr::null_mut()
    }

    #[cfg(not(windows))]
    pub(super) unsafe fn make(_at: *mut u8, _bytes: usize) -> bool {
        false
    }

    #[cfg(not(windows))]
    pub(super) unsafe fn release(_at: *mut u8) {}
}

/// The class of a block of `layout`, `None` if it is not large.
fn class(layout: Layout) -> Option<usize> {
    let size = layout.size();
    if !(MIN..=MAX).contains(&size) || layout.align() > ALIGN {
        return None;
    }
    // The class's base holds the size less the slack.
    let base = size - SLACK;
    // 2^k <= base - 1 < 2^(k+1): the doubling of the base.
    let k = usize::BITS - 1 - (base - 1).leading_zeros();
    let step = 1usize << (k - 2);
    // `base.div_ceil(step)` is 5..=8 in the doubling.
    let index = (k - LOW) as usize * STEPS + base.div_ceil(step) - (STEPS + 1);
    Some(index)
}

/// Bytes past the step of every class: a buffer of a power of two with a
/// few bytes after it (the trailer of an allocator that wraps this one)
/// stays in the class of the power of two, instead of the next one, a
/// quarter larger (`Vec` grows by doubling). One alignment, so the blocks stay aligned.
const SLACK: usize = ALIGN;

/// The size of the blocks of `class`.
const fn class_size(class: usize) -> usize {
    // The doubling and the step in it (`class` = doubling·STEPS + step - 1).
    let k = LOW + (class / STEPS) as u32;
    let step = 1usize << (k - 2);
    (class % STEPS + STEPS + 1) * step + SLACK
}

fn class_layout(size: usize) -> Layout {
    // `size` is at most `MAX`, `ALIGN` is a power of two.
    Layout::from_size_align(size, ALIGN).expect("a class is a valid layout")
}

/// A free block of `class` made good for `size` bytes, if one is held: from
/// the calling thread's cache, else from its part and the others in turn,
/// else from the other threads' caches.
fn take(class: usize, size: usize) -> Option<*mut u8> {
    maybe_decay();
    let own = my_cache();
    if own.is_none() && SLOT.try_with(Cell::get) == Ok(REFUSED) {
        UNCACHED_TAKES.fetch_add(1, Relaxed);
    }
    let block = own
        .and_then(|(i, cache)| {
            // SAFETY: the calling thread's cache; the list only is touched.
            unsafe { cache.lists.own(|lists| cache.pop(i, class, lists, true)) }.flatten()
        })
        .or_else(|| take_shared(class))
        .or_else(|| take_cached(class, own.map(|(i, _)| i)));
    if let Some(block) = block {
        // SAFETY: the block is ours, from `fresh` for `class`; `size` fits.
        if unsafe { grow(block as *mut u8, class, made_of(block), size) } {
            return Some(block as *mut u8);
        }
        // Its pages could not be made: back to the system, and the caller
        // asks for a fresh one (counted as a miss).
        // SAFETY: as above; nobody uses it.
        unsafe { unmake(block as *mut u8, class) };
    }
    None
}

/// Holds `block` of `class`, last good for `size` bytes, in the calling
/// thread's cache; past the cache's share, or with no cache, in its part
/// ([`give_shared`]); past the limit, back to the system.
///
/// # Safety
/// `block` came from `fresh` for `class` and nothing uses it any more.
unsafe fn give(block: *mut u8, class: usize) {
    maybe_decay();
    // SAFETY: by the caller.
    let made = unsafe { made_now(block, class) };
    let limit = limit_bytes();
    if let Some((i, cache)) = my_cache() {
        let push = |lists: &mut [Free; CLASSES]| {
            let size = made as i64;
            let bytes = cache.bytes.load(Relaxed);
            let unsent = bytes - cache.counted.load(Relaxed);
            if bytes + size <= limit / CACHE_SHARE as i64 {
                // A block of a step or more is counted before it is judged, so
                // that two threads giving at once cannot both fit in the same
                // room. A smaller one writes nothing shared here: it stays
                // within what `unsent_reserve` keeps aside.
                let early = if size >= step(limit) { size } else { 0 };
                if early != 0 {
                    cache.count(early);
                }
                if held_bytes() + unsent + (size - early) + unsent_reserve(limit, 1) <= limit {
                    // SAFETY: by the caller.
                    unsafe { lists[class].push(block, made) };
                    // Set only if it is not: a block given and taken in turn
                    // writes nothing shared (see `CACHE_HAS`).
                    let bit = 1 << i;
                    if CACHE_HAS[class].load(Relaxed) & bit == 0 {
                        CACHE_HAS[class].fetch_or(bit, Relaxed);
                    }
                    cache.add(size, false, limit);
                    return true;
                }
                if early != 0 {
                    cache.count(-early);
                }
            }
            false
        };
        // SAFETY: the calling thread's cache; `push` takes no cache.
        if unsafe { cache.lists.own(push) } == Some(true) {
            return;
        }
    }
    // SAFETY: by the caller.
    unsafe { give_shared(block, class, made, limit) };
}

/// The first block of `list`, that of `class` in part `k`; `None` also
/// when its lock is given up on.
fn pop_part(list: &Mutex<Free>, class: usize, k: usize) -> Option<usize> {
    lock(list).and_then(|mut free| free.pop_marked(class, k))
}

/// A free block of `class` from the calling thread's part, else from the
/// others that have one, in turn from it (the mask is read only when its
/// own part has none).
fn take_shared(class: usize) -> Option<usize> {
    let own = mine();
    let pop = |k: usize| pop_part(&SHARD[k].lists[class], class, k);
    let block = pop(own).or_else(|| {
        let others = HAS[class].load(Relaxed);
        (1..SHARDS)
            .map(|d| (own + d) % SHARDS)
            .filter(|k| others & (1 << k) != 0)
            .find_map(pop)
    })?;
    HELD.fetch_sub(made_of(block) as i64, Relaxed);
    Some(block)
}

/// A free block of `class` from another thread's cache: before the system
/// is asked for one, so a block that one thread freed is not made again by
/// another. A cache's mutex is held for a list's steps, and by a thread
/// other than its own also for the process-wide barrier and for the owner to
/// come out ([`Biased::remote`]); never while waiting for another lock. The
/// owner inside takes none, so the wait is short and cannot close a ring.
fn take_cached(class: usize, own: Option<usize>) -> Option<usize> {
    let mut others = CACHE_HAS[class].load(Relaxed) & !own.map_or(0, |i| 1 << i);
    while others != 0 {
        let i = others.trailing_zeros() as usize;
        others &= others - 1;
        let cache = &CACHE[i];
        if let Some(block) = cache
            .lists
            .remote(|lists| cache.pop(i, class, lists, false))
            .flatten()
        {
            return Some(block);
        }
    }
    None
}

/// Holds `block` of `class`, `made` bytes of it made, in the calling
/// thread's part, or gives it back to the system past the limit.
///
/// # Safety
/// As [`give`].
unsafe fn give_shared(block: *mut u8, class: usize, made: usize, limit: i64) {
    // Counted first and then judged: two threads giving at once cannot
    // both fit in the same room.
    HELD.fetch_add(made as i64, SeqCst);
    let full = || held_bytes() + unsent_reserve(limit, 0) > limit;
    // One that can never fit asks for no room: the others would go for
    // nothing.
    let fits = || made as i64 + unsent_reserve(limit, 0) <= limit;
    if full() && !(fits() && make_room(made, limit) && !full()) {
        HELD.fetch_sub(made as i64, SeqCst);
        // SAFETY: by the caller.
        unsafe { unmake(block, class) };
        return;
    }
    let k = mine();
    let Some(mut free) = lock(&SHARD[k].lists[class]) else {
        // The part's list is not to be had. A reserved block goes back to the
        // system; another stays where it is, no call to the system's heap.
        HELD.fetch_sub(made as i64, SeqCst);
        if reserved(class) {
            // SAFETY: by the caller.
            unsafe { unmake(block, class) };
        }
        return;
    };
    // SAFETY: by the caller.
    unsafe { free.push(block, made) };
    if free.len == 1 {
        HAS[class].fetch_or(1 << k, Relaxed);
    }
}

/// Threads with a cache of large blocks of their own; past them a thread
/// takes and gives by the parts only.
const CACHES: usize = 64;

/// A thread's cache holds at most this share of [`hold_limit`]: with the
/// limit a share of the machine's memory (between a floor and a ceiling),
/// so is a cache.
pub const CACHE_SHARE: u64 = 8;

/// A cache's bytes go into the limit's count ([`CACHED`]) in steps of at
/// most this much, so that a take or a give from the cache writes nothing
/// that other threads read.
const STEP: i64 = 256 << 10;

/// The step for `limit`: at most [`STEP`], and small enough that the steps
/// every cache may not have sent yet stay within an eighth of the limit;
/// never under the smallest block, so a cache's take or give does not write
/// the shared count each time even with a small limit.
fn step(limit: i64) -> i64 {
    STEP.min(limit / (8 * CACHES as i64)).max(MIN as i64)
}

/// Caches a thread has now.
static TAKEN_CACHES: AtomicUsize = AtomicUsize::new(0);

/// What the limit keeps aside for the bytes the caches have not sent yet,
/// besides the calling thread's own (`mine` of them). With it the held bytes
/// stay under the limit, but for at most a step per thread that gives at the
/// very same moment.
fn unsent_reserve(limit: i64, mine: usize) -> i64 {
    let others = TAKEN_CACHES.load(Relaxed).saturating_sub(mine);
    i64::try_from(others)
        .unwrap_or(i64::MAX)
        .saturating_mul(step(limit))
}

/// A thread's cache of large blocks, as jemalloc's and mimalloc's: a list
/// per class that only its thread takes from and gives to, so a block
/// freed and taken again on one thread touches nothing shared. Its lock is
/// its thread's (another takes it only to decay the cache, or to take a
/// block before the system is asked).
#[repr(align(128))]
struct Cache {
    /// A thread has it.
    taken: AtomicBool,
    lists: Biased<[Free; CLASSES]>,
    /// Bytes made of the blocks in it, written under the lock.
    bytes: AtomicI64,
    /// What of them [`CACHED`] counts, under the lock.
    counted: AtomicI64,
    /// Bytes made for the live large blocks past what they asked for, as
    /// far as the threads that had this cache took and gave them.
    rounding: AtomicI64,
}

impl Cache {
    /// The first block of `class` from this cache (number `i`), its lock
    /// held as `lists`. A list found empty by another thread is unmarked;
    /// its own thread leaves the mark, so that taking a block and giving it
    /// back write nothing shared.
    fn pop(&self, i: usize, class: usize, lists: &mut [Free; CLASSES], own: bool) -> Option<usize> {
        let Some(block) = lists[class].pop() else {
            if !own {
                CACHE_HAS[class].fetch_and(!(1 << i), Relaxed);
            }
            return None;
        };
        self.add(-(made_of(block) as i64), false, limit_bytes());
        Some(block)
    }

    /// The decay of this cache (number `i`), if its thread does not hold it
    /// now: the chains of blocks to give back, per class, out of the lists
    /// (the caller gives them back after the lock).
    fn decay(&self, i: usize, step: Step, most: &mut usize) -> Option<[usize; CLASSES]> {
        self.lists
            .try_remote(|lists| self.decay_lists(i, lists, step, most))
    }

    fn decay_lists(
        &self,
        i: usize,
        lists: &mut [Free; CLASSES],
        step: Step,
        most: &mut usize,
    ) -> [usize; CLASSES] {
        let mut chains = [0usize; CLASSES];
        let mut made = 0;
        for (class, free) in lists.iter_mut().enumerate() {
            if free.len > 0 {
                chains[class] = free.take_low(step, most);
                made += chain_made(chains[class]);
            }
            if free.len == 0 {
                CACHE_HAS[class].fetch_and(!(1 << i), Relaxed);
            }
        }
        self.add(-made, true, limit_bytes());
        chains
    }

    /// Every list of this cache (number `i`), taken out under its lock,
    /// unmarked and no longer counted.
    fn drain(&self, i: usize) -> Option<[Free; CLASSES]> {
        self.lists.remote(|lists| self.drain_lists(i, lists))
    }

    fn drain_lists(&self, i: usize, lists: &mut [Free; CLASSES]) -> [Free; CLASSES] {
        let out = std::mem::replace(lists, [Free::EMPTY; CLASSES]);
        for has in &CACHE_HAS {
            has.fetch_and(!(1 << i), Relaxed);
        }
        let bytes = self.bytes.load(Relaxed);
        self.add(-bytes, true, limit_bytes());
        out
    }

    /// `delta` bytes into the limit's count now, ahead of [`Cache::add`] or
    /// back out of it; the cache's lock held.
    fn count(&self, delta: i64) {
        CACHED.fetch_add(delta, SeqCst);
        self.counted
            .store(self.counted.load(Relaxed) + delta, Relaxed);
    }

    /// The cache's bytes changed by `delta`, its lock held: the limit's
    /// count follows a step at a time, or now if `exact`.
    fn add(&self, delta: i64, exact: bool, limit: i64) {
        let bytes = self.bytes.load(Relaxed) + delta;
        self.bytes.store(bytes, Relaxed);
        let off = bytes - self.counted.load(Relaxed);
        if exact || off.abs() >= step(limit) {
            CACHED.fetch_add(off, Relaxed);
            self.counted.store(bytes, Relaxed);
        }
    }
}

static CACHE: [Cache; CACHES] = [const {
    Cache {
        taken: AtomicBool::new(false),
        lists: Biased::new([Free::EMPTY; CLASSES]),
        bytes: AtomicI64::new(0),
        counted: AtomicI64::new(0),
        rounding: AtomicI64::new(0),
    }
}; CACHES];

/// The caches' bytes, as far as they have sent them ([`STEP`]).
static CACHED: AtomicI64 = AtomicI64::new(0);

/// Per class, the caches that may have a block of it (bit `i` for cache
/// `i`), changed under the cache's lock: set when a block comes in and the
/// bit is clear, cleared by another thread, or a decay, that finds the list
/// empty. A list with a block is always marked; a mark may be stale, which
/// costs one look.
static CACHE_HAS: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];

const _: () = assert!(CACHES <= 64);

/// The calling thread's cache, not yet looked for.
const UNSET: usize = usize::MAX;
/// None: past [`CACHES`] threads, or the thread gave it up.
const NONE: usize = usize::MAX - 1;
/// None: every cache was taken when the thread first looked for one.
const REFUSED: usize = usize::MAX - 2;

/// Threads that found every cache taken, and the large takes they made.
static REFUSED_THREADS: AtomicU64 = AtomicU64::new(0);
static UNCACHED_TAKES: AtomicU64 = AtomicU64::new(0);

/// The threads, so far, that found every cache of large blocks taken, and
/// the large takes those threads made without one: a diagnostic. Both at 0
/// say that the caches are enough for the program.
#[must_use]
pub fn uncached() -> (u64, u64) {
    (REFUSED_THREADS.load(Relaxed), UNCACHED_TAKES.load(Relaxed))
}

thread_local! {
    static SLOT: Cell<usize> = const { Cell::new(UNSET) };
    /// Its destructor gives the cache to the parts when the thread ends.
    static CACHE_END: CacheEnd = const { CacheEnd };
}

struct CacheEnd;

impl Drop for CacheEnd {
    fn drop(&mut self) {
        if !exiting() {
            leave_cache();
        }
    }
}

/// The cache the calling thread has already, without taking one.
#[inline]
fn cache_had() -> Option<&'static Cache> {
    // Neither `UNSET` nor `NONE` is a cache's number.
    CACHE.get(SLOT.try_with(Cell::get).ok()?)
}

/// The calling thread's cache and its number, taken at its first large
/// block if one is free.
fn my_cache() -> Option<(usize, &'static Cache)> {
    let i = SLOT
        .try_with(|slot| {
            if slot.get() == UNSET {
                // Set first: arming the destructor may allocate.
                slot.set(NONE);
                if CACHE_END.try_with(|_| ()).is_ok() {
                    let free = (0..CACHES).find(|&i| {
                        CACHE[i]
                            .taken
                            .compare_exchange(false, true, Acquire, Relaxed)
                            .is_ok()
                    });
                    match free {
                        Some(i) if CACHE[i].lists.adopt() => {
                            TAKEN_CACHES.fetch_add(1, Relaxed);
                            slot.set(i);
                        }
                        // One whose mutex is not given back stays taken, so
                        // the next thread passes it over.
                        Some(_) => {}
                        None => {
                            REFUSED_THREADS.fetch_add(1, Relaxed);
                            slot.set(REFUSED);
                        }
                    }
                }
            }
            slot.get()
        })
        .unwrap_or(NONE);
    (i < CACHES).then(|| (i, &CACHE[i]))
}

/// The calling thread gives its cache up: its blocks go to the parts (or
/// back to the system past the limit), and the cache to the next thread.
fn leave_cache() {
    // A thread refused a cache stays so, and its takes stay counted.
    let Ok(i) = SLOT.try_with(|slot| {
        let i = slot.get();
        if i != REFUSED {
            slot.set(NONE);
        }
        i
    }) else {
        return;
    };
    if i >= CACHES {
        return;
    }
    let cache = &CACHE[i];
    // Block by block, each out of its list and out of the cache's count
    // under one hold of the lock, so a `release` meanwhile counts none of
    // them twice; no lock of the cache is held while a part's is taken.
    let limit = limit_bytes();
    for class in 0..CLASSES {
        loop {
            // SAFETY: the calling thread had this cache, and has it still.
            let popped =
                unsafe { cache.lists.own(|lists| cache.pop(i, class, lists, false)) }.flatten();
            let Some(block) = popped else {
                break;
            };
            // SAFETY: a free block of the class, out of the cache.
            unsafe { give_shared(block as *mut u8, class, made_of(block), limit) };
        }
    }
    // What the steps had not sent.
    // SAFETY: as above.
    unsafe { cache.lists.own(|_| cache.add(0, true, limit)) };
    TAKEN_CACHES.fetch_sub(1, Relaxed);
    cache.taken.store(false, Release);
}

/// The system allocator, holding the large blocks it frees and making the
/// small ones in pages of its own.
#[derive(Debug)]
pub struct Hold;

// SAFETY: a block with no class goes to `System` with the caller's
// layout, both ways (the class depends only on the layout, the same at
// alloc and at dealloc). A large block of a class is a block of the class's
// layout from `System`, at least as large and as aligned as the caller
// asked, handed out to one caller at a time: a free list holds only blocks
// nobody uses and a take unlinks one under the list's lock. A small block
// is one of `slab`, as large as its class, which `slab` hands out once until
// it is freed; it is aligned to 16, and to its size for the classes of a
// power of two (their blocks start at its multiples in a page aligned to
// 64 KiB), which a layout aligned over 16 takes.
unsafe impl GlobalAlloc for Hold {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if exiting() {
            return exit_block(layout);
        }
        match Class::of(layout) {
            None => {
                // SAFETY: by the caller.
                unsafe { System.alloc(layout) }
            }
            Some(class) => class.take(layout.size(), false),
        }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if exiting() {
            return exit_block(layout);
        }
        match Class::of(layout) {
            None => {
                // SAFETY: by the caller.
                unsafe { System.alloc_zeroed(layout) }
            }
            Some(class) => class.take(layout.size(), true),
        }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if exiting() {
            return;
        }
        match Class::of(layout) {
            // SAFETY: by the caller, `ptr` came from `System` with `layout`.
            None => unsafe { System.dealloc(ptr, layout) },
            // SAFETY: by the caller, `ptr` came from `alloc` with `layout`:
            // a block of the class.
            Some(class) => unsafe { class.give(ptr, layout.size()) },
        }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let Ok(new) = Layout::from_size_align(new_size, layout.align()) else {
            return std::ptr::null_mut();
        };
        // After `process_exiting` every resize moves: `alloc` and `dealloc`
        // know what to do then.
        let stays = !exiting();
        match (Class::of(layout), Class::of(new)) {
            // SAFETY: by the caller; the block is the system's both ways.
            (None, None) if stays => unsafe { System.realloc(ptr, layout, new_size) },
            (Some(old), Some(class)) if stays && old == class => {
                match class {
                    Class::Small(_) => slab::note_rounding(layout.size() as i64 - new_size as i64),
                    Class::Large(c) => {
                        // SAFETY: `ptr` came from `fresh` for `c` and is the
                        // caller's alone; the new size fits the class.
                        if !unsafe { grow(ptr, c, made_now(ptr, c), new_size) } {
                            return std::ptr::null_mut();
                        }
                        let before = made_for(c, layout.size()) - layout.size();
                        let after = made_for(c, new_size) - new_size;
                        note_large_rounding(after as i64 - before as i64);
                    }
                }
                ptr
            }
            _ => {
                // SAFETY: `new` has a non-zero size (it is the caller's
                // `new_size`, which `GlobalAlloc::realloc` asks to be so).
                let moved = unsafe { self.alloc(new) };
                if !moved.is_null() {
                    // SAFETY: both blocks hold the smaller of the two sizes
                    // and do not overlap (`ptr` is still in use).
                    unsafe {
                        std::ptr::copy_nonoverlapping(ptr, moved, layout.size().min(new_size));
                        self.dealloc(ptr, layout);
                    }
                }
                moved
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Requirement: every large size has the smallest class that holds it,
    /// at most a quarter more, and the classes go up with the size.
    #[test]
    fn a_large_block_has_the_least_class_that_holds_it() {
        let mut last = 0;
        let mut size = MIN;
        while size <= MAX {
            let layout = Layout::from_size_align(size, 8).unwrap();
            let c = class(layout).unwrap();
            let held = class_size(c);
            assert!(held >= size, "{size} in a class of {held}");
            assert!(
                (held - SLACK) * 4 <= size * 5,
                "{size} in a class of {held}"
            );
            if c > 0 {
                assert!(
                    class_size(c - 1) < size,
                    "{size}: class {c} is not the least"
                );
            }
            assert!(c >= last, "the classes go down at {size}");
            last = c;
            size += size / 7 + 1;
        }
        assert_eq!(
            class(Layout::from_size_align(MAX, 8).unwrap()),
            Some(CLASSES - 1)
        );
        assert_eq!(class_size(CLASSES - 1), MAX + SLACK);
        // A power of two and a byte more: the class of the power of two.
        let pow = |n: usize| class(Layout::from_size_align(n, 8).unwrap()).unwrap();
        assert_eq!(class_size(pow((256 << 10) + 1)), (256 << 10) + SLACK);
        assert_eq!(class(Layout::from_size_align(MIN - 1, 8).unwrap()), None);
        assert_eq!(class(Layout::from_size_align(MAX + 1, 8).unwrap()), None);
        assert_eq!(class(Layout::from_size_align(MIN, 4096).unwrap()), None);
    }

    /// Requirement: the parts marked as having a block of a class are those
    /// whose list has one: a held block marks its part, and a decay that
    /// takes the last one unmarks it, so later takes and decays skip it.
    /// The binary's allocator is the system's; the tests that call `Hold`
    /// here each take a class of their own (3 MiB, 5 MiB, 2 MB, 1.5 MB,
    /// 1.2 MB, 1 MB), so the global marks of one are its own.
    #[test]
    fn a_part_is_marked_while_its_list_has_a_block() {
        // On a thread with no cache, so its blocks go by the parts.
        std::thread::spawn(|| {
            flush_thread();
            let layout = Layout::from_size_align(3 << 20, 8).unwrap();
            let c = class(layout).unwrap();
            // SAFETY: a layout of nonzero size; the block is given back as taken.
            unsafe { Hold.dealloc(Hold.alloc(layout), layout) };
            let k = mine();
            assert_ne!(
                HAS[c].load(Relaxed) & (1 << k),
                0,
                "a held block left its part unmarked"
            );
            // The first decay sets the low-water mark at one, the second
            // takes it (its list only: the others are the other tests').
            decay_part(c, k, Step::Period, &mut { usize::MAX });
            decay_part(c, k, Step::Period, &mut { usize::MAX });
            assert_eq!(
                HAS[c].load(Relaxed) & (1 << k),
                0,
                "an empty list stayed marked"
            );
        })
        .join()
        .unwrap();
    }

    /// Requirement: after takes and gives on many threads at once, the mask
    /// says of every part whether its list has a block. Eight threads take
    /// and give blocks of one class (a class nothing else here takes) in
    /// turns of different lengths; once they are done the marks and the
    /// lists agree.
    #[test]
    fn the_marks_agree_with_the_lists_after_a_storm() {
        let layout = Layout::from_size_align(5 << 20, 8).unwrap();
        let c = class(layout).unwrap();
        std::thread::scope(|s| {
            for t in 0..8 {
                s.spawn(move || {
                    // No cache: the storm goes by the parts.
                    flush_thread();
                    for round in 0..if cfg!(miri) { 6 } else { 200 } {
                        // SAFETY: nonzero sizes; each block given back as taken.
                        let held: Vec<*mut u8> = (0..1 + (t + round) % 3)
                            .map(|_| unsafe { Hold.alloc(layout) })
                            .collect();
                        for b in held {
                            // SAFETY: taken just above with this layout.
                            unsafe { Hold.dealloc(b, layout) };
                        }
                    }
                });
            }
        });
        let marks = HAS[c].load(Relaxed);
        for (k, shard) in SHARD.iter().enumerate() {
            let has = lock(&shard.lists[c]).unwrap().len > 0;
            assert_eq!(
                marks & (1 << k) != 0,
                has,
                "part {k}: the mark and the list disagree"
            );
        }
    }

    /// Storms of takes and gives of `layout`'s class on eight threads, with
    /// their caches; a cache's list with a block is marked, and none is
    /// marked when the threads have ended.
    fn storm_with_caches(layout: Layout) {
        let c = class(layout).unwrap();
        // Joined one by one: the end of a scope does not wait for the
        // threads' destructors, where a cache is given up.
        let threads: Vec<_> = (0..8)
            .map(|t| {
                std::thread::spawn(move || {
                    for round in 0..if cfg!(miri) { 6 } else { 200 } {
                        // SAFETY: nonzero sizes; each block given back as taken.
                        let held: Vec<*mut u8> = (0..1 + (t + round) % 3)
                            .map(|_| unsafe { Hold.alloc(layout) })
                            .collect();
                        for b in held {
                            // SAFETY: taken just above with this layout.
                            unsafe { Hold.dealloc(b, layout) };
                        }
                    }
                    let (i, cache) = my_cache().expect("a cache");
                    let has = cache.lists.remote(|lists| lists[c].len).unwrap() > 0;
                    // A list with a block is marked (a mark may be stale).
                    assert!(
                        !has || CACHE_HAS[c].load(Relaxed) & (1 << i) != 0,
                        "cache {i}: a block in an unmarked list"
                    );
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(
            CACHE_HAS[c].load(Relaxed),
            0,
            "an ended thread's cache kept a block"
        );
    }

    /// Requirement: a block freed and taken again on one thread stays in
    /// its cache: a thousand turns take the same block, and the parts never
    /// see one of the class (a class nothing else here takes).
    #[test]
    fn a_thread_takes_its_freed_blocks_from_its_cache() {
        std::thread::spawn(|| {
            let layout = Layout::from_size_align(2_000_000, 8).unwrap();
            let c = class(layout).unwrap();
            // SAFETY: a nonzero size.
            let first = unsafe { Hold.alloc(layout) };
            // SAFETY: taken just above with this layout.
            unsafe { Hold.dealloc(first, layout) };
            for _ in 0..if cfg!(miri) { 20 } else { 1000 } {
                // SAFETY: a nonzero size.
                let b = unsafe { Hold.alloc(layout) };
                assert_eq!(b, first, "not taken again");
                // SAFETY: taken just above with this layout.
                unsafe { Hold.dealloc(b, layout) };
                assert_eq!(HAS[c].load(Relaxed), 0, "the block went to the parts");
            }
        })
        .join()
        .unwrap();
        storm_with_caches(Layout::from_size_align(1_200_000, 8).unwrap());
    }

    /// Requirement: when a thread ends, the blocks of its cache go to the
    /// parts, where every thread finds them.
    #[test]
    fn an_ended_threads_cache_goes_to_the_parts() {
        let layout = Layout::from_size_align(1_000_000, 8).unwrap();
        let c = class(layout).unwrap();
        let at = std::thread::spawn(move || {
            // SAFETY: a nonzero size.
            let b = unsafe { Hold.alloc(layout) };
            // SAFETY: taken just above with this layout.
            unsafe { Hold.dealloc(b, layout) };
            let (i, _) = my_cache().expect("a cache");
            assert_ne!(CACHE_HAS[c].load(Relaxed) & (1 << i), 0, "not in its cache");
            b as usize
        })
        .join()
        .unwrap();
        assert_eq!(CACHE_HAS[c].load(Relaxed), 0, "still in a cache");
        assert_ne!(HAS[c].load(Relaxed), 0, "not in the parts");
        // Another thread takes it.
        let b = std::thread::spawn(move || {
            flush_thread();
            // SAFETY: a nonzero size.
            let b = unsafe { Hold.alloc(layout) };
            // SAFETY: taken just above with this layout.
            unsafe { Hold.dealloc(b, layout) };
            b as usize
        })
        .join()
        .unwrap();
        assert_eq!(b, at, "the ended thread's block was not taken");
    }

    /// Requirement: a block in a live thread's cache is taken by another
    /// thread before the system is asked for one.
    #[test]
    fn another_threads_cached_block_is_taken_before_a_fresh_one() {
        let layout = Layout::from_size_align(1_500_000, 8).unwrap();
        let (to_a, a_waits) = std::sync::mpsc::channel::<()>();
        let (a_tx, from_a) = std::sync::mpsc::channel::<usize>();
        let a = std::thread::spawn(move || {
            // SAFETY: a nonzero size.
            let b = unsafe { Hold.alloc(layout) };
            // SAFETY: taken just above with this layout.
            unsafe { Hold.dealloc(b, layout) };
            a_tx.send(b as usize).unwrap();
            a_waits.recv().unwrap();
        });
        let cached = from_a.recv().unwrap();
        let taken = std::thread::spawn(move || {
            // SAFETY: a nonzero size.
            let b = unsafe { Hold.alloc(layout) };
            // SAFETY: taken just above with this layout.
            unsafe { Hold.dealloc(b, layout) };
            b as usize
        })
        .join()
        .unwrap();
        to_a.send(()).unwrap();
        a.join().unwrap();
        assert_eq!(
            taken, cached,
            "a fresh block though another thread held one"
        );
    }

    /// Requirement: a cache emptied by `release` while its thread is giving
    /// it up counts every block once: its bytes never go below zero.
    #[test]
    fn a_release_during_a_threads_end_counts_each_block_once() {
        // A class nothing else here takes.
        let layout = Layout::from_size_align(40_000, 8).unwrap();
        for _ in 0..if cfg!(miri) { 3 } else { 500 } {
            let done = std::sync::Arc::new(AtomicBool::new(false));
            let (tx, rx) = std::sync::mpsc::channel::<usize>();
            let end = std::sync::Arc::clone(&done);
            let thread = std::thread::spawn(move || {
                // SAFETY: nonzero sizes; each block given back as taken.
                let held: Vec<*mut u8> = (0..64).map(|_| unsafe { Hold.alloc(layout) }).collect();
                for b in held {
                    // SAFETY: taken just above with this layout.
                    unsafe { Hold.dealloc(b, layout) };
                }
                tx.send(my_cache().expect("a cache").0).unwrap();
                leave_cache();
                end.store(true, Release);
            });
            let i = rx.recv().unwrap();
            let mut low = 0;
            while !done.load(Acquire) {
                // What `release` does to this cache.
                let _ = CACHE[i].drain(i).unwrap();
                low = low.min(CACHE[i].bytes.load(Relaxed));
            }
            thread.join().unwrap();
            low = low.min(CACHE[i].bytes.load(Relaxed));
            assert!(low >= 0, "cache {i} counts {low} bytes");
        }
    }

    /// Requirement: a reserved block taken again for a smaller size keeps its
    /// pages and is counted with all of them (a class nothing else here
    /// takes).
    #[test]
    fn a_reused_block_counts_every_page_made() {
        std::thread::spawn(|| {
            let layout = |size| Layout::from_size_align(size, 8).unwrap();
            let (big, small) = (layout(7 << 20), layout((6 << 20) + 5000));
            let c = class(big).unwrap();
            assert_eq!(class(small), Some(c));
            // SAFETY: nonzero sizes; each block given back as taken.
            unsafe {
                let first = Hold.alloc(big);
                Hold.dealloc(first, big);
                let again = Hold.alloc(small);
                assert_eq!(again, first, "not taken again");
                let all = if reserved(c) { 7 << 20 } else { class_size(c) };
                assert_eq!(made_now(again, c), all);
                Hold.dealloc(again, small);
                assert_eq!(made_of(again as usize), all, "pages made and not counted");
            }
        })
        .join()
        .unwrap();
    }

    /// Requirement: with several threads, one step for room a period: a
    /// thread whose time is older than the last step's makes none.
    #[test]
    fn a_time_older_than_the_last_step_makes_no_step() {
        let last = AtomicU64::new(1000);
        // Another thread's step while this one reads the clock: its time is
        // later than the one this thread gets.
        let due = step_due(&last, 10, || {
            last.store(2000, Relaxed);
            1500
        });
        assert!(!due, "a second step in the same period");
        assert_eq!(last.load(Relaxed), 2000, "the last step went back");
    }

    /// A list of `blocks`, nothing made of them.
    fn listed(blocks: &mut [[usize; 2]]) -> Free {
        let mut free = Free::EMPTY;
        for block in blocks {
            // SAFETY: two words, which is all a push writes; the caller
            // keeps the blocks as long as the list.
            unsafe { free.push(block.as_mut_ptr().cast(), 0) };
        }
        free
    }

    /// Requirement: a step for room and a step of the period each give back
    /// only what was unused since the last step of their own kind.
    #[test]
    fn each_kind_of_step_has_its_own_mark() {
        let mut blocks = [[0usize; 2]; 3];
        let mut free = listed(&mut blocks);
        assert_eq!(free.take_low(Step::Period, &mut { usize::MAX }), 0);
        assert_eq!(
            free.take_low(Step::Room, &mut { usize::MAX }),
            0,
            "another kind's mark was used"
        );
        assert_eq!(free.len, 3);
        assert_ne!(
            free.take_low(Step::Room, &mut { usize::MAX }),
            0,
            "unused since the last for room"
        );
        assert_eq!(free.len, 0);
        assert_eq!(
            free.take_low(Step::Period, &mut { usize::MAX }),
            0,
            "more than the list holds"
        );
    }

    /// Requirement: a block one step gave back as unused is not counted
    /// unused again by the other: the two never give back, between them,
    /// more than what stayed unused.
    #[test]
    fn a_block_given_back_by_one_step_is_not_counted_by_the_other() {
        let mut blocks = [[0usize; 2]; 10];
        let mut free = listed(&mut blocks);
        // `n` taken and given back at once: `n` used.
        let use_blocks = |free: &mut Free, n: usize| {
            let taken: Vec<usize> = (0..n).map(|_| free.pop().unwrap()).collect();
            for at in taken {
                // SAFETY: as above, just popped.
                unsafe { free.push(at as *mut u8, 0) };
            }
        };
        free.take_low(Step::Period, &mut { usize::MAX });
        use_blocks(&mut free, 8);
        free.take_low(Step::Room, &mut { usize::MAX });
        use_blocks(&mut free, 5);
        // Five unused for the room's mark, two of them all along the period.
        free.take_low(Step::Room, &mut { usize::MAX });
        assert_eq!(free.len, 5);
        free.take_low(Step::Period, &mut { usize::MAX });
        assert_eq!(free.len, 5, "counted unused twice");
    }

    /// Requirement: unless set, the limit is a `HOLD_SHARE`th of the
    /// machine's memory between the floor and the ceiling.
    #[test]
    fn the_limit_follows_the_machine() {
        let expected = crate::physical_bytes().map_or(HOLD_LIMIT, |p| {
            (p / HOLD_SHARE).clamp(HOLD_FLOOR, HOLD_LIMIT)
        });
        assert_eq!(hold_limit(), expected);
    }

    /// Requirement: a block under a page aligned up to a page is small, more
    /// aligned it is the system's, from a page on it is large.
    #[test]
    fn the_layout_says_small_large_or_the_systems() {
        let at = |size, align| Class::of(Layout::from_size_align(size, align).unwrap());
        assert_eq!(at(1, 1), Some(Class::Small(0)));
        assert_eq!(at(MIN - 1, 16), Some(Class::Small(slab::PLAIN - 1)));
        assert_eq!(at(MIN - 1, 32), Some(Class::Small(slab::CLASSES - 1)));
        assert_eq!(at(1, 8192), None);

        // Every aligned small block is aligned, holds its size and keeps
        // its bytes through a resize.
        for align in [32, 64, 128, 256, 512, 1024, 2048, 4096] {
            let blocks: Vec<_> = (1..MIN)
                .step_by(61)
                .map(|size| {
                    let layout = Layout::from_size_align(size, align).unwrap();
                    // SAFETY: a non-zero size.
                    let b = unsafe { Hold.alloc(layout) };
                    assert!(
                        !b.is_null() && (b as usize).is_multiple_of(align),
                        "{size} / {align}"
                    );
                    // SAFETY: the block has `size` bytes.
                    unsafe { b.write_bytes(size as u8, size) };
                    (b, layout)
                })
                .collect();
            for (b, layout) in blocks {
                let (size, grown) = (layout.size(), layout.size() * 3);
                // SAFETY: taken with `layout`; the new size is not 0.
                let b = unsafe { Hold.realloc(b, layout, grown) };
                assert!(
                    !b.is_null() && (b as usize).is_multiple_of(align),
                    "{grown} / {align}"
                );
                // SAFETY: the first `size` bytes were kept.
                let kept = unsafe { std::slice::from_raw_parts(b, size) };
                assert!(kept.iter().all(|&x| x == size as u8), "{size} / {align}");
                // SAFETY: the block now has this layout.
                unsafe { Hold.dealloc(b, Layout::from_size_align(grown, align).unwrap()) };
            }
        }
        assert!(matches!(at(MIN, 8), Some(Class::Large(_))));
    }
}
