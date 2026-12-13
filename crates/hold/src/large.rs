//! Blocks from 32 KiB to 256 MiB, each a reservation of its own, held when
//! free: taking one again costs no page made anew.
//!
//! - A free block goes first to its thread's cache (a list per class that only
//!   that thread uses), up to [`CACHE_SHARE`] of the limit; past it, or on a
//!   thread with no cache, to the shared lists, in [`PARTS`] parts. A take
//!   looks in its cache, in the parts, in the other threads' caches, and
//!   only then asks the system.
//! - The blocks held are at most [`hold_limit`] bytes. A cache has a credit:
//!   bytes of the limit that are its own, full or not, so that a thread that
//!   takes and gives in turn writes nothing that others read.
//! - What nobody took for a while is *condemned*: moved to lists of its own,
//!   from which the memory goes back to the system a piece at a time, as the
//!   limit asks for room or as a decay goes on ([`crate::decay`]). Until then
//!   a take that finds no other may have it back.
//!
//! A block starts a varying number of cache lines into its reservation:
//! blocks that all started at a page's first byte would compete for the same
//! few lines of the cache when a program reads several together.

use std::cell::Cell;
use std::sync::atomic::{
    AtomicBool, AtomicI64, AtomicU32, AtomicU64, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};

use crate::bias::Biased;
use crate::class::{ALIGN, LARGE, large_size};
use crate::lock::{Mutex, lock};
use crate::segment::bits;
use crate::sync::Padded;
use crate::{decay, os, slab};

/// The most bytes held free, on any machine.
pub const HOLD_LIMIT: u64 = 384 << 20;

/// The fewest bytes held free a machine is given.
pub const HOLD_FLOOR: u64 = 64 << 20;

/// The share of the machine's physical memory held free at most.
pub const HOLD_SHARE: u64 = 32;

/// A thread's cache holds at most this share of [`hold_limit`].
pub const CACHE_SHARE: u64 = 8;

/// 0 until set or first read: then the machine's. Every give reads it.
static LIMIT: Padded<AtomicU64> = Padded(AtomicU64::new(0));

/// Bytes held free at most from now on (0: the machine's, see
/// [`hold_limit`]); the blocks already held stay until taken or released.
pub fn set_hold_limit(bytes: u64) {
    LIMIT.0.store(bytes, Relaxed);
}

/// Bytes held free at most: unless set, a [`HOLD_SHARE`]th of the memory the
/// process may use (the machine's, or what its container is given), between
/// [`HOLD_FLOOR`] and [`HOLD_LIMIT`] (12 GiB and more: 384 MiB; 8 GiB: 256
/// MiB; 4 GiB: 128 MiB).
#[must_use]
pub fn hold_limit() -> u64 {
    let set = LIMIT.0.load(Relaxed);
    if set != 0 {
        return set;
    }
    let machine = crate::memory::physical_bytes().map_or(HOLD_LIMIT, |p| {
        (p / HOLD_SHARE).clamp(HOLD_FLOOR, HOLD_LIMIT)
    });
    let _ = LIMIT.0.compare_exchange(0, machine, Relaxed, Relaxed);
    LIMIT.0.load(Relaxed)
}

/// [`hold_limit`] as the signed counts compare it.
fn limit_bytes() -> i64 {
    i64::try_from(hold_limit()).unwrap_or(i64::MAX)
}

/// The start of a reservation, before its block.
#[repr(C)]
struct Header {
    /// The next reservation of the list it is in.
    next: usize,
    /// Its bytes with memory, from its start.
    made: usize,
    /// How far in its block starts, unless an alignment says otherwise.
    start: usize,
}

const _: () = assert!(size_of::<Header>() <= ALIGN);

/// A reservation, by its address: the caller's, or in a list whose lock the
/// caller holds.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Block(usize);

impl Block {
    /// The reservation of the block at `at`: they are aligned to a grain, and
    /// a block starts in the first one.
    fn of(at: *mut u8) -> Self {
        Self(at.addr() & !(os::GRAIN - 1))
    }

    fn header(self) -> *mut Header {
        self.0 as *mut Header
    }

    fn made(self) -> usize {
        // SAFETY: see [`Block`]: its header is written before it is shared.
        unsafe { (*self.header()).made }
    }

    fn set_made(self, made: usize) {
        // SAFETY: as in `made`.
        unsafe { (*self.header()).made = made };
    }

    fn next(self) -> usize {
        // SAFETY: as in `made`.
        unsafe { (*self.header()).next }
    }

    fn set_next(self, next: usize) {
        // SAFETY: as in `made`.
        unsafe { (*self.header()).next = next };
    }

    /// How far in a block aligned to `align` starts.
    fn start(self, align: usize) -> usize {
        if align > ALIGN {
            return align;
        }
        // SAFETY: as in `made`.
        unsafe { (*self.header()).start }
    }

    /// A new reservation of `class`, its first `made` bytes with memory.
    fn new(class: usize, size: usize, align: usize) -> Option<Self> {
        /// Places a block starts at: the lines of a page but the header's.
        const STARTS: usize = os::PAGE / ALIGN - 1;
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let start = (NEXT.fetch_add(1, Relaxed) % STARTS + 1) * ALIGN;
        let made = end_of(if align > ALIGN { align } else { start }, size);
        // As long as a block of the class from the farthest start.
        let at = os::reserve_made(reserved(class), made, os::GRAIN);
        if at.is_null() {
            return None;
        }
        let block = Self(at.expose_provenance());
        // SAFETY: the start of the memory just made.
        unsafe {
            block.header().write(Header {
                next: 0,
                made,
                start,
            });
        }
        Some(block)
    }

    /// Makes the memory up to `end`; false if the system has none.
    fn make(self, end: usize) -> bool {
        let made = self.made();
        if end <= made {
            return true;
        }
        // SAFETY: inside the reservation: the block has room for its class.
        if !unsafe { os::commit((self.0 + made) as *mut u8, end - made) } {
            return false;
        }
        self.set_made(end);
        true
    }

    /// Gives the reservation, the caller's, back to the system; the bytes of
    /// memory it had.
    fn release(self, class: usize) -> usize {
        let made = self.made();
        // SAFETY: of `new` for this class, and nobody uses it.
        unsafe { os::release(self.0 as *mut u8, reserved(class), os::GRAIN) };
        made
    }
}

/// The addresses a block of `class` takes: its room, and a page for where
/// it starts.
const fn reserved(class: usize) -> usize {
    (large_size(class) + os::PAGE).next_multiple_of(os::GRAIN)
}

/// Where the memory of a block ends: `size` bytes from `start`.
fn end_of(start: usize, size: usize) -> usize {
    (start + size).next_multiple_of(os::PAGE)
}

/// The free blocks of a class: a list through their headers.
struct Free {
    head: usize,
    len: usize,
    /// By [`Step`], but for the last: the fewest blocks in the list since the
    /// last step of that kind, so that many nobody needed in the whole time.
    low: [usize; 2],
}

/// What makes the unused blocks go, each kind with its low-water mark: a step
/// that came just before another's does not make a block look unused.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Step {
    /// Once per decay period.
    Period,
    /// The limit is full.
    Room,
    /// Everything goes, used or not.
    All,
}

/// Blocks out of their list, linked.
struct Chain {
    head: usize,
    last: usize,
    len: usize,
    made: i64,
    /// All there were to take.
    whole: bool,
}

impl Free {
    const EMPTY: Self = Self {
        head: 0,
        len: 0,
        low: [0; 2],
    };

    fn push(&mut self, block: Block) {
        block.set_next(self.head);
        self.head = block.0;
        self.len += 1;
    }

    fn pop(&mut self) -> Option<Block> {
        if self.head == 0 {
            return None;
        }
        let block = Block(self.head);
        self.head = block.next();
        self.len -= 1;
        self.low = self.low.map(|low| low.min(self.len));
        Some(block)
    }

    /// Takes out the blocks the list kept the whole time since the last step
    /// of this kind, until their bytes have used up `most`. With all of them
    /// out the time starts again; else what is left is still unused.
    fn take_unused(&mut self, step: Step, most: &mut usize) -> Chain {
        let unused = self.low.get(step as usize).copied().unwrap_or(self.len);
        let mut chain = Chain {
            head: self.head,
            last: 0,
            len: 0,
            made: 0,
            whole: true,
        };
        while chain.len < unused && *most > 0 {
            let block = Block(self.head);
            let made = block.made();
            *most = most.saturating_sub(made);
            chain.made += made as i64;
            chain.last = block.0;
            chain.len += 1;
            self.head = block.next();
        }
        self.len -= chain.len;
        // The other kind's mark counts those gone no more.
        self.low = self.low.map(|low| low.saturating_sub(chain.len));
        chain.whole = chain.len == unused;
        if chain.whole
            && let Some(low) = self.low.get_mut(step as usize)
        {
            *low = self.len;
        }
        chain
    }

    fn push_chain(&mut self, chain: &Chain) {
        Block(chain.last).set_next(self.head);
        self.head = chain.head;
        self.len += chain.len;
    }
}

/// Parts the shared lists are split in: a thread gives to its own and goes to
/// the others only when that has no block of the class, so threads in a burst
/// do not queue on one lock.
const PARTS: usize = 16;

/// The part of the condemned blocks, past the threads'.
const CONDEMNED: usize = PARTS;

/// A list per class, on cache lines of its own.
#[repr(align(128))]
struct Part {
    lists: [Mutex<Free>; LARGE],
}

static PART: [Part; PARTS + 1] = [const {
    Part {
        lists: [const { Mutex::new(Free::EMPTY) }; LARGE],
    }
}; PARTS + 1];

/// Per class, the parts whose list has a block, changed under that list's
/// lock. Read without it, it may be a moment late: a take then misses a
/// block, as it would a moment earlier.
static HAS: [AtomicU32; LARGE] = [const { AtomicU32::new(0) }; LARGE];

const _: () = assert!(PARTS < 32);

/// Bytes of the limit that are taken: those of the blocks in the parts, and
/// the caches' credits.
static COUNTED: Padded<AtomicI64> = Padded(AtomicI64::new(0));

/// Counts `bytes` more, if they fit under `limit`.
fn count(bytes: i64, limit: i64) -> bool {
    let fits = COUNTED.0.fetch_add(bytes, Relaxed) + bytes <= limit;
    if !fits {
        uncount(bytes);
    }
    fits
}

fn uncount(bytes: i64) {
    COUNTED.0.fetch_sub(bytes, Relaxed);
}

/// Does `f` on the list of `class` in part `k` and marks whether it has a
/// block; `None` if its lock is given up on.
fn with_list<R>(k: usize, class: usize, f: impl FnOnce(&mut Free) -> R) -> Option<R> {
    let mut list = lock(&PART[k].lists[class])?;
    let had = list.len > 0;
    let out = f(&mut list);
    if had != (list.len > 0) {
        HAS[class].fetch_xor(1 << k, Relaxed);
    }
    Some(out)
}

/// The first block of the list of `class` in part `k`, held no more.
fn pop_part(k: usize, class: usize) -> Option<Block> {
    let block = with_list(k, class, Free::pop)??;
    uncount(block.made() as i64);
    Some(block)
}

fn has(class: usize, k: usize) -> bool {
    HAS[class].load(Relaxed) & 1 << k != 0
}

/// Threads with a cache of their own; past them a thread goes by the parts.
const CACHES: usize = 64;

/// A thread's cache. Its lists are its thread's; another comes in only to
/// condemn what is unused, or to take a block before the system is asked.
#[repr(align(128))]
struct Cache {
    /// A thread has it.
    taken: AtomicBool,
    lists: Biased<[Free; LARGE]>,
    /// Bytes of the blocks in it, changed by who is in `lists`.
    bytes: AtomicI64,
    /// Its part of [`COUNTED`], at least `bytes`, changed likewise.
    credit: AtomicI64,
}

static CACHE: [Cache; CACHES] = [const {
    Cache {
        taken: AtomicBool::new(false),
        lists: Biased::new([Free::EMPTY; LARGE]),
        bytes: AtomicI64::new(0),
        credit: AtomicI64::new(0),
    }
}; CACHES];

/// Per class, the caches that may have a block: set when one comes in,
/// cleared by another thread that finds none. A stale mark costs one look,
/// and the thread that takes its block and gives it back writes nothing here.
static CACHE_HAS: [AtomicU64; LARGE] = [const { AtomicU64::new(0) }; LARGE];

const _: () = assert!(CACHES <= 64);

/// The credit a cache asks for at a time, at least: small enough that all of
/// them leave most of `limit` to be used.
fn credit_step(limit: i64) -> i64 {
    limit / (8 * CACHES as i64)
}

impl Cache {
    /// Puts `block` in, if the cache has or gets the credit for it. Who calls
    /// is in `lists`, as below; `i` is the cache's number.
    fn push(&self, i: usize, class: usize, lists: &mut [Free; LARGE], block: Block) -> bool {
        let limit = limit_bytes();
        let bytes = self.bytes.load(Relaxed) + block.made() as i64;
        if bytes > limit / CACHE_SHARE as i64 {
            return false;
        }
        let more = bytes - self.credit.load(Relaxed);
        if more > 0 && !self.ask(more.max(credit_step(limit)), limit) && !self.ask(more, limit) {
            return false;
        }
        lists[class].push(block);
        self.bytes.store(bytes, Relaxed);
        if CACHE_HAS[class].load(Relaxed) & 1 << i == 0 {
            CACHE_HAS[class].fetch_or(1 << i, Relaxed);
        }
        true
    }

    /// Asks for `more` credit; false if the limit has none.
    fn ask(&self, more: i64, limit: i64) -> bool {
        let counted = count(more, limit);
        if counted {
            self.credit.store(self.credit.load(Relaxed) + more, Relaxed);
        }
        counted
    }

    fn pop(&self, class: usize, lists: &mut [Free; LARGE]) -> Option<Block> {
        let block = lists[class].pop()?;
        let bytes = self.bytes.load(Relaxed) - block.made() as i64;
        self.bytes.store(bytes, Relaxed);
        Some(block)
    }

    /// Gives up the credit the cache does not use.
    fn settle(&self) {
        let bytes = self.bytes.load(Relaxed);
        let idle = self.credit.load(Relaxed) - bytes;
        if idle != 0 {
            self.credit.store(bytes, Relaxed);
            uncount(idle);
        }
    }
}

/// The calling thread's dealings with the large blocks.
struct Mine {
    /// Its cache: a number, or one of the three below.
    cache: Cell<usize>,
    /// Its part, [`UNSET`] until its first large block.
    part: Cell<usize>,
}

/// Not looked for yet.
const UNSET: usize = usize::MAX;
/// None: the thread gave it up.
const NONE: usize = usize::MAX - 1;
/// None: every cache was taken when the thread first looked for one.
const REFUSED: usize = usize::MAX - 2;

thread_local! {
    static MINE: Mine = const {
        Mine {
            cache: Cell::new(UNSET),
            part: Cell::new(UNSET),
        }
    };
}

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

/// The cache the calling thread has, without looking for one.
fn my_cache_if_any() -> Option<(usize, &'static Cache)> {
    // None of the other three is a cache's number.
    let i = MINE.with(|m| m.cache.get());
    Some((i, CACHE.get(i)?))
}

/// The calling thread's cache, looked for at its first large block.
fn my_cache() -> Option<(usize, &'static Cache)> {
    if MINE.with(|m| m.cache.get()) == UNSET {
        look_for_cache();
    }
    my_cache_if_any()
}

#[cold]
fn look_for_cache() {
    let set = |i| MINE.with(|m| m.cache.set(i));
    set(NONE);
    // One taken after the thread's end would be nobody's to give up.
    if !slab::watch_end() {
        return;
    }
    let free = (0..CACHES).find(|&i| {
        CACHE[i]
            .taken
            .compare_exchange(false, true, Acquire, Relaxed)
            .is_ok()
    });
    match free {
        Some(i) if CACHE[i].lists.adopt() => set(i),
        // One whose lock is not given back stays taken: the next thread
        // passes it over.
        Some(_) => {}
        None => {
            REFUSED_THREADS.fetch_add(1, Relaxed);
            set(REFUSED);
        }
    }
}

/// The calling thread gives its cache up: its blocks go to the parts (or back
/// to the system past the limit), and the cache to the next thread.
pub(crate) fn leave_cache() {
    let Some((i, cache)) = my_cache_if_any() else {
        // One refused a cache stays so, and its takes stay counted.
        MINE.with(|m| {
            if m.cache.get() == UNSET {
                m.cache.set(NONE);
            }
        });
        return;
    };
    MINE.with(|m| m.cache.set(NONE));
    for (class, caches) in CACHE_HAS.iter().enumerate() {
        if caches.load(Relaxed) & 1 << i == 0 {
            continue;
        }
        // One by one: no lock of the cache is held while a part's is taken.
        // SAFETY: the calling thread had this cache, and has it still.
        while let Some(Some(block)) = unsafe { cache.lists.own(|lists| cache.pop(class, lists)) } {
            // Its credit first: else the limit would count it twice.
            // SAFETY: as above.
            unsafe { cache.lists.own(|_| cache.settle()) };
            give_shared(block, class);
        }
        // Not if another stayed in there: the mark is how what is left is found.
        // SAFETY: as above.
        if unsafe { cache.lists.own(|lists| lists[class].len == 0) } == Some(true) {
            caches.fetch_and(!(1 << i), Relaxed);
        }
    }
    // SAFETY: as above.
    unsafe { cache.lists.own(|_| cache.settle()) };
    cache.taken.store(false, Release);
}

/// The calling thread's part, given in turn.
fn my_part() -> usize {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    MINE.with(|m| {
        if m.part.get() == UNSET {
            m.part.set(NEXT.fetch_add(1, Relaxed) % PARTS);
        }
        m.part.get()
    })
}

/// Blocks the system made.
static FRESH: AtomicU64 = AtomicU64::new(0);

pub(crate) fn made_anew() -> u64 {
    FRESH.load(Relaxed)
}

/// A held block of `class`, if there is one: from the calling thread's cache,
/// else the parts, its own first, else the other threads' caches, else the
/// condemned.
fn take_held(class: usize) -> Option<Block> {
    let own = my_cache();
    if let Some((_, cache)) = own {
        // SAFETY: the calling thread's cache; `pop` touches the lists only.
        let block = unsafe { cache.lists.own(|lists| cache.pop(class, lists)) }.flatten();
        if block.is_some() {
            return block;
        }
    } else if MINE.with(|m| m.cache.get()) == REFUSED {
        UNCACHED_TAKES.fetch_add(1, Relaxed);
    }
    let first = my_part();
    (0..PARTS)
        .map(|k| (first + k) % PARTS)
        .filter(|k| has(class, *k))
        .find_map(|k| pop_part(k, class))
        .or_else(|| take_cached(class, own.map_or(0, |(i, _)| 1 << i)))
        .or_else(|| {
            has(class, CONDEMNED)
                .then(|| pop_part(CONDEMNED, class))
                .flatten()
        })
}

/// A block from the caches of other threads (not `own`, a bit), so one that
/// a thread freed is not made again for another.
fn take_cached(class: usize, own: u64) -> Option<Block> {
    bits(CACHE_HAS[class].load(Relaxed) & !own).find_map(|i| {
        let cache = &CACHE[i];
        // Marked still, with its only block out: to look would cost its
        // thread its quick way in.
        if cache.bytes.load(Relaxed) == 0 {
            return None;
        }
        cache
            .lists
            .remote(|lists| {
                let block = cache.pop(class, lists);
                if block.is_none() {
                    CACHE_HAS[class].fetch_and(!(1 << i), Relaxed);
                }
                block
            })
            .flatten()
    })
}

/// A block of `class` for `size` bytes aligned to `align`, zeroed if
/// `zeroed`; null if the system has no memory.
#[inline(never)]
pub(crate) fn alloc(class: usize, size: usize, align: usize, zeroed: bool) -> *mut u8 {
    decay::turn();
    let held = take_held(class).and_then(|block| {
        if block.make(end_of(block.start(align), size)) {
            return Some(block);
        }
        // Without memory to make it whole it goes, and a new one is tried.
        block.release(class);
        None
    });
    let dirty = held.is_some();
    let block = held.or_else(|| {
        FRESH.fetch_add(1, Relaxed);
        decay::or_relieve(|| Block::new(class, size, align))
    });
    let Some(block) = block else {
        return std::ptr::null_mut();
    };
    let start = block.start(align);
    slab::note_rounding((end_of(start, size) - size) as i64);
    let at = (block.0 + start) as *mut u8;
    if dirty && zeroed {
        // SAFETY: the block is the caller's, with memory for `size` bytes.
        unsafe { at.write_bytes(0, size) };
    }
    at
}

/// Gives back the block at `at`, of `class` and `size` bytes.
///
/// # Safety
/// It came from [`alloc`] with these numbers (or grew to them by
/// [`resize`]) and nothing uses it any more.
#[inline(never)]
pub(crate) unsafe fn free(at: *mut u8, class: usize, size: usize) {
    decay::turn();
    let block = Block::of(at);
    slab::note_rounding(-((end_of(at.addr() - block.0, size) - size) as i64));
    if let Some((i, cache)) = my_cache() {
        // What it does not take may need the credit it does not use.
        // SAFETY: the calling thread's cache; `push` touches the lists only.
        let kept = unsafe {
            cache.lists.own(|lists| {
                let kept = cache.push(i, class, lists, block);
                if !kept {
                    cache.settle();
                }
                kept
            })
        };
        if kept == Some(true) {
            return;
        }
    }
    give_shared(block, class);
}

/// Makes the block at `at`, of `old` bytes, good for `new` of the same class
/// where it is; false if the system has no memory.
///
/// # Safety
/// As [`free`], but the block is the caller's and stays so.
pub(crate) unsafe fn resize(at: *mut u8, old: usize, new: usize) -> bool {
    let block = Block::of(at);
    let start = at.addr() - block.0;
    if !block.make(end_of(start, new)) {
        return false;
    }
    let rounding = |size| (end_of(start, size) - size) as i64;
    slab::note_rounding(rounding(new) - rounding(old));
    true
}

/// Holds `block`, the caller's, in the calling thread's part; past the limit,
/// with nothing unused to make room, it goes back to the system.
fn give_shared(block: Block, class: usize) {
    let made = block.made() as i64;
    if count_with_room(made, limit_bytes()) {
        if with_list(my_part(), class, |list| list.push(block)).is_some() {
            return;
        }
        // The list is not to be had.
        uncount(made);
    }
    block.release(class);
}

/// [`count`], once what is the least use has made room, if need be.
fn count_with_room(bytes: i64, limit: i64) -> bool {
    let count = || count(bytes, limit);
    if count() {
        return true;
    }
    // One that can never fit asks for no room.
    if bytes > limit {
        return false;
    }
    let release_over = || {
        let over = COUNTED.0.load(Relaxed) + bytes - limit;
        release_condemned(&mut { over.max(0) as usize });
    };
    release_over();
    if count() {
        return true;
    }
    if decay::credit_is_due() {
        settle_caches();
        if count() {
            return true;
        }
    }
    if !decay::room_is_due() {
        return false;
    }
    make_room(limit, bytes);
    release_over();
    count()
}

/// The caches give up the credit they do not use: it may be of threads that
/// wait. All of them, also if less would do now: the next time is far.
#[cold]
fn settle_caches() {
    for cache in &CACHE {
        if cache.credit.load(Relaxed) != cache.bytes.load(Relaxed) {
            // Skipped this time if its thread is in it.
            cache.lists.try_remote(|_| cache.settle());
        }
    }
}

/// With the limit full, blocks unused since the last time are condemned up to
/// this share of it, or the size of the one that asks if that is more: so two
/// phases of a program that take turns do not empty each other.
const ROOM_SHARE: i64 = 8;

/// The limit turned a block of `made` bytes away: condemns what nobody took
/// since the last time, so the blocks of what is past leave their place to
/// those of what runs now.
#[cold]
fn make_room(limit: i64, made: i64) {
    let mut most = made.max(limit / ROOM_SHARE) as usize;
    for list in 0..LISTS {
        if most == 0 {
            break;
        }
        condemn(list, Step::Room, &mut most);
    }
}

/// What [`condemn`] goes through: the lists of the parts, then the caches'.
pub(crate) const LISTS: usize = (PARTS + CACHES) * LARGE;

/// Moves the blocks that list number `list` kept unused since the last step of
/// this kind to the condemned, until their bytes have used up `most`; whether
/// there are no more: the list's time has started again, and to look at it
/// again in the same step would take what is in use. Nothing is given back to
/// the system here.
pub(crate) fn condemn(list: usize, step: Step, most: &mut usize) -> bool {
    let (class, chain) = if let Some(list) = list.checked_sub(PARTS * LARGE) {
        let (i, class) = (list / LARGE, list % LARGE);
        if CACHE_HAS[class].load(Relaxed) & 1 << i == 0 {
            return true;
        }
        let cache = &CACHE[i];
        let take = |lists: &mut [Free; LARGE]| {
            let chain = lists[class].take_unused(step, most);
            // Their part of the credit goes with them: the count is the same.
            for count in [&cache.bytes, &cache.credit] {
                count.store(count.load(Relaxed) - chain.made, Relaxed);
            }
            if lists[class].len == 0 {
                CACHE_HAS[class].fetch_and(!(1 << i), Relaxed);
            }
            chain
        };
        // Skipped this time if its thread is in it, unless all has to go.
        let chain = match step {
            Step::All => cache.lists.remote(take),
            _ => cache.lists.try_remote(take),
        };
        (class, chain)
    } else {
        let (k, class) = (list % PARTS, list / PARTS);
        if !has(class, k) {
            return true;
        }
        let chain = with_list(k, class, |list| list.take_unused(step, most));
        (class, chain)
    };
    let Some(chain) = chain else {
        return true;
    };
    if chain.len > 0 && with_list(CONDEMNED, class, |list| list.push_chain(&chain)).is_none() {
        // That list is not to be had: they go at once.
        let mut list = Free::EMPTY;
        list.push_chain(&chain);
        while let Some(block) = list.pop() {
            uncount(block.release(class) as i64);
        }
    }
    chain.whole
}

/// The memory given back at a time, at most: what the system takes about
/// ten microseconds for.
pub(crate) const PIECE: usize = 256 << 10;

/// Gives memory of the condemned blocks back to the system until `most` bytes
/// are used up or there are none, the end of a long block first.
pub(crate) fn release_condemned(most: &mut usize) {
    for class in 0..LARGE {
        while *most > 0 && has(class, CONDEMNED) {
            let Some(Some(block)) = with_list(CONDEMNED, class, Free::pop) else {
                break;
            };
            let made = block.made();
            let left = made
                .saturating_sub(PIECE.max(*most))
                .next_multiple_of(os::GRAIN);
            // The header stays: what is left is at least a grain, or none.
            // SAFETY: the block is the caller's, and the range in whole grains
            // inside its reservation, which is in grains too.
            let cut = left > 0
                && unsafe {
                    let end = made.next_multiple_of(os::GRAIN);
                    os::decommit((block.0 + left) as *mut u8, end - left)
                };
            let mut gone = made;
            if cut {
                block.set_made(left);
                if with_list(CONDEMNED, class, |list| list.push(block)).is_some() {
                    gone = made - left;
                } else {
                    block.release(class);
                }
            } else {
                block.release(class);
            }
            uncount(gone as i64);
            *most = most.saturating_sub(gone);
        }
    }
}

/// Bytes of the large blocks held free: [`held`](crate::held) without the
/// pages of the smaller ones.
#[must_use]
pub fn held_large() -> u64 {
    // Of the caches' credits only what is used.
    let idle: i64 = CACHE
        .iter()
        .map(|c| c.credit.load(Relaxed) - c.bytes.load(Relaxed))
        .sum();
    u64::try_from(COUNTED.0.load(Relaxed) - idle).unwrap_or(0)
}

/// Gives every large block held free back to the system.
pub fn release() {
    if crate::exit::exiting() {
        return;
    }
    for list in 0..LISTS {
        condemn(list, Step::All, &mut { usize::MAX });
    }
    release_condemned(&mut { usize::MAX });
}

/// Takes every lock of the large blocks, for the time of a `fork`.
#[cfg(all(unix, not(miri)))]
pub(crate) fn shut() {
    for cache in &CACHE {
        cache.lists.shut();
    }
    for part in &PART {
        part.lists.iter().for_each(Mutex::shut);
    }
}

/// The threads that had a cache are gone.
#[cfg(all(unix, not(miri)))]
pub(crate) fn forget_owners() {
    for cache in &CACHE {
        cache.lists.forget_owner();
    }
}

/// Gives the locks back.
///
/// # Safety
/// As [`Mutex::open`], after [`shut`].
#[cfg(all(unix, not(miri)))]
pub(crate) unsafe fn open() {
    // SAFETY: by the caller.
    unsafe {
        for part in &PART {
            part.lists.iter().for_each(|list| list.open());
        }
        for cache in &CACHE {
            cache.lists.open();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;

    use super::*;
    use crate::class::Class;

    // The tests run side by side on one set of lists: each takes blocks of a
    // class no other does.

    fn class(size: usize) -> usize {
        match Class::of(size, 8) {
            Class::Large(class) => class,
            other => panic!("{size}: {other:?}"),
        }
    }

    fn take(size: usize) -> usize {
        let at = alloc(class(size), size, 8, false);
        assert!(!at.is_null());
        // SAFETY: a block of `size` bytes just taken.
        unsafe {
            at.write(1);
            at.add(size - 1).write(1);
        }
        at as usize
    }

    fn give(at: usize, size: usize) {
        // SAFETY: taken by a test with this size, and not used any more.
        unsafe { free(at as *mut u8, class(size), size) };
    }

    /// Storms of takes and gives of blocks of `size` on eight threads, each
    /// told when it starts and ends.
    fn storm(size: usize, start: fn(), end: fn(usize)) {
        // Joined one by one: the end of a scope does not wait for the
        // threads' destructors, where a cache is given up.
        let threads: Vec<_> = (0..8)
            .map(|t| {
                std::thread::spawn(move || {
                    start();
                    for round in 0..if cfg!(miri) { 6 } else { 200 } {
                        let out: Vec<usize> =
                            (0..1 + (t + round) % 3).map(|_| take(size)).collect();
                        out.into_iter().for_each(|at| give(at, size));
                    }
                    end(class(size));
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
    }

    /// Requirement: after takes and gives on many threads at once the marks
    /// of the parts say which lists have a block.
    #[test]
    fn the_marks_agree_with_the_lists_after_a_storm() {
        const SIZE: usize = 5 << 20;
        storm(SIZE, leave_cache, |_| {});
        let c = class(SIZE);
        for (k, part) in PART[..PARTS].iter().enumerate() {
            let len = lock(&part.lists[c]).unwrap().len;
            assert_eq!(has(c, k), len > 0, "part {k}: {len} blocks");
        }
    }

    /// Requirement: a cache with a block is marked, also after a storm, and
    /// none is when the threads have ended.
    #[test]
    fn a_cache_with_a_block_is_marked() {
        const SIZE: usize = 1_200_000;
        storm(
            SIZE,
            || {},
            |c| {
                let (i, cache) = my_cache().expect("a cache");
                let len = cache.lists.remote(|lists| lists[c].len).unwrap();
                assert!(len == 0 || CACHE_HAS[c].load(Relaxed) & 1 << i != 0);
            },
        );
        assert_eq!(CACHE_HAS[class(SIZE)].load(Relaxed), 0);
    }

    /// Requirement: a block freed and taken again on one thread stays in its
    /// cache, and the parts never see it.
    #[test]
    fn a_thread_takes_its_freed_blocks_from_its_cache() {
        const SIZE: usize = 2_000_000;
        std::thread::spawn(|| {
            let first = take(SIZE);
            give(first, SIZE);
            for _ in 0..if cfg!(miri) { 20 } else { 1000 } {
                assert_eq!(take(SIZE), first, "not taken again");
                give(first, SIZE);
                assert_eq!(HAS[class(SIZE)].load(Relaxed), 0);
            }
        })
        .join()
        .unwrap();
    }

    /// Requirement: when a thread ends, the blocks of its cache go to the
    /// parts, where every thread finds them.
    #[test]
    fn an_ended_threads_cache_goes_to_the_parts() {
        const SIZE: usize = 1_000_000;
        let c = class(SIZE);
        let at = std::thread::spawn(move || {
            let at = take(SIZE);
            give(at, SIZE);
            let (i, _) = my_cache().expect("a cache");
            assert_ne!(CACHE_HAS[c].load(Relaxed) & 1 << i, 0, "not in its cache");
            at
        })
        .join()
        .unwrap();
        assert_eq!(CACHE_HAS[c].load(Relaxed), 0, "still in a cache");
        assert_ne!(HAS[c].load(Relaxed), 0, "not in the parts");
        let next = std::thread::spawn(|| {
            leave_cache();
            let at = take(SIZE);
            give(at, SIZE);
            at
        });
        assert_eq!(next.join().unwrap(), at);
    }

    /// Requirement: a block in a live thread's cache is taken by another
    /// thread before the system is asked for one.
    #[test]
    fn another_threads_cached_block_is_taken_before_a_fresh_one() {
        const SIZE: usize = 1_500_000;
        let (done, wait) = mpsc::channel::<()>();
        let (tell, told) = mpsc::channel::<usize>();
        let holder = std::thread::spawn(move || {
            let at = take(SIZE);
            give(at, SIZE);
            tell.send(at).unwrap();
            wait.recv().unwrap();
        });
        let cached = told.recv().unwrap();
        let taken = std::thread::spawn(|| {
            let at = take(SIZE);
            give(at, SIZE);
            at
        });
        assert_eq!(taken.join().unwrap(), cached);
        done.send(()).unwrap();
        holder.join().unwrap();
    }

    /// Requirement: a cache emptied by another while its thread is giving it
    /// up counts every block once: its bytes never go below zero, nor over
    /// its credit.
    #[test]
    fn a_cache_emptied_at_its_threads_end_counts_each_block_once() {
        const SIZE: usize = 40_000;
        for _ in 0..if cfg!(miri) { 3 } else { 500 } {
            let (tell, told) = mpsc::channel::<usize>();
            let thread = std::thread::spawn(move || {
                let out: Vec<usize> = (0..64).map(|_| take(SIZE)).collect();
                out.into_iter().for_each(|at| give(at, SIZE));
                tell.send(my_cache().expect("a cache").0).unwrap();
                leave_cache();
            });
            let cache = &CACHE[told.recv().unwrap()];
            while !thread.is_finished() {
                while let Some(at) = take_cached(class(SIZE), 0) {
                    at.release(class(SIZE));
                }
                let (bytes, credit) = cache
                    .lists
                    .remote(|_| (cache.bytes.load(Relaxed), cache.credit.load(Relaxed)))
                    .unwrap();
                assert!((0..=credit).contains(&bytes), "{bytes} of {credit}");
            }
            thread.join().unwrap();
        }
    }

    /// Requirement: a block that a thread could not take out of its cache at its
    /// end, with another in there for long, is still found. Elsewhere it waits
    /// for the other as long as it takes, and leaves none.
    #[test]
    #[cfg(all(windows, not(miri)))]
    fn a_block_left_in_a_cache_is_found() {
        const SIZE: usize = 3_000_000;
        // Not the first one free, which the threads of other tests go to.
        const LAST: &Cache = &CACHE[CACHES - 1];
        let (tell, told) = mpsc::channel::<()>();
        let (end, wait) = mpsc::channel::<()>();
        let thread = std::thread::spawn(move || {
            assert!(!LAST.taken.swap(true, Acquire) && LAST.lists.adopt());
            MINE.with(|m| m.cache.set(CACHES - 1));
            // More than the other tests' threads take meanwhile.
            let out = [(); 8].map(|()| take(SIZE));
            out.into_iter().for_each(|at| give(at, SIZE));
            tell.send(()).unwrap();
            wait.recv().unwrap();
        });
        told.recv().unwrap();
        let c = class(SIZE);
        // In there until the thread is gone.
        let (left, marked) = LAST
            .lists
            .remote(|lists| {
                end.send(()).unwrap();
                thread.join().unwrap();
                let marked = CACHE_HAS[c].load(Relaxed) & 1 << (CACHES - 1) != 0;
                (lists[c].len, marked)
            })
            .unwrap();
        assert!(left > 0, "none left to find");
        assert!(marked, "{left} blocks lost");
    }

    /// Requirement: to give everything back waits for a thread that is in its
    /// cache, and does not pass it over.
    #[test]
    fn a_release_waits_for_a_thread_in_its_cache() {
        const SIZE: usize = 45_000;
        let c = class(SIZE);
        let (tell, told) = mpsc::channel::<usize>();
        let (done, wait) = mpsc::channel::<()>();
        let thread = std::thread::spawn(move || {
            give(take(SIZE), SIZE);
            let (i, cache) = my_cache().expect("a cache");
            // SAFETY: the calling thread's cache, not used in here.
            unsafe {
                cache.lists.own(|_| {
                    tell.send(i).unwrap();
                    std::thread::sleep(std::time::Duration::from_millis(50));
                });
            }
            wait.recv().unwrap();
        });
        let i = told.recv().unwrap();
        condemn((PARTS + i) * LARGE + c, Step::All, &mut { usize::MAX });
        let left = CACHE[i].lists.remote(|lists| lists[c].len).unwrap();
        assert_eq!(left, 0, "passed over");
        done.send(()).unwrap();
        thread.join().unwrap();
    }

    /// Requirement: a block taken again for a smaller size keeps its pages
    /// and is counted with all of them; for a larger one it gets the others.
    #[test]
    fn a_block_counts_every_page_made() {
        const BIG: usize = 7 << 20;
        const SMALL: usize = (6 << 20) + 5000;
        assert_eq!(class(BIG), class(SMALL));
        std::thread::spawn(|| {
            let at = take(SMALL);
            let block = Block::of(at as *mut u8);
            assert_eq!(block.made(), end_of(at - block.0, SMALL));
            give(at, SMALL);
            assert_eq!(take(BIG), at, "not taken again");
            let all = end_of(at - block.0, BIG);
            assert_eq!(block.made(), all);
            give(at, BIG);
            assert_eq!(take(SMALL), at, "not taken again");
            assert_eq!(block.made(), all, "pages made and not counted");
            // Grown where it is, it keeps what it had and counts the same.
            // SAFETY: the block just taken, of `SMALL` bytes.
            assert!(unsafe { resize(at as *mut u8, SMALL, BIG) });
            assert_eq!(block.made(), all);
            give(at, BIG);
        })
        .join()
        .unwrap();
    }

    /// Requirement: blocks taken one after the other start at different
    /// lines of a page, all of them aligned to one, with room for their size
    /// whatever the alignment asked for.
    #[test]
    fn blocks_start_at_different_lines() {
        const SIZE: usize = 10 << 20;
        let out: Vec<usize> = (0..8).map(|_| take(SIZE)).collect();
        let mut starts: Vec<usize> = out.iter().map(|at| at % os::PAGE).collect();
        assert!(starts.iter().all(|s| s.is_multiple_of(ALIGN)));
        starts.sort_unstable();
        starts.dedup();
        assert!(starts.len() >= 6, "{starts:?}");
        out.into_iter().for_each(|at| give(at, SIZE));

        for align in [128, 4096, os::GRAIN / 2] {
            let Class::Large(c) = Class::of(SIZE, align) else {
                panic!("not a large block");
            };
            let at = alloc(c, SIZE, align, true);
            assert!(at.addr().is_multiple_of(align));
            // SAFETY: the block just taken, of `SIZE` bytes.
            unsafe {
                assert_eq!((at.read(), at.add(SIZE - 1).read()), (0, 0));
                at.add(SIZE - 1).write(1);
                free(at, c, SIZE);
            }
        }
    }

    /// Requirement: a condemned block goes back to the system a piece at a
    /// time, its end first, and one taken in between is whole again.
    #[test]
    #[cfg(not(miri))]
    fn a_condemned_block_goes_a_piece_at_a_time() {
        const SIZE: usize = 13 << 20;
        let c = class(SIZE);
        std::thread::spawn(move || {
            leave_cache();
            let at = take(SIZE);
            // SAFETY: the block just taken, of `SIZE` bytes.
            unsafe { (at as *mut u8).write_bytes(1, SIZE) };
            let block = Block::of(at as *mut u8);
            give(at, SIZE);
            let all = block.made();
            let list = my_part() + c * PARTS;
            // The first only looks: just given back, it is not unused.
            condemn(list, Step::Period, &mut { usize::MAX });
            assert!(!has(c, CONDEMNED));
            condemn(list, Step::Period, &mut { usize::MAX });
            assert!(has(c, CONDEMNED) && !has(c, my_part()));
            // Other tests' blocks may be there too: until this one's turn.
            while block.made() == all {
                release_condemned(&mut 1);
            }
            let left = block.made();
            assert!(
                (all - PIECE - os::GRAIN..all).contains(&left),
                "{left} of {all}"
            );
            assert_eq!(take(SIZE), at, "a fresh block though one was left");
            assert_eq!(block.made(), end_of(at - block.0, SIZE));
            // SAFETY: the block just taken, of `SIZE` bytes.
            unsafe { (at as *mut u8).write_bytes(2, SIZE) };
            give(at, SIZE);
        })
        .join()
        .unwrap();
    }

    /// Requirement: with the list of the condemned not to be had, what would go
    /// there goes back to the system at once and is not counted any more.
    #[test]
    #[cfg(all(windows, not(miri)))]
    fn what_cannot_be_condemned_goes_at_once() {
        const SIZE: usize = 60 << 20;
        let c = class(SIZE);
        std::thread::spawn(move || {
            leave_cache();
            let at = take(SIZE);
            let list = my_part() + c * PARTS;
            give(at, SIZE);
            assert!(condemn(list, Step::Period, &mut { usize::MAX }));
            let _gone = lock(&PART[CONDEMNED].lists[c]).unwrap();
            // Waited for here, so that little goes on between the two counts.
            assert!(with_list(CONDEMNED, c, |_| {}).is_none());
            let held = COUNTED.0.load(Relaxed);
            assert!(condemn(list, Step::Period, &mut { usize::MAX }));
            assert!(!has(c, my_part()));
            // Its addresses are nobody's: no memory is to be had there. (Far
            // from its start, where another test's block may be by now.)
            // SAFETY: nothing is there to be touched.
            assert!(!unsafe { os::commit((at + SIZE / 2) as *mut u8, 1) });
            // The other tests hold less than this one gave up.
            assert!(COUNTED.0.load(Relaxed) < held);
        })
        .join()
        .unwrap();
    }

    /// A list of `n` blocks with nothing made, and their headers.
    fn list_of(headers: &mut [Header]) -> Free {
        let mut free = Free::EMPTY;
        for header in headers {
            free.push(Block(std::ptr::from_mut(header).expose_provenance()));
        }
        free
    }

    fn headers(n: usize) -> Vec<Header> {
        (0..n)
            .map(|_| Header {
                next: 0,
                made: 0,
                start: ALIGN,
            })
            .collect()
    }

    /// Requirement: a step for room and a step of the period each take only
    /// what was unused since the last step of their own kind.
    #[test]
    fn each_kind_of_step_has_its_own_mark() {
        let mut blocks = headers(3);
        let mut free = list_of(&mut blocks);
        let mut unused = |step| free.take_unused(step, &mut { usize::MAX }).len;
        assert_eq!(unused(Step::Period), 0);
        assert_eq!(unused(Step::Room), 0, "another kind's mark was used");
        assert_eq!(unused(Step::Room), 3);
        assert_eq!(unused(Step::Period), 0, "more than the list holds");
    }

    /// Requirement: a block one step took as unused is not counted unused
    /// again by the other: the two never take, between them, more than what
    /// stayed unused.
    #[test]
    fn a_block_taken_by_one_step_is_not_counted_by_the_other() {
        let mut blocks = headers(10);
        let mut free = list_of(&mut blocks);
        // `n` taken and given back at once: `n` used.
        let used = |free: &mut Free, n: usize| {
            let taken: Vec<Block> = (0..n).map(|_| free.pop().unwrap()).collect();
            taken.into_iter().for_each(|block| free.push(block));
        };
        let unused = |free: &mut Free, step| free.take_unused(step, &mut { usize::MAX }).len;
        unused(&mut free, Step::Period);
        used(&mut free, 8);
        unused(&mut free, Step::Room);
        used(&mut free, 5);
        // Five unused for the room's mark, two of them all along the period.
        assert_eq!(unused(&mut free, Step::Room), 5);
        assert_eq!(unused(&mut free, Step::Period), 0, "counted unused twice");
        assert_eq!(free.len, 5);
    }

    /// Requirement: a step told to stop goes on later from where it was.
    #[test]
    fn a_step_cut_short_goes_on() {
        let mut blocks = headers(4);
        blocks.iter_mut().for_each(|b| b.made = 100);
        let mut free = list_of(&mut blocks);
        free.take_unused(Step::Period, &mut { usize::MAX });
        assert_eq!(free.take_unused(Step::Period, &mut { 150 }).len, 2);
        assert_eq!(free.take_unused(Step::Period, &mut { usize::MAX }).len, 2);
    }

    /// Requirement: unless set, the limit is a `HOLD_SHARE`th of the memory
    /// the process may use, between the floor and the ceiling.
    #[test]
    fn the_limit_follows_the_machine() {
        let expected = crate::memory::physical_bytes().map_or(HOLD_LIMIT, |p| {
            (p / HOLD_SHARE).clamp(HOLD_FLOOR, HOLD_LIMIT)
        });
        assert_eq!(hold_limit(), expected);
    }
}
