//! Blocks from 64 KiB to 256 MiB, held when free: taking one again costs no
//! page made anew.
//!
//! - A free block goes first to its thread's cache (a list per class that only
//!   that thread uses), up to [`CACHE_SHARE`] of the limit; past it, or on a
//!   thread with no cache, to the regions ([`crate::span`]), where it is one
//!   with the free memory next to it and serves blocks of any size. A take
//!   looks in its cache and in the regions; a cache that holds more than
//!   [`CACHE_KEPT`] with nothing of the class goes there too; then come the
//!   other threads' caches, for a block from [`GATHER`] up all that the full ones
//!   hold, and only then the system, which adds what is missing to the free run
//!   that has the most memory.
//! - Blocks that another thread took, or of another's part, do not stay long: a
//!   cache keeps [`FOREIGN_KEPT`] of them.
//! - The memory held is at most [`hold_limit`] bytes. A cache has a credit:
//!   bytes of the limit that are its own, full or not, so that a thread that
//!   takes and gives in turn writes nothing that others read.
//! - What nobody took for a while is *condemned*: it goes back to the system a
//!   piece at a time, as the limit asks for room or as a decay goes on
//!   ([`crate::decay`]). Until then a take may still have it.
//!
//! A block starts a varying number of cache lines into its first page: blocks
//! that all started at a page's first byte would compete for the same few
//! lines of the cache when a program reads several together.

use std::cell::Cell;
use std::sync::atomic::{
    AtomicBool, AtomicI64, AtomicU64, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};

use crate::bias::Biased;
use crate::class::{ALIGN, LARGE, large_size};
use crate::marks::{Marks, Step};
use crate::segment::bits;
use crate::span::{self, PARTS, Run};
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

/// Bytes a thread's cache keeps when it has no block of the class asked for:
/// past them what it holds goes to the regions, to serve the other sizes.
const CACHE_KEPT: i64 = 6 << 20;

/// Bytes of blocks that other threads took a cache keeps: past them all it
/// holds goes to the regions. A thread that only gives back what another takes
/// would keep from it all the memory a cache may hold.
const FOREIGN_KEPT: i64 = 1 << 20;

/// From this many grains on (1 MiB), a block for which no free run has the memory
/// has the full caches of all threads emptied before the system makes any: that
/// costs microseconds, and the pages of such a block hundreds.
const GATHER: usize = 16;

/// The memory of small pages that goes back for such a block, at most: the take
/// waits for it, a quarter of a millisecond.
const SWAPPED: usize = 16 * PIECE;

/// The start of a run, before its block.
#[repr(C)]
struct Header {
    /// The next block of the list it is in.
    next: usize,
    /// Its bytes with memory, from its start to the first page without.
    made: usize,
    /// All that have some: there may be more past that page.
    warm: usize,
    /// Where its region is.
    region: usize,
    grains: usize,
    /// How far in its block starts, unless an alignment says otherwise.
    start: usize,
    /// Whose it is: see [`taker_of`].
    taker: usize,
    /// In a cache: it is not that thread's.
    foreign: bool,
}

const _: () = assert!(size_of::<Header>() <= ALIGN);

/// A run with a header, by its address: the caller's, or in a list whose lock
/// the caller holds.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Block(usize);

impl Block {
    /// The run of the block at `at`: they are aligned to a grain, and a block
    /// starts in the first one, past its first byte, or at the end of it.
    fn of(at: *mut u8) -> Self {
        Self((at.addr() - 1) & !(os::GRAIN - 1))
    }

    /// A block in `run`, the caller's, good for the bytes `start .. end`,
    /// zeroed or not; `None`, and the run given back, if the system has no
    /// memory for it.
    fn new(run: Run, start: usize, end: usize, zeroed: bool) -> Option<Self> {
        let Some(made) = run.fill(run.made(), start, end, zeroed) else {
            give_run(run);
            return None;
        };
        let block = Self(run.start());
        // SAFETY: the start of the run, with memory.
        unsafe {
            block.header().write(Header {
                next: 0,
                made,
                warm: run.warm(),
                region: run.region(),
                grains: run.grains(),
                start: start_of(run.start(), ALIGN),
                taker: taker_of(&run),
                foreign: false,
            });
        }
        Some(block)
    }

    /// Makes it good for the bytes `start .. end`, as `new`; false if the
    /// system has no memory for it.
    fn make(self, start: usize, end: usize, zeroed: bool) -> bool {
        let made = self.made();
        if made >= end && !zeroed {
            return true;
        }
        let run = self.run();
        let Some(all) = run.fill(made, start, end, zeroed) else {
            return false;
        };
        if made < end {
            self.set(all, run);
        }
        true
    }

    /// From now on it is `run`, with memory up to `made`.
    fn set(self, made: usize, run: Run) {
        // SAFETY: as in `made`.
        unsafe {
            (*self.header()).made = made;
            (*self.header()).warm = run.warm();
            (*self.header()).grains = run.grains();
        }
    }

    /// The whole of it.
    fn run(self) -> Run {
        // SAFETY: as in `made`.
        let (region, grains) = unsafe { ((*self.header()).region, (*self.header()).grains) };
        Run::of(region, self.0, grains)
    }

    fn header(self) -> *mut Header {
        self.0 as *mut Header
    }

    fn made(self) -> usize {
        // SAFETY: see [`Block`]: its header is written before it is shared.
        unsafe { (*self.header()).made }
    }

    fn warm(self) -> i64 {
        // SAFETY: as in `made`.
        unsafe { (*self.header()).warm as i64 }
    }

    /// Its bytes with memory if another thread took it, else 0.
    fn foreign(self) -> i64 {
        // SAFETY: as in `made`.
        if unsafe { (*self.header()).foreign } {
            self.warm()
        } else {
            0
        }
    }

    /// The calling thread has it now.
    fn set_taker(self) {
        // SAFETY: as in `made`.
        unsafe { (*self.header()).taker = taker_of(&self.run()) };
    }

    /// Says, of a block that goes in the cache number `mine`, whether it is
    /// another thread's.
    fn mark_foreign(self, mine: usize) -> bool {
        // SAFETY: as in `made`.
        unsafe {
            let foreign = (*self.header()).taker != mine;
            (*self.header()).foreign = foreign;
            foreign
        }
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
}

/// How far in the run at `at` a block aligned to `align` starts: one of the
/// lines of a page but the header's, unless the alignment says otherwise.
fn start_of(at: usize, align: usize) -> usize {
    /// A prime, so that runs of any length one after the other differ.
    const STARTS: usize = 61;
    const _: () = assert!(STARTS * ALIGN <= FARTHEST);
    if align > ALIGN {
        align
    } else {
        (at / os::GRAIN % STARTS + 1) * ALIGN
    }
}

/// The last line of a page: no block that is not more aligned starts past it.
const FARTHEST: usize = os::PAGE - ALIGN;

/// The grains of a block of `class`: its room, and a page for where it starts.
const fn grains(class: usize) -> usize {
    (large_size(class) + os::PAGE).div_ceil(os::GRAIN)
}

/// Where the memory of a block of `size` bytes at `start` ends: as far as it may
/// need wherever it starts, so that a run one has left is enough for another.
fn end_of(start: usize, size: usize) -> usize {
    (start.max(FARTHEST) + size).next_multiple_of(os::PAGE)
}

/// The free blocks of a class: a list through their headers.
struct Free {
    head: usize,
    len: usize,
    marks: Marks,
}

/// Blocks out of their list, linked.
struct Chain {
    head: usize,
    last: usize,
    len: usize,
    /// Their bytes with memory.
    warm: i64,
    /// Those of blocks that another thread took.
    foreign: i64,
    /// All there were to take.
    whole: bool,
}

impl Chain {
    const EMPTY: Self = Self {
        head: 0,
        last: 0,
        len: 0,
        warm: 0,
        foreign: 0,
        whole: true,
    };

    /// Puts `other` before it.
    fn join(&mut self, other: &Self) {
        if other.len > 0 {
            Block(other.last).set_next(self.head);
            self.head = other.head;
            self.len += other.len;
            self.warm += other.warm;
            self.foreign += other.foreign;
        }
    }

    /// Their runs, each looked at before it is given to anybody.
    fn runs(&self) -> impl Iterator<Item = Run> {
        let mut at = self.head;
        (0..self.len).map(move |_| {
            let block = Block(at);
            at = block.next();
            block.run()
        })
    }
}

impl Free {
    const EMPTY: Self = Self {
        head: 0,
        len: 0,
        marks: Marks::EMPTY,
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
        self.marks.see(self.len);
        Some(block)
    }

    /// Takes out the blocks the list kept the whole time since the last step
    /// of this kind, until their bytes have used up `most`. With all of them
    /// out the time starts again; else what is left is still unused.
    fn take_unused(&mut self, step: Step, most: &mut usize) -> Chain {
        let unused = self.marks.unused(step, self.len);
        let mut chain = Chain {
            head: self.head,
            ..Chain::EMPTY
        };
        while chain.len < unused && *most > 0 {
            let block = Block(self.head);
            let warm = block.warm();
            *most = most.saturating_sub(warm as usize);
            chain.warm += warm;
            chain.foreign += block.foreign();
            chain.len += 1;
            chain.last = block.0;
            self.head = block.next();
        }
        self.len -= chain.len;
        chain.whole = self.marks.went(step, chain.len, self.len);
        chain
    }
}

/// Bytes of the limit that are taken: those of the regions' free memory, and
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
    // With nothing to say, what all the threads read stays as it is.
    if bytes != 0 {
        COUNTED.0.fetch_sub(bytes, Relaxed);
    }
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
    /// The classes it has a block of, a bit each: so is what follows, changed by
    /// who is in `lists`.
    classes: AtomicU64,
    /// Bytes of the blocks in it.
    bytes: AtomicI64,
    /// Its part of [`COUNTED`], at least `bytes`.
    credit: AtomicI64,
    /// Bytes of the blocks in it that other threads took.
    foreign: AtomicI64,
}

static CACHE: [Cache; CACHES] = [const {
    Cache {
        taken: AtomicBool::new(false),
        lists: Biased::new([Free::EMPTY; LARGE]),
        classes: AtomicU64::new(0),
        bytes: AtomicI64::new(0),
        credit: AtomicI64::new(0),
        foreign: AtomicI64::new(0),
    }
}; CACHES];

const _: () = assert!(LARGE <= u64::BITS as usize);

/// The credit a cache asks for at a time, at least: small enough that all of
/// them leave most of `limit` to be used.
fn credit_step(limit: i64) -> i64 {
    limit / (8 * CACHES as i64)
}

/// The credit a cache keeps unused, of the memory its thread takes from the
/// regions, at most: all of them leave half of `limit`.
fn credit_kept(limit: i64) -> i64 {
    limit / (2 * CACHES as i64)
}

impl Cache {
    /// It holds more than [`CACHE_KEPT`].
    fn is_full(&self) -> bool {
        self.bytes.load(Relaxed) > CACHE_KEPT
    }

    fn has(&self, class: usize) -> bool {
        self.classes.load(Relaxed) & 1 << class != 0
    }

    /// Says whether there is a block of `class`. Who calls is in `lists`, as
    /// below.
    fn mark(&self, class: usize, has: bool) {
        if self.has(class) != has {
            let classes = self.classes.load(Relaxed) ^ 1 << class;
            self.classes.store(classes, Relaxed);
        }
    }

    /// Puts `block` in, if the cache has or gets the credit for it.
    fn push(&self, class: usize, lists: &mut [Free; LARGE], block: Block) -> bool {
        let limit = limit_bytes();
        let bytes = self.bytes.load(Relaxed) + block.warm();
        if bytes > limit / CACHE_SHARE as i64 {
            return false;
        }
        let more = bytes - self.credit.load(Relaxed);
        if more > 0 && !self.ask(more.max(credit_step(limit)), limit) && !self.ask(more, limit) {
            return false;
        }
        if block.mark_foreign(my_number()) {
            self.foreign
                .store(self.foreign.load(Relaxed) + block.warm(), Relaxed);
        }
        lists[class].push(block);
        self.bytes.store(bytes, Relaxed);
        self.mark(class, true);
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
        let bytes = self.bytes.load(Relaxed) - block.warm();
        self.bytes.store(bytes, Relaxed);
        let foreign = block.foreign();
        if foreign != 0 {
            self.foreign
                .store(self.foreign.load(Relaxed) - foreign, Relaxed);
        }
        self.mark(class, lists[class].len > 0);
        Some(block)
    }

    /// Takes every block out, with its part of the credit.
    fn pop_all(&self, lists: &mut [Free; LARGE]) -> Chain {
        let mut all = Chain::EMPTY;
        for class in bits(self.classes.load(Relaxed)) {
            let chain = lists[class].take_unused(Step::All, &mut { usize::MAX });
            self.take_out(class, lists, &chain);
            all.join(&chain);
        }
        all
    }

    /// `chain` left the list of `class`, with its part of the credit.
    fn take_out(&self, class: usize, lists: &[Free; LARGE], chain: &Chain) {
        for count in [&self.bytes, &self.credit] {
            count.store(count.load(Relaxed) - chain.warm, Relaxed);
        }
        self.foreign
            .store(self.foreign.load(Relaxed) - chain.foreign, Relaxed);
        self.mark(class, lists[class].len > 0);
    }

    /// Takes the `bytes` of the limit of memory its thread took, if it does not
    /// have much unused already.
    fn keep(&self, bytes: i64) -> bool {
        let credit = self.credit.load(Relaxed) + bytes;
        let keeps = credit - self.bytes.load(Relaxed) <= credit_kept(limit_bytes());
        if keeps {
            self.credit.store(credit, Relaxed);
        }
        keeps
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

/// Whose `run` is, just taken by the calling thread: the number of its cache, or
/// nobody's if it is of the part of others, who are to have it back.
fn taker_of(run: &Run) -> usize {
    if run.part() == my_part() {
        my_number()
    } else {
        UNSET
    }
}

/// The number of the calling thread's cache, or one of the three above.
fn my_number() -> usize {
    MINE.with(|m| m.cache.get())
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

/// The calling thread gives its cache up, to the next thread.
pub(crate) fn leave_cache() {
    let Some((_, cache)) = my_cache_if_any() else {
        // One refused a cache stays so, and its takes stay counted.
        MINE.with(|m| {
            if m.cache.get() == UNSET {
                m.cache.set(NONE);
            }
        });
        return;
    };
    MINE.with(|m| m.cache.set(NONE));
    empty_cache(cache);
    // SAFETY: the calling thread had this cache, and has it still.
    unsafe { cache.lists.own(|_| cache.settle()) };
    cache.taken.store(false, Release);
}

/// The blocks of the calling thread's cache go to the regions. If another stays
/// in there they are left, for those who look in it.
fn empty_cache(cache: &Cache) {
    // SAFETY: it is the calling thread's.
    if let Some(all) = unsafe { cache.lists.own(|lists| cache.pop_all(lists)) } {
        give_counted(&all, false);
    }
}

/// The blocks of the caches that hold more than [`CACHE_KEPT`] go to the
/// regions, one cache at a time until `find` finds what it looks for.
fn empty_full_caches<T>(find: impl Fn() -> Option<T>) -> Option<T> {
    CACHE
        .iter()
        .filter(|cache| cache.is_full())
        .filter_map(|cache| cache.lists.remote(|lists| cache.pop_all(lists)))
        .find_map(|all| {
            give_counted(&all, false);
            find()
        })
}

/// Gives blocks that are counted already to the regions.
fn give_counted(chain: &Chain, condemned: bool) {
    uncount(span::give_all(chain.runs(), condemned) as i64);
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

/// Blocks the system had to make memory for.
static FRESH: AtomicU64 = AtomicU64::new(0);

pub(crate) fn made_anew() -> u64 {
    FRESH.load(Relaxed)
}

/// A block of `class` from the calling thread's cache.
fn take_own(class: usize) -> Option<Block> {
    if let Some((_, cache)) = my_cache() {
        // SAFETY: the calling thread's cache; `pop` touches the lists only.
        return unsafe { cache.lists.own(|lists| cache.pop(class, lists)) }.flatten();
    }
    if MINE.with(|m| m.cache.get()) == REFUSED {
        UNCACHED_TAKES.fetch_add(1, Relaxed);
    }
    None
}

/// A run of `grains` with less memory than its first `pages` pages need: the
/// system has to add some.
fn take_fresh(mine: usize, grains: usize, pages: usize) -> Option<Run> {
    FRESH.fetch_add(1, Relaxed);
    let is_big = grains >= GATHER;
    let new = |k| span::take(k, grains, 0, true).or_else(|| span::take_new(k, grains));
    let most = is_big.then(|| span::take_most(mine, grains, pages));
    let run = (most.flatten()).or_else(|| (0..PARTS).map(|k| (mine + k) % PARTS).find_map(new))?;
    if is_big {
        // What the system is to add, it gets back of the pages of small blocks
        // free since before the last step of decay: what one phase has left does
        // not add to what the next one takes.
        let missing = (pages * os::PAGE).saturating_sub(run.warm());
        slab::purge(0, &mut missing.min(SWAPPED), 1);
    }
    Some(run)
}

/// A block of `class` for `size` bytes aligned to `align`, zeroed if `zeroed`: of
/// free memory of the regions, the calling thread's part first; else of the
/// other threads' caches, else of the system.
fn take_shared(class: usize, size: usize, align: usize, zeroed: bool) -> Option<Block> {
    let grains = grains(class);
    let mine = my_part();
    let others = || (1..PARTS).map(|k| (mine + k) % PARTS);
    let pages = end_of(if align > ALIGN { align } else { 0 }, size) / os::PAGE;
    let warm = |k| span::take(k, grains, pages, k == mine);
    let own = my_cache_if_any();
    let found = warm(mine)
        .or_else(|| {
            let (_, cache) = own?;
            if !cache.is_full() {
                return None;
            }
            empty_cache(cache);
            warm(mine)
        })
        .or_else(|| others().find_map(warm));
    let run = if let Some(run) = found {
        run
    } else {
        if let Some(block) = take_cached(class, own.map(|(i, _)| i)) {
            block.set_taker();
            return made_good(block, size, align, zeroed);
        }
        let anywhere = || warm(mine).or_else(|| others().find_map(warm));
        (grains >= GATHER)
            .then(|| empty_full_caches(anywhere))
            .flatten()
            .or_else(|| take_fresh(mine, grains, pages))?
    };
    let bytes = run.warm() as i64;
    // SAFETY: the calling thread's cache; `keep` touches its counts only.
    let kept = own.and_then(|(_, cache)| unsafe { cache.lists.own(|_| cache.keep(bytes)) });
    if kept != Some(true) {
        uncount(bytes);
    }
    let start = start_of(run.start(), align);
    Block::new(run, start, end_of(start, size), zeroed)
}

/// `block`, the caller's, with memory for `size` bytes aligned to `align`;
/// `None`, and the block given back, if the system has none.
fn made_good(block: Block, size: usize, align: usize, zeroed: bool) -> Option<Block> {
    let start = block.start(align);
    if block.make(start, end_of(start, size), zeroed) {
        return Some(block);
    }
    give_run(block.run());
    None
}

/// A block from the caches of other threads, not `own`, so one that a thread
/// freed is not made again for another.
fn take_cached(class: usize, own: Option<usize>) -> Option<Block> {
    CACHE
        .iter()
        .enumerate()
        .filter(|(i, cache)| Some(*i) != own && cache.has(class))
        .find_map(|(_, cache)| cache.lists.remote(|lists| cache.pop(class, lists))?)
}

/// A block of `class` for `size` bytes aligned to `align`, zeroed if
/// `zeroed`; null if the system has no memory.
#[inline(never)]
pub(crate) fn alloc(class: usize, size: usize, align: usize, zeroed: bool) -> *mut u8 {
    decay::turn();
    let block = take_own(class)
        .and_then(|block| made_good(block, size, align, zeroed))
        .or_else(|| decay::or_relieve(|| take_shared(class, size, align, zeroed)));
    let Some(block) = block else {
        return std::ptr::null_mut();
    };
    let start = block.start(align);
    slab::note_rounding((end_of(start, size) - size) as i64);
    (block.0 + start) as *mut u8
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
    if let Some((_, cache)) = my_cache() {
        // Before this block goes in: taken again at once, it stays.
        if cache.foreign.load(Relaxed) > FOREIGN_KEPT {
            empty_cache(cache);
        }
        // What it does not take may need the credit it does not use.
        // SAFETY: the calling thread's cache; `push` touches the lists only.
        let kept = unsafe {
            cache.lists.own(|lists| {
                let kept = cache.push(class, lists, block);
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
    give_run(block.run());
}

/// Makes the block at `at`, of `old_size` bytes, one of the class and size `new`
/// where it is; false, and nothing has changed, if what is after it is not free or the
/// system has no memory.
///
/// # Safety
/// As [`free`], but the block is the caller's and stays so.
pub(crate) unsafe fn resize(at: *mut u8, old_size: usize, new: (usize, usize)) -> bool {
    decay::turn();
    let block = Block::of(at);
    let start = at.addr() - block.0;
    let (run, needs) = (block.run(), grains(new.0));
    let had = run.grains();
    if needs > had {
        let Some(more) = run.extend(needs - had) else {
            return false;
        };
        uncount(more.warm() as i64);
        let all = Run::of(run.region(), block.0, needs);
        block.set(block.made(), all);
        if !block.make(start, end_of(start, new.1), false) {
            block.set(block.made(), run);
            give_run(more);
            return false;
        }
    } else if !block.make(start, end_of(start, new.1), false) {
        return false;
    } else if needs < had {
        let (kept, rest) = run.split(needs);
        block.set(block.made().min(needs * os::GRAIN), kept);
        give_run(rest);
    }
    let rounding = |size| (end_of(start, size) - size) as i64;
    slab::note_rounding(rounding(new.1) - rounding(old_size));
    true
}

/// Gives `run`, the caller's, to its region. Past the limit, with nothing unused
/// to make room, as much of its memory as does not fit goes back to the system.
fn give_run(run: Run) {
    let limit = limit_bytes();
    let bytes = run.warm() as i64;
    if !count_with_room(bytes, limit) {
        // Counted before it is there: others may give at the same moment.
        let mut counted = COUNTED.0.load(Relaxed);
        let room = loop {
            let room = (limit - counted).clamp(0, bytes);
            let next = counted + room;
            match COUNTED
                .0
                .compare_exchange_weak(counted, next, Relaxed, Relaxed)
            {
                Ok(_) => break room,
                Err(now) => counted = now,
            }
        };
        uncount(room - run.cut(room as usize) as i64);
    }
    uncount(run.give() as i64);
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

/// What [`condemn`] goes through: the parts, then the lists of the caches.
pub(crate) const LISTS: usize = PARTS + CACHES * LARGE;

/// Condemns what list number `list` kept unused since the last step of this
/// kind, until its bytes have used up `most`; whether there is no more: the
/// list's time has started again, and to look at it again in the same step would
/// take what is in use. Nothing is given back to the system here.
pub(crate) fn condemn(list: usize, step: Step, most: &mut usize) -> bool {
    let Some(list) = list.checked_sub(PARTS) else {
        return span::condemn(list, step, most);
    };
    let (i, class) = (list / LARGE, list % LARGE);
    let cache = &CACHE[i];
    if !cache.has(class) {
        return true;
    }
    let take = |lists: &mut [Free; LARGE]| {
        let chain = lists[class].take_unused(step, most);
        cache.take_out(class, lists, &chain);
        chain
    };
    // Skipped this time if its thread is in it, unless all has to go.
    let chain = match step {
        Step::All => cache.lists.remote(take),
        _ => cache.lists.try_remote(take),
    };
    let Some(chain) = chain else {
        return true;
    };
    give_counted(&chain, true);
    chain.whole
}

/// The memory given back at a time, at most: what the system takes about
/// ten microseconds for.
pub(crate) const PIECE: usize = 256 << 10;

/// Gives memory of what is condemned back to the system until `most` bytes are
/// used up or there is none.
pub(crate) fn release_condemned(most: &mut usize) {
    while *most > 0
        && let Some(gone) = span::release_condemned(*most)
    {
        uncount(gone as i64);
        *most = most.saturating_sub(gone);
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
    span::release_empty();
}

/// Takes every lock of the large blocks, for the time of a `fork`.
#[cfg(all(unix, not(miri)))]
pub(crate) fn shut() {
    for cache in &CACHE {
        cache.lists.shut();
    }
    span::shut();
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
        span::open();
        for cache in &CACHE {
            cache.lists.open();
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::mpsc;

    use super::*;
    use crate::class::Class;
    use crate::span::tests::alone;

    // Those that are not `alone` run side by side on one set of lists: each
    // takes blocks of a class no other does.

    /// No cache has anything, and nothing is counted.
    pub(crate) fn afresh() {
        for cache in &CACHE {
            let all = cache.lists.remote(|lists| cache.pop_all(lists)).unwrap();
            uncount(all.warm);
            cache.settle();
        }
        COUNTED.0.store(0, Relaxed);
    }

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

    /// Requirement: a cache with a block is marked, also after a storm, and
    /// none is when the threads have ended.
    #[test]
    fn a_cache_with_a_block_is_marked() {
        const SIZE: usize = 1_200_000;
        storm(
            SIZE,
            || {},
            |c| {
                let (_, cache) = my_cache().expect("a cache");
                let len = cache.lists.remote(|lists| lists[c].len).unwrap();
                assert!(len == 0 || cache.has(c));
            },
        );
        assert!(!CACHE.iter().any(|cache| cache.has(class(SIZE))));
    }

    /// Requirement: a block freed and taken again on one thread stays in its
    /// cache, and the regions never see it.
    #[test]
    fn a_thread_takes_its_freed_blocks_from_its_cache() {
        alone(
            "large::tests::a_thread_takes_its_freed_blocks_from_its_cache",
            || {
                const SIZE: usize = 2_000_000;
                let first = take(SIZE);
                give(first, SIZE);
                for _ in 0..if cfg!(miri) { 20 } else { 1000 } {
                    assert_eq!(
                        held_large(),
                        my_cache().unwrap().1.bytes.load(Relaxed) as u64
                    );
                    assert_eq!(take(SIZE), first, "not taken again");
                    give(first, SIZE);
                }
            },
        );
    }

    /// Requirement: when a thread ends, the blocks of its cache go to the
    /// regions, where every thread finds their memory, for another size too.
    #[test]
    fn an_ended_threads_cache_goes_to_the_regions() {
        alone(
            "large::tests::an_ended_threads_cache_goes_to_the_regions",
            || {
                const SIZE: usize = 1_000_000;
                let c = class(SIZE);
                let at = std::thread::spawn(move || {
                    let at = take(SIZE);
                    give(at, SIZE);
                    let (_, cache) = my_cache().expect("a cache");
                    assert!(cache.has(c), "not in its cache");
                    at
                })
                .join()
                .unwrap();
                assert!(!CACHE.iter().any(|cache| cache.has(c)), "still in a cache");
                let made = made_anew();
                let next = take(SIZE / 2);
                assert!(Block::of(next as *mut u8) == Block::of(at as *mut u8));
                assert_eq!(made_anew(), made);
            },
        );
    }

    /// Requirement: the memory of small pages free since before the last step of
    /// decay goes back when the system makes as much for a large block, and of
    /// those freed after it none does.
    #[test]
    #[cfg(not(miri))]
    fn new_memory_takes_the_place_of_old_small_pages() {
        alone(
            "large::tests::new_memory_takes_the_place_of_old_small_pages",
            || {
                let blocks = [(); 40_000].map(|()| slab::alloc(3, 64));
                // SAFETY: just taken with these numbers.
                blocks
                    .iter()
                    .for_each(|at| unsafe { slab::free(*at, 3, 64) });
                let held = slab::held();
                take(4 << 20);
                assert!(slab::held() >= held, "what was just freed went");
                slab::next_step();
                take(1 << 20);
                let gone = held - slab::held();
                assert!((1 << 20..2 << 20).contains(&gone), "{gone} went for 1 MiB");
            },
        );
    }

    /// Requirement: the blocks in a live thread's full cache serve a larger one
    /// of another thread before the system is asked for memory.
    #[test]
    #[cfg(not(miri))]
    fn cached_blocks_serve_a_larger_one_of_another_thread() {
        alone(
            "large::tests::cached_blocks_serve_a_larger_one_of_another_thread",
            || {
                const SIZE: usize = 3 << 20;
                let (done, wait) = mpsc::channel::<()>();
                let (tell, told) = mpsc::channel::<()>();
                let holder = std::thread::spawn(move || {
                    // One after the other in a new region.
                    let blocks = [(); 3].map(|()| take(SIZE));
                    blocks.iter().for_each(|at| give(*at, SIZE));
                    tell.send(()).unwrap();
                    wait.recv().unwrap();
                });
                told.recv().unwrap();
                let held = held_large();
                let at = take(2 * SIZE);
                // But for the pages between one block and the next.
                assert!(held - held_large() > 2 * SIZE as u64 * 9 / 10, "made anew");
                give(at, 2 * SIZE);
                done.send(()).unwrap();
                holder.join().unwrap();
            },
        );
    }

    /// Requirement: a thread that only gives back what another takes does not
    /// keep the memory from it, but for a little; one block given and taken
    /// again stays with it, whatever its size.
    #[test]
    fn what_another_thread_took_goes_back() {
        alone("large::tests::what_another_thread_took_goes_back", || {
            const SIZE: usize = 200_000;
            let blocks = [(); 40].map(|()| take(SIZE));
            let (done, wait) = mpsc::channel::<()>();
            let (tell, told) = mpsc::channel::<i64>();
            let part = my_part();
            let giver = std::thread::spawn(move || {
                // Threads there are more of than parts.
                MINE.with(|m| m.part.set(part));
                blocks.iter().for_each(|at| give(*at, SIZE));
                let (_, cache) = my_cache().expect("a cache");
                tell.send(cache.bytes.load(Relaxed)).unwrap();
                wait.recv().unwrap();
                let foreign = || cache.foreign.load(Relaxed);
                empty_cache(cache);
                assert_eq!(foreign(), 0, "gone and still counted");
                // More than is kept, and alone.
                let big = take(3 << 20);
                for _ in 0..3 {
                    give(big, 3 << 20);
                    assert_eq!(take(3 << 20), big, "not in its cache");
                }
                assert_eq!(foreign(), 0);
            });
            let kept = told.recv().unwrap();
            assert!(kept <= FOREIGN_KEPT + 2 * SIZE as i64, "{kept} kept");
            let made = made_anew();
            let again = [(); 30].map(|()| take(SIZE));
            assert_eq!(made_anew(), made, "the system was asked");
            again.iter().for_each(|at| give(*at, SIZE));
            done.send(()).unwrap();
            giver.join().unwrap();
        });
    }

    /// Requirement: large blocks of different sizes, one at a time, use the memory
    /// of the largest and little more.
    #[test]
    #[cfg(not(miri))]
    fn blocks_of_many_sizes_share_their_memory() {
        alone(
            "large::tests::blocks_of_many_sizes_share_their_memory",
            || {
                if !crate::memory::ROOMY {
                    return;
                }
                for mib in [35, 50, 62, 70, 80, 40, 75] {
                    let at = take(mib << 20);
                    give(at, mib << 20);
                }
                let held = held_large() >> 20;
                assert!(held <= 90, "{held} MiB for blocks of up to 80");
            },
        );
    }

    /// Requirement: a block in a live thread's cache is taken by another
    /// thread before the system is asked for one.
    #[test]
    fn another_threads_cached_block_is_taken_before_a_fresh_one() {
        alone(
            "large::tests::another_threads_cached_block_is_taken_before_a_fresh_one",
            || {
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
                assert_eq!(take(SIZE), cached);
                done.send(()).unwrap();
                holder.join().unwrap();
            },
        );
    }

    /// Requirement: a cache that holds much and nothing of the class asked for
    /// gives its memory to the take, before another thread's or the system's;
    /// one that holds little keeps it.
    #[test]
    fn a_full_cache_serves_another_size() {
        alone("large::tests::a_full_cache_serves_another_size", || {
            let out = [(); 8].map(|()| take(1 << 20));
            out.iter().for_each(|at| give(*at, 1 << 20));
            let made = made_anew();
            take(700_000);
            assert_eq!(made_anew(), made, "the system was asked");
            let (_, cache) = my_cache().unwrap();
            assert_eq!(cache.bytes.load(Relaxed), 0);
            let little = take(1 << 20);
            give(little, 1 << 20);
            take(3 << 20);
            assert_ne!(cache.bytes.load(Relaxed), 0, "emptied for little");
        });
    }

    /// Requirement: a cache emptied by another while its thread is giving it
    /// up counts every block once: its bytes never go below zero, nor over
    /// its credit.
    #[test]
    fn a_cache_emptied_at_its_threads_end_counts_each_block_once() {
        const SIZE: usize = 70_000;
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
                while let Some(at) = take_cached(class(SIZE), None) {
                    give_run(at.run());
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
        alone("large::tests::a_block_left_in_a_cache_is_found", || {
            const SIZE: usize = 3_000_000;
            const LAST: &Cache = &CACHE[CACHES - 1];
            let (tell, told) = mpsc::channel::<()>();
            let (end, wait) = mpsc::channel::<()>();
            let thread = std::thread::spawn(move || {
                assert!(!LAST.taken.swap(true, Acquire) && LAST.lists.adopt());
                MINE.with(|m| m.cache.set(CACHES - 1));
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
                    let marked = LAST.has(c);
                    (lists[c].len, marked)
                })
                .unwrap();
            assert!(left > 0, "none left to find");
            assert!(marked, "{left} blocks lost");
        });
    }

    /// Requirement: to give everything back waits for a thread that is in its
    /// cache, and does not pass it over.
    #[test]
    fn a_release_waits_for_a_thread_in_its_cache() {
        const SIZE: usize = 90_000;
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
        condemn(PARTS + i * LARGE + c, Step::All, &mut { usize::MAX });
        let left = CACHE[i].lists.remote(|lists| lists[c].len).unwrap();
        assert_eq!(left, 0, "passed over");
        done.send(()).unwrap();
        thread.join().unwrap();
    }

    /// Requirement: a block taken again for a smaller size keeps its pages
    /// and is counted with all of them; for a larger one it gets the others.
    #[test]
    fn a_block_counts_every_page_made() {
        alone("large::tests::a_block_counts_every_page_made", || {
            const BIG: usize = 7 << 20;
            const SMALL: usize = (6 << 20) + 5000;
            let c = class(BIG);
            assert_eq!(c, class(SMALL));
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
            assert!(unsafe { resize(at as *mut u8, SMALL, (c, BIG)) });
            assert_eq!(block.made(), all);
            give(at, BIG);
            assert_eq!(held_large(), all as u64);
        });
    }

    /// Requirement: a last grain made whole is counted whole, for a block taken
    /// again too.
    #[test]
    #[cfg(all(windows, not(miri)))]
    fn a_last_grain_made_whole_is_counted() {
        alone("large::tests::a_last_grain_made_whole_is_counted", || {
            const SMALL: usize = (6 << 20) + 5000;
            const MOST: usize = (7 << 20) - 10_000;
            let at = take(SMALL);
            give(at, SMALL);
            assert_eq!(take(MOST), at, "not taken again");
            assert_eq!(Block::of(at as *mut u8).made(), 7 << 20);
            give(at, MOST);
            assert_eq!(held_large(), 7 << 20);
        });
    }

    /// Requirement: a block grows where it is as long as what comes after is
    /// free, keeps its bytes, and a shorter one gives back what it has past its
    /// new class, to be taken by others.
    #[test]
    fn a_block_grows_and_shrinks_where_it_is() {
        alone(
            "large::tests::a_block_grows_and_shrinks_where_it_is",
            || {
                let sizes = [70_000, 140_000, 300_000, 1 << 20, 3_500_000];
                let at = take(sizes[0]) as *mut u8;
                let to = |old: usize, new: usize| {
                    // SAFETY: the block is the test's, of `old` bytes.
                    unsafe { resize(at, old, (class(new), new)) }
                };
                for pair in sizes.windows(2) {
                    // SAFETY: as above, and then of as many as the new size.
                    unsafe {
                        at.add(pair[0] - 1).write(pair[0] as u8);
                        assert!(to(pair[0], pair[1]), "{pair:?}");
                        assert_eq!(at.add(pair[0] - 1).read(), pair[0] as u8);
                        at.add(pair[1] - 1).write(1);
                    }
                }
                assert_eq!(held_large(), 0);
                assert!(to(sizes[4], sizes[2]));
                let after = take(sizes[2]);
                assert!(
                    after > at.addr() && after < at.addr() + sizes[3],
                    "not given back"
                );
                // Now there is something after it.
                assert!(!to(sizes[2], sizes[3]));
                let held = held_large();
                give(at.addr(), sizes[2]);
                give(after, sizes[2]);
                assert!(held_large() > held + 2 * sizes[2] as u64);
            },
        );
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
        // Under Miri each has a region of its own, and Miri says where.
        assert!(cfg!(miri) || starts.len() >= 6, "{starts:?}");
        out.into_iter().for_each(|at| give(at, SIZE));

        for align in [128, 4096, os::GRAIN / 2, os::GRAIN] {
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

    /// Requirement: memory whose part is not to be had goes back to the system
    /// at once and is not counted any more.
    #[test]
    #[cfg(all(windows, not(miri)))]
    fn what_cannot_be_given_goes_at_once() {
        alone("large::tests::what_cannot_be_given_goes_at_once", || {
            const SIZE: usize = 60 << 20;
            let at = take(SIZE);
            let run = Block::of(at as *mut u8).run();
            let kept = take(1 << 20);
            give(kept, 1 << 20);
            let kept = Block::of(kept as *mut u8).run();
            let _gone = span::tests::taken_away(my_part());
            give(at, SIZE);
            let (_, cache) = my_cache().unwrap();
            empty_cache(cache);
            // SAFETY: the calling thread's cache.
            unsafe { cache.lists.own(|_| cache.settle()) };
            assert_eq!(
                (COUNTED.0.load(Relaxed), run.warm(), kept.warm()),
                (0, 0, 0)
            );
            // The others serve instead.
            take(SIZE);
        });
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
                warm: 0,
                region: 0,
                grains: 1,
                start: ALIGN,
                taker: 0,
                foreign: false,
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
        blocks.iter_mut().for_each(|b| b.warm = 100);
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
