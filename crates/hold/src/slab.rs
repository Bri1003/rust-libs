//! Pages of small blocks, on the plan of mimalloc (Leijen, Zorn,
//! de Moura 2019, «free list sharding»).
//!
//! - The memory comes from the system in *segments* of [`SEGMENT`] bytes,
//!   aligned to their size: the segment of a block is its address with the
//!   low bits cleared, and the segment's first page holds the descriptors
//!   of the others. A page is [`PAGE`] bytes of blocks of one class.
//! - Every thread has a *heap*, which owns segments. A take pops the free
//!   list of the first page of its class that has room (`local`), or carves
//!   the next block never used (`bump`); the thread that owns the page is
//!   the only one that touches either, so a take and a free on the owner
//!   touch no lock and nothing shared.
//! - A block freed by another thread goes on the page's `remote` list with
//!   one compare-and-swap; the owner takes the whole list back with one
//!   exchange when the page runs dry. A page with no room goes to its
//!   class's full list marked *delayed*: the first block another thread
//!   frees in it goes instead to the owner heap's `delayed` list, which the
//!   owner reads before it starts a new page, and the page comes back
//!   (mimalloc's delayed free). The mark sits in the low bits of the same
//!   word as the remote list, so a free and the owner's mark never miss
//!   each other.
//! - A page whose blocks are all back is given back to its segment, its
//!   memory kept made. [`decay`] gives back to the system the memory of the
//!   pages free for a whole period, whoever owns them (a pool idle between
//!   two bursts included): it claims the page with an atomic operation on
//!   the segment's free bits, as the owner does when it takes one.
//! - A thread that ends *abandons* its segments: their pages stop asking
//!   for delayed frees, the segments wait in a shared list, the blocks
//!   other threads free in them still go on their pages' lists, and the
//!   next thread that needs a page adopts them. The heap knows its thread
//!   has ended from a thread-local whose destructor runs then; [`abandon`]
//!   does the same on demand.
//!
//! Every class is a multiple of 16 bytes and starts at a multiple of 16 in
//! its page: a small block is aligned to 16, and the four low bits of a
//! block's address are free for the marks.

use crate::lock::{Mutex, Wait, lock};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize, Ordering};

use Ordering::{AcqRel, Acquire, Relaxed, Release, SeqCst};

/// Bytes of a segment, and its alignment.
pub const SEGMENT: usize = 4 << 20;

/// Bytes of a page.
pub const PAGE: usize = 64 << 10;

/// Pages of a segment; the first holds the descriptors.
const PAGES: usize = SEGMENT / PAGE;

/// Free segments kept for the next heap that needs one.
const SPARE_SEGMENTS: usize = 16;

/// The classes: 16, 32, 48, 64 bytes, then four per doubling up to 4 KiB
/// ([`PLAIN`] of them), then the powers of two from 128 for the blocks
/// aligned over 16.
pub const CLASSES: usize = PLAIN + 6;

/// The classes of the blocks aligned to 16 at most.
pub const PLAIN: usize = 28;

/// Bytes past the step of the classes over 64: a buffer of a power of two
/// with a few bytes after it stays in the class of the power of two.
const SLACK: usize = 16;

/// The class of a block of `size` bytes (`1 ..= 4095`).
#[must_use]
#[inline]
pub const fn class_of(size: usize) -> usize {
    // Every class is a multiple of 16: the sizes of a step share theirs.
    CLASS_OF[size.div_ceil(16)] as usize
}

/// The class of each multiple of 16 up to 4 KiB.
const CLASS_OF: [u8; 257] = {
    let mut table = [0; 257];
    let mut i = 0;
    while i < table.len() {
        table[i] = computed_class(i * 16) as u8;
        i += 1;
    }
    table
};

const fn computed_class(size: usize) -> usize {
    if size <= 64 {
        (if size == 0 { 1 } else { size }).div_ceil(16) - 1
    } else {
        // The base holds the size less the slack (at least 65).
        let base = if size - SLACK > 64 { size - SLACK } else { 65 };
        // 2^k < base <= 2^(k+1), k in 6..=11.
        let k = usize::BITS - 1 - (base - 1).leading_zeros();
        let step = 1usize << (k - 2);
        4 + (k as usize - 6) * 4 + base.div_ceil(step) - 5
    }
}

/// The class of a block of `size` bytes aligned to `align`, over 16: the
/// blocks of a power of two start at its multiples in their page. `size`
/// and `align` are at most 4 KiB.
#[inline]
#[must_use]
pub const fn aligned_class(size: usize, align: usize) -> usize {
    let size = if size > align { size } else { align };
    match size.next_power_of_two() {
        32 => 1,
        64 => 3,
        n => PLAIN + n.trailing_zeros() as usize - 7,
    }
}

/// The size of the blocks of `class`.
#[must_use]
#[inline]
pub const fn class_size(class: usize) -> usize {
    SIZES[class] as usize
}

/// [`class_size`] of every class.
const SIZES: [u16; CLASSES] = {
    let mut table = [0; CLASSES];
    let mut class = 0;
    while class < CLASSES {
        table[class] = computed_size(class) as u16;
        class += 1;
    }
    table
};

const fn computed_size(class: usize) -> usize {
    if class >= PLAIN {
        128 << (class - PLAIN)
    } else if class < 4 {
        (class + 1) * 16
    } else {
        let k = 6 + (class - 4) / 4;
        let step = 1usize << (k - 2);
        ((class - 4) % 4 + 5) * step + SLACK
    }
}

/// Where a page is.
const FREE: usize = 0;
const AVAIL: usize = 1;
const FULL: usize = 2;

/// The marks in the low bits of `remote`: a free from another thread goes
/// on the page (`NO_DELAY`, `NEVER_DELAY`), or tells the owner first
/// (`USE_DELAY`); `FREEING` while one is telling it.
const MARKS: usize = 3;
/// Beside `FREEING`: the free telling the owner did not finish in a whole
/// wait, and nobody waits for it again. Its last step clears it.
const STUCK: usize = 4;
/// The bits of a remote list's word that are not a block's address.
const FLAGS: usize = MARKS | STUCK;
const NO_DELAY: usize = 0;
const USE_DELAY: usize = 1;
const FREEING: usize = 2;
const NEVER_DELAY: usize = 3;

/// The owner of a free page that was given out before (a page never given
/// out has 0); a free page is taken with its bit in the segment.
const FREE_OWNER: u64 = u64::MAX;

/// The owner of a page with blocks out whose heap has ended: the next heap
/// that takes it, with a compare-and-swap on the owner, adopts it.
const ORPHAN: u64 = u64::MAX - 1;

/// An orphan [`decay`] is looking at: nobody's to adopt for that moment.
const RECLAIMING: u64 = u64::MAX - 2;
/// A page left to nobody, a free still telling its old heap never finished.
const LEFT: u64 = u64::MAX - 3;

/// A page's descriptor. `owner`, `remote` and `freed_at` are shared,
/// `heap` is read by others while the page asks for delayed frees; every
/// other field belongs to the heap that owns the page (atomics only to be
/// `Sync`, read and written `Relaxed`). A page is owned on its own, not
/// with its segment: a heap takes a free page made in any segment before it
/// makes a new one. On cache lines of its own, so a free from another
/// thread on one page does not contend with the owner of the next.
#[repr(align(64))]
struct Page {
    /// The heap that owns the page, or `FREE_OWNER`, `ORPHAN`, 0.
    owner: AtomicU64,
    class: AtomicUsize,
    state: AtomicUsize,
    /// Free list of the owner: the first word of a free block is the next.
    local: AtomicUsize,
    /// Blocks other threads freed, not yet taken back, and the marks.
    remote: AtomicUsize,
    /// The owner heap's `delayed` list.
    heap: AtomicUsize,
    /// Blocks handed out and not yet back in `local`.
    used: AtomicUsize,
    /// Offset of the first block never handed out.
    bump: AtomicUsize,
    /// The decay period in which the page became free.
    freed_at: AtomicU64,
    prev: AtomicUsize,
    next: AtomicUsize,
}

/// A segment's header, at its start.
struct Segment {
    /// Id of the heap that owns it; 0 while abandoned or spare.
    owner: AtomicU64,
    /// Link in the owner's list, the abandoned list or the spares.
    next: AtomicUsize,
    /// Links in the list of every segment.
    every: Links,
    /// Pages not given to a class (bit `i` for page `i`); a page is taken
    /// by clearing its bit with an atomic operation, by its owner or by
    /// [`decay`].
    free: AtomicU64,
    /// Pages whose memory is made (bit `i`).
    made: AtomicU64,
    /// In its owner's list of segments with free pages.
    listed: AtomicUsize,
    /// In `FREE_MADE`, and the links in it.
    in_free_made: AtomicBool,
    free_made: Links,
    /// In `ORPHANED`, and the links in it.
    in_orphaned: AtomicBool,
    orphaned: Links,
    /// Link in that list.
    next_free: AtomicUsize,
    /// Made while the list of every segment could not be had: not in it.
    unlisted: AtomicBool,
    pages: [Page; PAGES],
}

/// Bytes of the descriptors, made with the segment.
const HEADER: usize = size_of::<Segment>().next_multiple_of(4 << 10);

const _: () = assert!(HEADER <= PAGE);

/// The pages a fresh segment gives to classes: all but the first.
const ALL_FREE: u64 = !1;

/// A thread's heap: `const` and without a destructor, so reading it never
/// allocates, also while the thread ends.
struct Heap {
    id: Cell<u64>,
    /// The thread has ended: its pages no longer ask for delayed frees,
    /// since nobody will read what they tell.
    ended: Cell<bool>,
    avail: [List; CLASSES],
    full: [List; CLASSES],
    /// Address of the list of the blocks other threads freed in full pages,
    /// one per page ([`delayed_of`]); 0 before the first page and after the
    /// end. The list is not in the heap: it outlives the thread, so a free
    /// never writes in the memory of a thread that ended unseen.
    delayed: Cell<usize>,
    /// Owned segments.
    segments: Cell<usize>,
    /// Owned segments that may have free pages (some may have none left).
    with_free: Cell<usize>,
    /// Rounding of the small blocks this thread has not sent yet.
    unsent: Cell<i64>,
}

thread_local! {
    static HEAP: Heap = const {
        Heap {
            id: Cell::new(0),
            ended: Cell::new(false),
            avail: [const { List::new() }; CLASSES],
            full: [const { List::new() }; CLASSES],
            delayed: Cell::new(0),
            segments: Cell::new(0),
            with_free: Cell::new(0),
            unsent: Cell::new(0),
        }
    };
    /// Its destructor runs when the thread ends: the heap abandons then.
    static END: End = const { End };
}

struct End;

impl Drop for End {
    fn drop(&mut self) {
        // Its locks may be held by a thread that is no more.
        if crate::hold::exiting() {
            return;
        }
        let _ = HEAP.try_with(|h| h.ended.set(true));
        abandon();
        // No page tells the list any more: to the next heap.
        let _ = HEAP.try_with(|h| recycle(h.delayed.replace(0)));
    }
}

/// The `delayed` lists of ended heaps, each linked to the next by its value.
static LISTS: Mutex<usize> = Mutex::new(0);

/// The address of `h`'s `delayed` list, an `AtomicUsize` of the system's
/// that is never freed: one an ended heap left, else a new one. 0 for an
/// ended heap with none, or with no memory: its pages ask for no delayed
/// frees.
fn delayed_of(h: &Heap) -> usize {
    if h.delayed.get() == 0 && !h.ended.get() {
        let Some(mut spare) = lock(&LISTS) else {
            return 0;
        };
        let mut at = *spare;
        if at == 0 {
            // SAFETY: the layout is not empty.
            at = unsafe { System.alloc_zeroed(Layout::new::<AtomicUsize>()) } as usize;
        } else {
            // SAFETY: a list is never freed.
            *spare = unsafe { &*(at as *const AtomicUsize) }.swap(0, Relaxed);
        }
        h.delayed.set(at);
    }
    h.delayed.get()
}

/// Keeps the empty list at `at` (if any) for another heap.
fn recycle(at: usize) {
    if at != 0
        && let Some(mut spare) = lock(&LISTS)
    {
        // SAFETY: a list is never freed.
        unsafe { &*(at as *const AtomicUsize) }.store(*spare, Relaxed);
        *spare = at;
    }
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// Segments abandoned by ended threads, and the spare ones.
static ABANDONED: Mutex<usize> = Mutex::new(0);
static SPARE: Mutex<(usize, usize)> = Mutex::new((0, 0));

/// Every segment, for [`held`] and [`decay`].
static EVERY: Mutex<usize> = Mutex::new(0);

/// Bytes of made memory in the segments.
static MADE: AtomicI64 = AtomicI64::new(0);

/// The decay period, counted by [`decay`].
static PERIOD: AtomicU64 = AtomicU64::new(0);

/// The segments that may have a page made and free: a segment joins when a
/// page of it becomes free ([`free_page`]), and leaves when a walk finds
/// none there ([`prune`]). `steal` and `decay` walk this list, not every
/// segment, so they cost the segments that had a free page, not the heap.
static FREE_MADE: Mutex<usize> = Mutex::new(0);

/// The segments that may have an orphan page: a segment joins when a page
/// of it is orphaned ([`give_up`]), and leaves when a walk finds none
/// there. `steal_orphans` walks this list.
static ORPHANED: Mutex<usize> = Mutex::new(0);

// Locks, in this order where more are taken: `EVERY`, `ORPHANED`,
// `FREE_MADE` (a walk for orphans retires the empty ones it adopts). A
// page becomes free or orphaned under the lock of its list, and
// `give_back` checks that every page is free under all three: so no thread
// still touches a segment that goes back to the system.

/// The links of a segment in one of the global lists, changed only under
/// that list's lock.
struct Links {
    next: AtomicUsize,
    prev: AtomicUsize,
}

/// Puts `seg` at the front of the list at `head`; `of` picks its links.
fn push(head: &mut usize, seg: &Segment, of: fn(&Segment) -> &Links) {
    let at = std::ptr::from_ref(seg) as usize;
    of(seg).prev.store(0, Relaxed);
    of(seg).next.store(*head, Relaxed);
    if *head != 0 {
        of(segment_of(*head)).prev.store(at, Relaxed);
    }
    *head = at;
}

/// Takes `seg` out of the list at `head`, wherever it is.
fn unlink(head: &mut usize, seg: &Segment, of: fn(&Segment) -> &Links) {
    let (prev, next) = (of(seg).prev.load(Relaxed), of(seg).next.load(Relaxed));
    if prev == 0 {
        *head = next;
    } else {
        of(segment_of(prev)).next.store(next, Relaxed);
    }
    if next != 0 {
        of(segment_of(next)).prev.store(prev, Relaxed);
    }
}

/// One of the lists a segment joins when it may have something for a walk:
/// its flag (in the list), its links, and what the walk looks for.
struct Kind {
    flag: fn(&Segment) -> &AtomicBool,
    links: fn(&Segment) -> &Links,
    has: fn(&Segment) -> bool,
}

const FREE_MADE_KIND: Kind = Kind {
    flag: |s| &s.in_free_made,
    links: |s| &s.free_made,
    has: |s| s.free.load(SeqCst) & s.made.load(Acquire) & ALL_FREE != 0,
};

const ORPHANED_KIND: Kind = Kind {
    flag: |s| &s.in_orphaned,
    links: |s| &s.orphaned,
    has: |s| s.pages[1..].iter().any(|p| p.owner.load(SeqCst) == ORPHAN),
};

/// Into the list at `head`, unless it is in already; after what the walk
/// looks for is set.
fn join(head: &mut usize, seg: &Segment, kind: &Kind) {
    if !(kind.flag)(seg).swap(true, SeqCst) {
        push(head, seg, kind.links);
    }
}

/// Out of the list at `head`, if it is in.
fn leave(head: &mut usize, seg: &Segment, kind: &Kind) {
    if (kind.flag)(seg).swap(false, SeqCst) {
        unlink(head, seg, kind.links);
    }
}

/// A walk found nothing more in `seg`: out of the list at `head`, unless
/// it still has something. The flag is cleared, the segment taken out, and
/// then looked at again: a page that became free or orphaned meanwhile
/// either saw the flag clear and comes in by itself (after this, under the
/// same lock), or is seen here and the segment goes back in, once (the
/// `swap` of [`join`] decides which of the two).
fn prune(head: &mut usize, seg: &Segment, kind: &Kind) {
    if (kind.has)(seg) {
        return;
    }
    (kind.flag)(seg).store(false, SeqCst);
    unlink(head, seg, kind.links);
    if (kind.has)(seg) {
        join(head, seg, kind);
    }
}

/// Walks for a page (`steal`, `steal_orphans`), those that found nothing,
/// and the segments the walks and the decay looked at.
static WALKS: AtomicU64 = AtomicU64::new(0);
static EMPTY_WALKS: AtomicU64 = AtomicU64::new(0);
static VISITED: AtomicU64 = AtomicU64::new(0);

/// A walk or a decay looks at one segment.
fn looked() {
    VISITED.fetch_add(1, Relaxed);
    #[cfg(test)]
    LOOKED.with(|n| n.set(n.get() + 1));
}

#[cfg(test)]
thread_local! {
    /// The segments the calling thread's walks looked at.
    static LOOKED: Cell<u64> = const { Cell::new(0) };
}

/// Walks so far, those that found nothing, and the segments the walks and
/// the decay looked at: a walk that finds a page pays for the segments that
/// had one; one that finds nothing is waste, and the lists keep it down.
pub(crate) fn walks() -> (u64, u64, u64) {
    (
        WALKS.load(Relaxed),
        EMPTY_WALKS.load(Relaxed),
        VISITED.load(Relaxed),
    )
}

/// The segment of an address.
fn segment_of(addr: usize) -> &'static Segment {
    // SAFETY: every address handed out is in a segment, whose header stays
    // made until the segment goes back to the system, which happens only
    // when none of its blocks is out.
    unsafe { &*((addr & !(SEGMENT - 1)) as *const Segment) }
}

fn page_index(addr: usize) -> usize {
    (addr & (SEGMENT - 1)) / PAGE
}

fn page_start(seg: &Segment, i: usize) -> usize {
    std::ptr::from_ref(seg) as usize + i * PAGE
}

fn page_of(seg: &Segment, p: &Page) -> usize {
    let first = std::ptr::from_ref(&seg.pages[0]) as usize;
    (std::ptr::from_ref(p) as usize - first) / size_of::<Page>()
}

/// The page at a descriptor's address.
fn page(at: usize) -> &'static Page {
    // SAFETY: descriptors live in their segment's header (see `segment_of`).
    unsafe { &*(at as *const Page) }
}

fn addr(p: &Page) -> usize {
    std::ptr::from_ref(p) as usize
}

/// A list of a heap's pages, threaded through the descriptors: doubly
/// linked, so a page leaves in O(1), with its two ends.
struct List {
    head: Cell<usize>,
    tail: Cell<usize>,
}

impl List {
    const fn new() -> Self {
        Self {
            head: Cell::new(0),
            tail: Cell::new(0),
        }
    }

    #[inline]
    fn first(&self) -> usize {
        self.head.get()
    }

    fn pop_front(&self) -> Option<&'static Page> {
        let at = self.first();
        (at != 0).then(|| {
            let p = page(at);
            self.unlink(p);
            p
        })
    }

    fn push_front(&self, p: &Page) {
        let first = self.head.get();
        p.prev.store(0, Relaxed);
        p.next.store(first, Relaxed);
        if first == 0 {
            self.tail.set(addr(p));
        } else {
            page(first).prev.store(addr(p), Relaxed);
        }
        self.head.set(addr(p));
    }

    fn push_back(&self, p: &Page) {
        let last = self.tail.get();
        p.next.store(0, Relaxed);
        p.prev.store(last, Relaxed);
        if last == 0 {
            self.head.set(addr(p));
        } else {
            page(last).next.store(addr(p), Relaxed);
        }
        self.tail.set(addr(p));
    }

    fn unlink(&self, p: &Page) {
        let (prev, next) = (p.prev.load(Relaxed), p.next.load(Relaxed));
        if prev == 0 {
            self.head.set(next);
        } else {
            page(prev).next.store(next, Relaxed);
        }
        if next == 0 {
            self.tail.set(prev);
        } else {
            page(next).prev.store(prev, Relaxed);
        }
    }

    fn clear(&self) {
        self.head.set(0);
        self.tail.set(0);
    }
}

/// A moment of waiting for the free that is telling the owner of `p`, whose
/// remote word is `w`; false when it is not worth going on: the thread that
/// frees may be no more.
fn await_freeing(p: &Page, w: usize, wait: &mut Wait) -> bool {
    if w & STUCK != 0 {
        return false;
    }
    if wait.pause() {
        return true;
    }
    // Moved on meanwhile: the caller looks again.
    p.remote
        .compare_exchange(w, w | STUCK, Relaxed, Relaxed)
        .is_err()
}

/// Sets the mark of `p`, keeping its remote list; waits out a free that is
/// telling the owner. False, the mark not set, if that free does not finish.
#[must_use]
fn set_mark(p: &Page, mark: usize) -> bool {
    let mut wait = Wait::new();
    let mut w = p.remote.load(Relaxed);
    loop {
        if w & MARKS == FREEING {
            if !await_freeing(p, w, &mut wait) {
                return false;
            }
            w = p.remote.load(Relaxed);
            continue;
        }
        match p
            .remote
            .compare_exchange_weak(w, (w & !MARKS) | mark, AcqRel, Relaxed)
        {
            Ok(_) => return true,
            Err(now) => w = now,
        }
    }
}

/// Takes the blocks other threads freed back into `local`, the mark kept;
/// how many.
fn collect(p: &Page) -> usize {
    let mut w = p.remote.load(Relaxed);
    loop {
        if w & !FLAGS == 0 {
            return 0;
        }
        match p
            .remote
            .compare_exchange_weak(w, w & FLAGS, Acquire, Relaxed)
        {
            Ok(_) => break,
            Err(now) => w = now,
        }
    }
    let first = w & !FLAGS;
    let mut list = first;
    let mut n = 1;
    // SAFETY: blocks on the remote list are free and ours; their first
    // word links the list (written before the release of the push).
    unsafe {
        loop {
            let next = (list as *const usize).read();
            if next == 0 {
                break;
            }
            list = next;
            n += 1;
        }
        (list as *mut usize).write(p.local.load(Relaxed));
    }
    p.local.store(first, Relaxed);
    p.used.store(p.used.load(Relaxed) - n, Relaxed);
    n
}

/// The first block of `p`'s own free list, if any: the owner's alone.
#[inline(always)]
fn pop_local(p: &Page) -> Option<usize> {
    let block = p.local.load(Relaxed);
    if block == 0 {
        return None;
    }
    // SAFETY: a block on the free list is free; its first word is the next.
    p.local
        .store(unsafe { (block as *const usize).read() }, Relaxed);
    p.used.store(p.used.load(Relaxed) + 1, Relaxed);
    Some(block)
}

/// A block from `p`, if it has room.
fn take_from(p: &Page) -> Option<usize> {
    if let Some(block) = pop_local(p) {
        return Some(block);
    }
    if collect(p) > 0 {
        return pop_local(p);
    }
    let size = class_size(p.class.load(Relaxed));
    let bump = p.bump.load(Relaxed);
    if bump + size <= PAGE {
        p.bump.store(bump + size, Relaxed);
        p.used.store(p.used.load(Relaxed) + 1, Relaxed);
        let seg = segment_of(addr(p));
        return Some(page_start(seg, page_of(seg, p)) + bump);
    }
    None
}

/// Marks full page `p` delayed, so the next free from another thread tells
/// the owner; false if blocks came back in the meantime (then the page has
/// room again).
fn mark_full(h: &Heap, p: &Page) -> bool {
    // A page made while the lists could not be had has none to tell.
    if h.ended.get() || h.delayed.get() == 0 || p.heap.load(Relaxed) == 0 {
        return true;
    }
    let mut wait = Wait::new();
    let mut w = p.remote.load(Relaxed);
    loop {
        if w & !FLAGS != 0 {
            return false;
        }
        match w & MARKS {
            FREEING => {
                if !await_freeing(p, w, &mut wait) {
                    return true;
                }
                w = p.remote.load(Relaxed);
            }
            USE_DELAY | NEVER_DELAY => return true,
            _ => match p
                .remote
                .compare_exchange_weak(w, USE_DELAY, AcqRel, Relaxed)
            {
                Ok(_) => return true,
                Err(now) => w = now,
            },
        }
    }
}

/// A block of `class` for the calling thread, null if the system has no
/// memory.
#[cfg(test)]
fn alloc(class: usize) -> *mut u8 {
    alloc_for(class, 0)
}

#[cfg(test)]
unsafe fn free(block: *mut u8) {
    // SAFETY: by the caller.
    unsafe { free_for(block, 0) }
}

/// `waste` is what the block has past the bytes asked for ([`note_rounding`]).
#[inline]
pub(crate) fn alloc_for(class: usize, waste: i64) -> *mut u8 {
    HEAP.with(|h| {
        // The common take, from the free list of the first page with room.
        let at = h.avail[class].first();
        if at != 0
            && let Some(block) = pop_local(page(at))
        {
            note(h, waste);
            return block as *mut u8;
        }
        alloc_slow(h, class, waste)
    })
}

#[inline(never)]
fn alloc_slow(h: &Heap, class: usize, waste: i64) -> *mut u8 {
    let block = take(h, class);
    if !block.is_null() {
        note(h, waste);
    }
    // A thread past its end (a destructor that allocates after ours) gives
    // its segment up at once: the block stays good, the segment waits for a
    // thread to adopt it, nothing stays with a heap that no destructor will
    // abandon. (Its lists are then empty, so its takes all come here.)
    if h.ended.get() {
        give_up(h);
    }
    block
}

/// Bytes of the live small blocks' classes past what they asked for, sent
/// by every thread in steps of 64 KiB.
static ROUNDING: AtomicI64 = AtomicI64::new(0);

#[inline]
fn note(h: &Heap, bytes: i64) {
    let now = h.unsent.get() + bytes;
    if now.unsigned_abs() >= 64 << 10 {
        ROUNDING.fetch_add(now, Relaxed);
        h.unsent.set(0);
    } else {
        h.unsent.set(now);
    }
}

/// A live block's rounding changed by `bytes` (resized in place).
pub(crate) fn note_rounding(bytes: i64) {
    let _ = HEAP.try_with(|h| note(h, bytes));
}

/// The rounding of the live small blocks, as far as the threads have sent it.
pub(crate) fn rounding() -> i64 {
    ROUNDING.load(Relaxed)
}

/// A block of `class` from heap `h`.
fn take(h: &Heap, class: usize) -> *mut u8 {
    start(h);
    let (avail, full) = (&h.avail[class], &h.full[class]);
    loop {
        loop {
            loop {
                let at = avail.first();
                if at == 0 {
                    break;
                }
                let p = page(at);
                if let Some(block) = take_from(p) {
                    return block as *mut u8;
                }
                if mark_full(h, p) {
                    avail.unlink(p);
                    full.push_back(p);
                    p.state.store(FULL, Relaxed);
                }
            }
            // The blocks other threads freed in full pages bring their
            // pages back; then a new page.
            if !take_delayed(h) {
                break;
            }
        }
        let Some(p) = new_page(h, class) else {
            return std::ptr::null_mut();
        };
        avail.push_front(p);
        if let Some(block) = take_from(p) {
            return block as *mut u8;
        }
        // An orphan adopted from another heap may have no room: it goes
        // with the full pages at the next look, and a page comes again.
    }
}

/// Frees, on the owner, the blocks of the heap's `delayed` list; whether
/// there were any.
fn take_delayed(h: &Heap) -> bool {
    let at = h.delayed.get();
    if at == 0 {
        return false;
    }
    // SAFETY: a list is never freed.
    let mut list = unsafe { &*(at as *const AtomicUsize) }.swap(0, Acquire);
    if list == 0 {
        return false;
    }
    while list != 0 {
        // SAFETY: a block on the delayed list is free and of one of the
        // heap's pages; its first word links the list.
        let next = unsafe { (list as *const usize).read() };
        let seg = segment_of(list);
        local_free(h, seg, &seg.pages[page_index(list)], list);
        list = next;
    }
    true
}

/// Gives the heap its id and arms the destructor that abandons it.
fn start(h: &Heap) {
    if h.id.get() != 0 {
        return;
    }
    h.id.set(NEXT_ID.fetch_add(1, Relaxed));
    // Arming it may allocate (the list of destructors): the id is set, so
    // that take does not come back here.
    let _ = END.try_with(|_| ());
}

/// Frees `block`, a block from [`alloc`].
///
/// # Safety
/// `block` came from [`alloc_for`] and nothing uses it any more.
#[inline]
pub(crate) unsafe fn free_for(block: *mut u8, waste: i64) {
    let at = block as usize;
    let seg = segment_of(at);
    let p = &seg.pages[page_index(at)];
    let local = HEAP
        .try_with(|h| {
            note(h, -waste);
            // A heap not started has id 0, which owns no page with blocks.
            let local = p.owner.load(Acquire) == h.id.get();
            if local {
                local_free(h, seg, p, at);
            } else {
                // A thread that only frees starts its heap too: its end then
                // sends the rounding it has not sent yet.
                start(h);
            }
            local
        })
        .unwrap_or(false);
    if !local {
        // SAFETY: by the caller.
        unsafe { remote_free(p, block) };
    }
}

/// Frees `block` of page `p`, which another heap owns.
///
/// # Safety
/// As [`free_for`].
#[inline(never)]
unsafe fn remote_free(p: &Page, block: *mut u8) {
    let at = block as usize;
    let mut wait = Wait::new();
    let mut w = p.remote.load(Relaxed);
    loop {
        match w & MARKS {
            USE_DELAY => {
                // The right to tell the owner: the page stays marked
                // `FREEING` until the block is on the heap's list, so the
                // owner does not let the heap go in between.
                if let Err(now) =
                    p.remote
                        .compare_exchange_weak(w, (w & !MARKS) | FREEING, Acquire, Relaxed)
                {
                    w = now;
                    continue;
                }
                let delayed = p.heap.load(Acquire);
                // SAFETY: `heap` is the owner heap's `delayed` list, set
                // before the page was marked and never freed. It goes to
                // another heap only after its thread has turned every page
                // to `NEVER_DELAY`, which waits for `FREEING` to end.
                let delayed = unsafe { &*(delayed as *const AtomicUsize) };
                let mut head = delayed.load(Relaxed);
                loop {
                    // SAFETY: by the caller the block is free; its first
                    // word links the list.
                    unsafe { block.cast::<usize>().write(head) };
                    match delayed.compare_exchange_weak(head, at, Release, Relaxed) {
                        Ok(_) => break,
                        Err(now) => head = now,
                    }
                }
                // Back to `NO_DELAY`, the remote list kept: the next frees
                // go on the page (not `set_mark`, which waits out `FREEING`).
                let mut w = p.remote.load(Relaxed);
                loop {
                    match p.remote.compare_exchange_weak(
                        w,
                        (w & !FLAGS) | NO_DELAY,
                        Release,
                        Relaxed,
                    ) {
                        Ok(_) => return,
                        Err(now) => w = now,
                    }
                }
            }
            FREEING => {
                // The block is left where it is if that free does not finish.
                if !await_freeing(p, w, &mut wait) {
                    return;
                }
                w = p.remote.load(Relaxed);
            }
            mark => {
                // SAFETY: by the caller the block is free; its first word links it.
                unsafe { block.cast::<usize>().write(w & !FLAGS) };
                match p
                    .remote
                    .compare_exchange_weak(w, at | mark, Release, Relaxed)
                {
                    Ok(_) => return,
                    Err(now) => w = now,
                }
            }
        }
    }
}

#[inline]
fn local_free(h: &Heap, seg: &Segment, p: &Page, at: usize) {
    // SAFETY: the block is free and ours; its first word links the list.
    unsafe { (at as *mut usize).write(p.local.load(Relaxed)) };
    p.local.store(at, Relaxed);
    let used = p.used.load(Relaxed) - 1;
    p.used.store(used, Relaxed);
    // Nothing to do for the only page of its list that empties: it stays.
    let linked = p.prev.load(Relaxed) | p.next.load(Relaxed) != 0;
    if (used == 0 && linked) || p.state.load(Relaxed) == FULL {
        moved(h, seg, p, used);
    }
}

/// `p` was full, or has its last block back.
#[inline(never)]
fn moved(h: &Heap, seg: &Segment, p: &Page, used: usize) {
    let class = p.class.load(Relaxed);
    if p.state.load(Relaxed) == FULL {
        h.full[class].unlink(p);
        // Behind the pages with room: it gathers more freed blocks before
        // its turn, instead of being full again at the next take.
        h.avail[class].push_back(p);
        p.state.store(AVAIL, Relaxed);
    }
    // Every block back: to the segment, unless it is the only page of the
    // class with room (a take and a free in turn would retire and start it
    // over and over).
    let only = h.avail[class].first() == addr(p) && p.next.load(Relaxed) == 0;
    if used == 0 && !only {
        h.avail[class].unlink(p);
        retire(h, seg, page_of(seg, p));
    }
}

/// Page `i` of `seg`, with no block out and no free telling its heap, is
/// free in its segment: the one place a page becomes free.
fn free_page(seg: &Segment, i: usize) {
    let p = &seg.pages[i];
    p.state.store(FREE, Relaxed);
    p.local.store(0, Relaxed);
    p.bump.store(0, Relaxed);
    p.freed_at.store(PERIOD.load(Relaxed), Relaxed);
    p.owner.store(FREE_OWNER, Release);
    // Under the list's lock: once the bit is set the segment may be all
    // free, and `give_back` takes this lock before it looks; the bit, then
    // the flag (see [`prune`], which reads them the other way round).
    // Without the lock the page is free all the same, for its segment's
    // owner; only the walks do not find it.
    let list = lock(&FREE_MADE);
    seg.free.fetch_or(1 << i, SeqCst);
    if let Some(mut list) = list {
        join(&mut list, seg, &FREE_MADE_KIND);
    }
}

/// Gives page `i` of `seg`, with no block out, back to its segment.
fn retire(h: &Heap, seg: &Segment, i: usize) {
    let p = &seg.pages[i];
    // A free from another thread may still be telling the heap about the
    // last block (`FREEING`): wait it out, so its last step does not undo
    // the mark the page's next owner sets (mimalloc waits the same way).
    // The page stays out of use if it does not finish.
    if !set_mark(p, NEVER_DELAY) {
        return;
    }
    // In the heap's list of segments with free pages only if the segment
    // is the heap's: a page taken from another's goes back to it. Looked
    // at first: once the page is free, another's segment may go back to
    // the system.
    let mine = seg.owner.load(Acquire) == h.id.get();
    free_page(seg, i);
    if mine {
        list_free(h, seg);
    }
}

fn list_free(h: &Heap, seg: &Segment) {
    if seg.listed.swap(1, Relaxed) == 0 {
        seg.next_free.store(h.with_free.get(), Relaxed);
        h.with_free.set(std::ptr::from_ref(seg) as usize);
    }
}

/// Pages a sweep looks at per class.
const SWEEP: usize = 4;

/// Before a new page: the pages with room of every class take back what
/// other threads freed in them, and those with no block out go back to
/// their segments (the only page of a class with room stays). Without it a
/// page whose blocks other threads free, in a class its owner no longer
/// takes, would wait for them forever. At most `SWEEP` pages a class: a
/// cost per new page, not per take.
fn sweep(h: &Heap) {
    for avail in &h.avail {
        let mut at = avail.first();
        for _ in 0..SWEEP {
            if at == 0 {
                break;
            }
            let p = page(at);
            let next = p.next.load(Relaxed);
            collect(p);
            let only = avail.first() == at && next == 0;
            if p.used.load(Relaxed) == 0 && !only {
                avail.unlink(p);
                let seg = segment_of(at);
                retire(h, seg, page_of(seg, p));
            }
            at = next;
        }
    }
}

/// Takes free page `i` of `seg` (clears its bit); false if someone took it.
fn claim(seg: &Segment, i: usize) -> bool {
    seg.free.fetch_and(!(1 << i), AcqRel) & (1 << i) != 0
}

/// A fresh page of `class` for `h`.
fn new_page(h: &Heap, class: usize) -> Option<&'static Page> {
    // A slow path: the clock of the decay is looked at here too, so a
    // process that only takes small blocks decays as well.
    crate::hold::tick();
    sweep(h);
    // Made memory first, wherever it is in the process: a page made and
    // free in the heap's segments; a segment another thread gave up; a
    // page made and free, or orphaned, in any segment; a page never made
    // only when there is none, so a pool's thread that takes more this
    // time does not make pages while another thread holds free ones.
    if let Some(p) = take_free(h, class, true) {
        return Some(p);
    }
    // One at a time: a segment taken and then not looked at would be owned
    // and not listed.
    let others: [fn(&Heap) -> Option<&'static Segment>; 2] = [adopt, spare];
    for other in others {
        let Some(seg) = other(h) else {
            continue;
        };
        list_free(h, seg);
        // An adopted segment may bring pages of the class with blocks out:
        // the first one goes back to `take` (which puts it in front).
        if let Some(p) = h.avail[class].pop_front() {
            return Some(p);
        }
        if let Some(p) = take_free(h, class, true) {
            return Some(p);
        }
    }
    if let Some(p) = steal(h, class) {
        return Some(p);
    }
    if let Some(p) = take_free(h, class, false) {
        return Some(p);
    }
    let seg = fresh(h)?;
    list_free(h, seg);
    take_free(h, class, false)
}

/// Gives free page `i` of `seg`, taken, to `class` of `h`; `None` if its
/// memory cannot be made.
fn give_page(h: &Heap, seg: &Segment, i: usize, class: usize) -> Option<&'static Page> {
    if !make(seg, i) {
        seg.free.fetch_or(1 << i, Release);
        return None;
    }
    let p = page(addr(&seg.pages[i]));
    p.class.store(class, Relaxed);
    p.state.store(AVAIL, Relaxed);
    p.local.store(0, Relaxed);
    p.used.store(0, Relaxed);
    p.bump.store(0, Relaxed);
    p.heap.store(delayed_of(h), Release);
    // No block of a free page is out: nothing frees into it now.
    p.remote
        .store(if h.ended.get() { NEVER_DELAY } else { NO_DELAY }, Release);
    p.owner.store(h.id.get(), Release);
    Some(p)
}

/// Whether `seg` has no free page. Seen again under `EVERY` when it seems
/// so: `decay` takes a free bit and gives it back under that lock, and a
/// page it gives back must keep its segment in its heap's list.
fn no_free_page(seg: &Segment) -> bool {
    seg.free.load(Acquire) == 0 && lock(&EVERY).is_some_and(|_every| seg.free.load(Acquire) == 0)
}

/// A free page of `h`'s segments given to `class`, made if `made_only`.
fn take_free(h: &Heap, class: usize, made_only: bool) -> Option<&'static Page> {
    let mut prev = 0;
    let mut at = h.with_free.get();
    while at != 0 {
        let seg = segment_of(at);
        let next = seg.next_free.load(Relaxed);
        loop {
            let mut free = seg.free.load(Acquire);
            if made_only {
                free &= seg.made.load(Acquire) & ALL_FREE;
            }
            if free == 0 {
                break;
            }
            let i = free.trailing_zeros() as usize;
            // `decay`, or a heap taking pages from any segment, may take
            // it first: then another bit, or this one later.
            if claim(seg, i) {
                return give_page(h, seg, i, class);
            }
        }
        // No free page left: out of the list, wherever it is, so a walk
        // costs the segments with free pages, not the heap.
        if no_free_page(seg) {
            if prev == 0 {
                h.with_free.set(next);
            } else {
                segment_of(prev).next_free.store(next, Relaxed);
            }
            seg.listed.store(0, Relaxed);
        } else {
            prev = at;
        }
        at = next;
    }
    None
}

/// A page made and free in any segment, or orphaned by an ended heap, for
/// `class` of `h`: walked under the lock of every segment, so none goes
/// back to the system meanwhile. An orphan of another class is adopted on
/// the way, its blocks taken back, and goes to its own class.
fn steal(h: &Heap, class: usize) -> Option<&'static Page> {
    // Under `EVERY`, so no segment goes back to the system meanwhile.
    let every = lock(&EVERY)?;
    let mut list = lock(&FREE_MADE)?;
    if *list == 0 {
        drop((list, every));
        return steal_orphans(h, class);
    }
    WALKS.fetch_add(1, Relaxed);
    let mut at = *list;
    while at != 0 {
        looked();
        let seg = segment_of(at);
        let next = seg.free_made.next.load(Relaxed);
        let mut free = seg.free.load(Acquire) & seg.made.load(Acquire) & ALL_FREE;
        while free != 0 {
            let i = free.trailing_zeros() as usize;
            free &= free - 1;
            if claim(seg, i) {
                drop((list, every));
                return give_page(h, seg, i, class);
            }
        }
        prune(&mut list, seg, &FREE_MADE_KIND);
        at = next;
    }
    drop((list, every));
    EMPTY_WALKS.fetch_add(1, Relaxed);
    steal_orphans(h, class)
}

/// The orphans of the segments that have some adopted by `h`, the first
/// one of `class` returned (out of the lists: the caller puts it in; it may have no room,
/// and then `take` moves it to the full pages and asks again).
fn steal_orphans(h: &Heap, class: usize) -> Option<&'static Page> {
    // Under `EVERY`, so no segment goes back to the system meanwhile.
    let every = lock(&EVERY)?;
    let mut list = lock(&ORPHANED)?;
    if *list == 0 {
        return None;
    }
    WALKS.fetch_add(1, Relaxed);
    let mut at = *list;
    let mut found = None;
    let mut adopted_any = false;
    while at != 0 {
        looked();
        let seg = segment_of(at);
        let next = seg.orphaned.next.load(Relaxed);
        for i in 1..PAGES {
            let (adopted, p) = adopt_page(h, seg, i);
            adopted_any |= adopted;
            if let Some(p) = p {
                if found.is_none() && p.class.load(Relaxed) == class {
                    // The caller puts it in the list, at the front.
                    found = Some(p);
                } else {
                    h.avail[p.class.load(Relaxed)].push_back(p);
                }
            }
        }
        prune(&mut list, seg, &ORPHANED_KIND);
        at = next;
    }
    drop((list, every));
    if !adopted_any {
        EMPTY_WALKS.fetch_add(1, Relaxed);
    }
    found
}

/// Page `i` of `seg`, just made `h`'s from an orphan or with its segment:
/// its remote list taken back; with no block out, back to the segment,
/// else returned for the caller to put in its class's list.
fn reclaim_page(h: &Heap, seg: &Segment, i: usize) -> Option<&'static Page> {
    let p = page(addr(&seg.pages[i]));
    // The mark first: a free still telling the old heap must be over before
    // the page names another list.
    if !set_mark(p, if h.ended.get() { NEVER_DELAY } else { NO_DELAY }) {
        // Nobody's from now on: its blocks are freed onto it and stay.
        p.owner.store(LEFT, Release);
        return None;
    }
    p.heap.store(delayed_of(h), Release);
    collect(p);
    if p.used.load(Relaxed) == 0 {
        retire(h, seg, i);
        return None;
    }
    p.state.store(AVAIL, Relaxed);
    Some(p)
}

/// An abandoned segment, made `h`'s: its pages' lists taken back, its
/// pages with no block out given back to it.
fn adopt(h: &Heap) -> Option<&'static Segment> {
    let seg = {
        let mut head = lock(&ABANDONED)?;
        if *head == 0 {
            return None;
        }
        let seg = segment_of(*head);
        *head = seg.next.load(Relaxed);
        seg
    };
    own(h, seg);
    // Its orphans become `h`'s; pages another heap took stay that heap's.
    for i in 1..PAGES {
        if let (_, Some(p)) = adopt_page(h, seg, i) {
            h.avail[p.class.load(Relaxed)].push_back(p);
        }
    }
    Some(seg)
}

/// Page `i` of `seg` made `h`'s if it is an orphan: whether it was, and
/// the page if it has blocks out (an empty one goes back to its segment).
fn adopt_page(h: &Heap, seg: &Segment, i: usize) -> (bool, Option<&'static Page>) {
    let owner = &seg.pages[i].owner;
    let adopted = owner.load(Relaxed) == ORPHAN
        && owner
            .compare_exchange(ORPHAN, h.id.get(), AcqRel, Relaxed)
            .is_ok();
    (adopted, adopted.then(|| reclaim_page(h, seg, i)).flatten())
}

fn own(h: &Heap, seg: &'static Segment) {
    seg.owner.store(h.id.get(), Release);
    seg.next.store(h.segments.get(), Relaxed);
    h.segments.set(std::ptr::from_ref(seg) as usize);
    seg.listed.store(0, Relaxed);
}

fn spare(h: &Heap) -> Option<&'static Segment> {
    let seg = {
        let mut spare = lock(&SPARE)?;
        if spare.0 == 0 {
            return None;
        }
        let seg = segment_of(spare.0);
        spare.0 = seg.next.load(Relaxed);
        spare.1 -= 1;
        seg
    };
    own(h, seg);
    Some(seg)
}

/// A new segment from the system.
fn fresh(h: &Heap) -> Option<&'static Segment> {
    let base = os::reserve()?;
    if !os::make(base, HEADER) {
        os::release(base);
        return None;
    }
    MADE.fetch_add(HEADER as i64, Relaxed);
    // SAFETY: `base` starts `HEADER` made bytes, zeroed by the system: a
    // zeroed `Segment` is a valid one (atomics at 0), so the reference
    // is to an initialised value; the fields set below are its own.
    let seg = unsafe { &*(base as *const Segment) };
    seg.made.store(1, Relaxed);
    seg.free.store(ALL_FREE, Release);
    match lock(&EVERY) {
        Some(mut every) => push(&mut every, seg, |s| &s.every),
        // Out of the list of every segment: never given back.
        None => seg.unlisted.store(true, Relaxed),
    }
    own(h, seg);
    Some(seg)
}

/// Pages made, anew or again after a decay.
static PAGES_MADE: AtomicU64 = AtomicU64::new(0);

pub(crate) fn pages_made() -> u64 {
    PAGES_MADE.load(Relaxed)
}

/// Makes the memory of page `i`, taken; false if the system has none.
fn make(seg: &Segment, i: usize) -> bool {
    if seg.made.load(Acquire) & (1 << i) != 0 {
        return true;
    }
    PAGES_MADE.fetch_add(1, Relaxed);
    if !os::make(page_start(seg, i), PAGE) {
        return false;
    }
    seg.made.fetch_or(1 << i, Release);
    MADE.fetch_add(PAGE as i64, Relaxed);
    true
}

/// One step of decay: the memory of every page free since before the last
/// step goes back to the system, whichever heap owns its segment, or none;
/// it costs the segments with a page made and free or an orphan one.
/// Emptied orphan pages are made free first.
/// Each page is taken for the moment as its owner takes one, so the owner
/// meanwhile takes another. Where the system cannot take memory back
/// (neither Windows nor unix) nothing does.
pub(crate) fn decay() {
    reclaim_orphans();
    let now = PERIOD.fetch_add(1, Relaxed) + 1;
    // `EVERY` held, so no segment goes back meanwhile; only the segments
    // with a page made and free.
    let (Some(every), Some(mut list)) = (lock(&EVERY), lock(&FREE_MADE)) else {
        return;
    };
    let mut at = *list;
    while at != 0 {
        looked();
        let seg = segment_of(at);
        let next = seg.free_made.next.load(Relaxed);
        let mut free = seg.free.load(Acquire) & seg.made.load(Acquire) & ALL_FREE;
        while free != 0 {
            let i = free.trailing_zeros() as usize;
            free &= free - 1;
            if seg.pages[i].freed_at.load(Relaxed) + 1 >= now || !claim(seg, i) {
                continue;
            }
            // Taken: no block of it is out and its owner cannot take it.
            // Where the system cannot take memory back, `unmake` says so.
            if seg.made.load(Acquire) & (1 << i) != 0 && os::unmake(page_start(seg, i), PAGE) {
                seg.made.fetch_and(!(1 << i), Release);
                MADE.fetch_sub(PAGE as i64, Relaxed);
            }
            seg.free.fetch_or(1 << i, Release);
        }
        prune(&mut list, seg, &FREE_MADE_KIND);
        at = next;
    }
    drop((list, every));
}

/// The orphan pages whose blocks other threads have all freed go back to
/// their segments, so the same decay and the next see them as free pages:
/// nothing else would until a heap walked for a page.
fn reclaim_orphans() {
    // `EVERY` held, so no segment goes back meanwhile.
    let (Some(every), Some(mut list)) = (lock(&EVERY), lock(&ORPHANED)) else {
        return;
    };
    let mut at = *list;
    while at != 0 {
        let seg = segment_of(at);
        let next = seg.orphaned.next.load(Relaxed);
        let mut had_frees = false;
        for (i, p) in seg.pages.iter().enumerate().skip(1) {
            // Only a page with blocks freed into it can have emptied.
            if p.owner.load(Relaxed) != ORPHAN
                || p.remote.load(Relaxed) & !FLAGS == 0
                || p.owner
                    .compare_exchange(ORPHAN, RECLAIMING, AcqRel, Relaxed)
                    .is_err()
            {
                continue;
            }
            had_frees = true;
            collect(p);
            if p.used.load(Relaxed) == 0 {
                free_page(seg, i);
            } else {
                p.owner.store(ORPHAN, SeqCst);
            }
        }
        if had_frees {
            looked();
            prune(&mut list, seg, &ORPHANED_KIND);
        }
        at = next;
    }
    drop((list, every));
}

/// The calling thread's heap gives its segments up: their pages stop
/// asking for delayed frees and the frees already asked for are taken;
/// segments with every page free become spares (or go back to the system
/// past [`SPARE_SEGMENTS`]), the others wait for a thread to adopt them.
pub(crate) fn abandon() {
    let _ = HEAP.try_with(give_up);
}

fn give_up(h: &Heap) {
    ROUNDING.fetch_add(h.unsent.replace(0), Relaxed);
    // The heap's pages, wherever they are: in its lists.
    let pages = |f: &mut dyn FnMut(&'static Page)| {
        for list in h.avail.iter().chain(h.full.iter()) {
            let mut at = list.first();
            while at != 0 {
                let p = page(at);
                at = p.next.load(Relaxed);
                f(p);
            }
        }
    };
    // First no page tells the heap any more, then what was told.
    let mut told = true;
    pages(&mut |p| told &= set_mark(p, NEVER_DELAY));
    take_delayed(h);
    // A free that did not finish may still reach the list: it is left to it,
    // and goes to no other heap.
    if !told {
        h.delayed.set(0);
    }
    // Taken back, so an empty page is seen as such: back to its segment,
    // else an orphan for the next heap. Nothing here allocates (it runs
    // inside the allocator), and the lists are read, not changed, until
    // they are cleared: `pages` reads a page's next before it hands it on,
    // and a heap that takes a page just given up links it in its own lists.
    // Under the list of orphans' lock, as `free_page` under its own: the
    // mark, then the flag.
    let mut orphaned = lock(&ORPHANED);
    pages(&mut |p| {
        collect(p);
        let at = addr(p);
        let seg = segment_of(at);
        if p.remote.load(Relaxed) & STUCK != 0 {
            // A free is still telling the heap: its last step would undo
            // the marks of the page's next owner, so it has none.
            p.owner.store(LEFT, Release);
        } else if p.used.load(Relaxed) == 0 {
            // Its marks are `NEVER_DELAY` already (above).
            free_page(seg, page_of(seg, p));
        } else {
            p.owner.store(ORPHAN, SeqCst);
            // Without the lock only who adopts the segment finds it.
            if let Some(orphaned) = &mut orphaned {
                join(orphaned, seg, &ORPHANED_KIND);
            }
        }
    });
    drop(orphaned);
    for list in h.avail.iter().chain(h.full.iter()) {
        list.clear();
    }
    h.with_free.set(0);
    let mut at = h.segments.replace(0);
    while at != 0 {
        let seg = segment_of(at);
        let next = seg.next.load(Relaxed);
        seg.owner.store(0, Release);
        seg.listed.store(0, Relaxed);
        if seg.free.load(Acquire) == ALL_FREE {
            // Without the lock the segment is left where it is.
            if let Some(mut spare) = lock(&SPARE) {
                if spare.1 < SPARE_SEGMENTS {
                    seg.next.store(spare.0, Relaxed);
                    spare.0 = at;
                    spare.1 += 1;
                } else {
                    drop(spare);
                    give_back(at);
                }
            }
        } else {
            abandoned(seg);
        }
        at = next;
    }
}

/// Puts `seg` in the abandoned list.
fn abandoned(seg: &Segment) {
    if let Some(mut head) = lock(&ABANDONED) {
        seg.next.store(*head, Relaxed);
        *head = std::ptr::from_ref(seg) as usize;
    }
}

/// A segment with every page free goes back to the system.
fn give_back(base: usize) {
    // The address, not a reference, comes in: no reference argument is
    // alive when the memory goes.
    let seg = segment_of(base);
    {
        // All three: no page of it becomes free or orphaned meanwhile, and
        // no walk is in it (see the order of the locks).
        let (Some(mut every), Some(mut orphaned), Some(mut free_made)) =
            (lock(&EVERY), lock(&ORPHANED), lock(&FREE_MADE))
        else {
            abandoned(seg);
            return;
        };
        // Also one not in the list of every segment stays.
        // A heap may have taken one of its pages since it was found free
        // (`steal` takes them under these locks): then it is abandoned.
        if seg.unlisted.load(Relaxed) || seg.free.load(Acquire) != ALL_FREE {
            drop((free_made, orphaned, every));
            abandoned(seg);
            return;
        }
        unlink(&mut every, seg, |s| &s.every);
        leave(&mut free_made, seg, &FREE_MADE_KIND);
        leave(&mut orphaned, seg, &ORPHANED_KIND);
        let made = seg.made.load(Acquire);
        let bytes = (made & ALL_FREE).count_ones() as usize * PAGE + HEADER;
        MADE.fetch_sub(bytes as i64, Relaxed);
        os::release(base);
    }
}

/// Bytes of made memory in the segments that no block handed out uses:
/// the free blocks, the free pages, the descriptors. A block another
/// thread freed counts as used until its owner takes it back. Once a lock
/// was given up on, the count may be off.
#[must_use]
pub(crate) fn held() -> u64 {
    let Some(every) = lock(&EVERY) else {
        return 0;
    };
    let mut used = 0usize;
    let mut at = *every;
    while at != 0 {
        let seg = segment_of(at);
        for i in 1..PAGES {
            if seg.free.load(Acquire) & (1 << i) == 0 {
                let p = &seg.pages[i];
                used += p.used.load(Relaxed) * class_size(p.class.load(Relaxed));
            }
        }
        at = seg.every.next.load(Relaxed);
    }
    drop(every);
    u64::try_from(MADE.load(Relaxed) - used as i64).unwrap_or(0)
}

/// Memory from the system: segments reserved aligned to their size, pages
/// made on first use.
mod os {
    use super::SEGMENT;

    #[cfg(windows)]
    pub fn reserve() -> Option<usize> {
        use windows_sys::Win32::System::Memory::{
            MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        for _ in 0..8 {
            // SAFETY: a reservation of fresh address space, no memory touched.
            let wide =
                unsafe { VirtualAlloc(std::ptr::null(), 2 * SEGMENT, MEM_RESERVE, PAGE_NOACCESS) }
                    as usize;
            if wide == 0 {
                return None;
            }
            let aligned = wide.next_multiple_of(SEGMENT);
            // SAFETY: `wide` is the reservation just made, released whole;
            // then the aligned part inside it is reserved again, which can
            // fail if another thread took the range in between (retried).
            unsafe {
                VirtualFree(wide as *mut _, 0, MEM_RELEASE);
                let at = VirtualAlloc(aligned as *const _, SEGMENT, MEM_RESERVE, PAGE_READWRITE)
                    as usize;
                if at == aligned {
                    return Some(at);
                }
                if at != 0 {
                    VirtualFree(at as *mut _, 0, MEM_RELEASE);
                }
            }
        }
        None
    }

    #[cfg(windows)]
    pub fn make(at: usize, bytes: usize) -> bool {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, PAGE_READWRITE, VirtualAlloc};
        // SAFETY: `at .. at + bytes` is inside a reserved segment.
        !unsafe { VirtualAlloc(at as *const _, bytes, MEM_COMMIT, PAGE_READWRITE) }.is_null()
    }

    #[cfg(windows)]
    pub fn unmake(at: usize, bytes: usize) -> bool {
        use windows_sys::Win32::System::Memory::{MEM_DECOMMIT, VirtualFree};
        // SAFETY: `at .. at + bytes` is a free page of a segment, taken by
        // the caller: no block in it is out and nobody gives one from it.
        unsafe { VirtualFree(at as *mut _, bytes, MEM_DECOMMIT) != 0 }
    }

    #[cfg(windows)]
    pub fn release(at: usize) {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        // SAFETY: `at` is a reservation of `reserve`, with no block out.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    // Elsewhere the system's allocator gives the aligned block; its pages
    // are made when first touched, and `madvise` gives a free one back
    // (on unix): the next touch makes it again, zeroed.
    #[cfg(not(windows))]
    fn layout() -> std::alloc::Layout {
        std::alloc::Layout::from_size_align(SEGMENT, SEGMENT).expect("a valid layout")
    }

    #[cfg(not(windows))]
    pub fn reserve() -> Option<usize> {
        use std::alloc::GlobalAlloc;
        // SAFETY: a layout of non-zero size.
        let at = unsafe { std::alloc::System.alloc(layout()) };
        if at.is_null() {
            return None;
        }
        // Only the header must start zeroed; the pages are written before
        // they are read.
        // SAFETY: the block has `SEGMENT > HEADER` bytes.
        unsafe { at.write_bytes(0, super::HEADER) };
        Some(at as usize)
    }

    #[cfg(not(windows))]
    pub fn make(_at: usize, _bytes: usize) -> bool {
        true
    }

    #[cfg(unix)]
    pub fn unmake(at: usize, bytes: usize) -> bool {
        // Miri has no `madvise`.
        if cfg!(miri) {
            return false;
        }
        // Linux frees at once (`MADV_DONTNEED`); the other unixes take the
        // pages when they need them (`MADV_FREE`).
        #[cfg(any(target_os = "linux", target_os = "android"))]
        let advice = libc::MADV_DONTNEED;
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        let advice = libc::MADV_FREE;
        // SAFETY: `at .. at + bytes` is a free page of a segment, taken by
        // the caller, aligned to the system's page: no block in it is out,
        // and what is read there next is written first.
        unsafe { libc::madvise(at as *mut libc::c_void, bytes, advice) == 0 }
    }

    #[cfg(not(any(windows, unix)))]
    pub fn unmake(_at: usize, _bytes: usize) -> bool {
        false
    }

    #[cfg(not(windows))]
    pub fn release(at: usize) {
        use std::alloc::GlobalAlloc;
        // SAFETY: `at` came from `reserve` with `layout()`.
        unsafe { std::alloc::System.dealloc(at as *mut u8, layout()) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Requirement: every size up to 4 KiB has the least class that holds
    /// it, at most a quarter more past 64 bytes, and the classes go up.
    #[test]
    fn a_size_has_the_least_class_that_holds_it() {
        let mut last = 0;
        for size in 1..4096 {
            let c = class_of(size);
            assert!(c < CLASSES, "{size}: class {c}");
            let held = class_size(c);
            assert!(held >= size && held.is_multiple_of(16), "{size} in {held}");
            assert!(
                size <= 64 || (held - SLACK) * 4 <= size * 5 + 64,
                "{size} in {held}"
            );
            assert!(c == 0 || class_size(c - 1) < size, "{size}: not the least");
            assert!(c >= last);
            last = c;
        }
        assert_eq!(class_size(PLAIN - 1), 4096 + SLACK);
        // A power of two and a byte more: the class of the power of two.
        assert_eq!(class_size(class_of(1024 + 1)), 1024 + SLACK);
    }

    /// Requirement: a page that changes owner is given to one heap only.
    /// A thread leaves pages orphaned with blocks out and ends; a third
    /// thread frees those blocks from afar while two threads take blocks of
    /// the same class, contending for the orphans (one by the abandoned
    /// segment, one by `steal`): no block is handed to both, and every
    /// block keeps what its taker wrote. Many rounds.
    #[test]
    fn an_orphan_page_goes_to_one_heap() {
        use std::sync::{Arc, Barrier};
        let class = class_of(500);
        let size = class_size(class);
        for _ in 0..if cfg!(miri) { 3 } else { 300 } {
            let out: Vec<usize> =
                std::thread::spawn(move || (0..300).map(|_| alloc(class) as usize).collect())
                    .join()
                    .unwrap();
            let start = Arc::new(Barrier::new(3));
            let freer = {
                let start = Arc::clone(&start);
                std::thread::spawn(move || {
                    start.wait();
                    for at in out {
                        // SAFETY: taken by the ended thread, unused.
                        unsafe { free(at as *mut u8) };
                    }
                })
            };
            let takers: Vec<_> = (1..=2u8)
                .map(|mark| {
                    let start = Arc::clone(&start);
                    std::thread::spawn(move || {
                        start.wait();
                        let blocks: Vec<usize> = (0..300)
                            .map(|_| {
                                let b = alloc(class);
                                assert!(!b.is_null(), "a take failed: a page's lists broke");
                                // SAFETY: a block of `size` bytes just taken.
                                unsafe { b.write_bytes(mark, size) };
                                b as usize
                            })
                            .collect();
                        (mark, blocks)
                    })
                })
                .collect();
            freer.join().unwrap();
            let held: Vec<(u8, Vec<usize>)> =
                takers.into_iter().map(|t| t.join().unwrap()).collect();
            let mut all: Vec<usize> = held.iter().flat_map(|(_, b)| b.iter().copied()).collect();
            all.sort_unstable();
            let n = all.len();
            all.dedup();
            assert_eq!(all.len(), n, "a block was handed to two heaps");
            for (mark, blocks) in held {
                for at in blocks {
                    // SAFETY: still out, `size` bytes, written by its taker.
                    unsafe {
                        assert!(
                            (0..size).all(|k| (at as *const u8).add(k).read() == mark),
                            "a block lost what its taker wrote"
                        );
                        free(at as *mut u8);
                    }
                }
            }
        }
    }

    /// Requirement: when a thread ends, its pages leave its heap: one with
    /// a block out becomes an orphan another heap adopts, one with none
    /// goes back to its segment, free.
    #[test]
    fn an_ended_thread_leaves_its_pages() {
        let class = class_of(700);
        let (kept, freed, ended) = std::thread::spawn(move || {
            let kept = alloc(class) as usize;
            let ended = HEAP.with(|h| h.id.get());
            // A page of another class, all its blocks back before the end.
            let other = class_of(3000);
            let blocks: Vec<usize> = (0..3).map(|_| alloc(other) as usize).collect();
            let freed = blocks[0];
            for at in blocks {
                // SAFETY: taken just above, unused.
                unsafe { free(at as *mut u8) };
            }
            (kept, freed, ended)
        })
        .join()
        .unwrap();
        // Orphan, or already adopted by a heap of a test running alongside:
        // not the ended heap's.
        let owner = |at: usize| segment_of(at).pages[page_index(at)].owner.load(Acquire);
        assert_ne!(
            owner(kept),
            ended,
            "the page with a block out stayed the ended heap's"
        );
        assert_ne!(
            owner(freed),
            ended,
            "the emptied page stayed the ended heap's"
        );
        // SAFETY: still out, unused.
        unsafe { free(kept as *mut u8) };
    }

    /// Requirement: pages another thread emptied do not wait for a take of
    /// their class. A thread fills three pages of class A; another thread
    /// frees every block; the first then takes class B only, past a page.
    /// None of the three is left the first thread's, of class A, with
    /// blocks counted out: each is free in its segment, or already another
    /// page (here or of a heap alongside). Many rounds. Class A is one no
    /// other test here takes: an orphan of another test, adopted with a
    /// block still out, would be a page of A rightly not given back.
    #[test]
    fn emptied_pages_are_not_stuck() {
        let (a, b) = (class_of(1500), class_of(3000));
        assert!(class_of(1000) != a && class_of(700) != a && class_of(500) != a);
        let per = PAGE / class_size(a);
        for _ in 0..if cfg!(miri) { 3 } else { 200 } {
            let (give, take) = std::sync::mpsc::channel::<Vec<usize>>();
            let (done, wait) = std::sync::mpsc::channel::<()>();
            let owner = std::thread::spawn(move || {
                let id = HEAP.with(|h| {
                    start(h);
                    h.id.get()
                });
                let blocks: Vec<usize> = (0..3 * per).map(|_| alloc(a) as usize).collect();
                let pages: Vec<usize> = blocks.iter().map(|at| at & !(PAGE - 1)).collect();
                give.send(blocks).unwrap();
                wait.recv().unwrap();
                let other: Vec<usize> = (0..2 * PAGE / class_size(b))
                    .map(|_| alloc(b) as usize)
                    .collect();
                let stuck = pages.iter().any(|&start| {
                    let seg = segment_of(start);
                    let p = &seg.pages[page_index(start)];
                    p.owner.load(Acquire) == id
                        && p.class.load(Relaxed) == a
                        && p.used.load(Relaxed) > 0
                        && seg.free.load(Acquire) & (1 << page_index(start)) == 0
                });
                for at in other {
                    // SAFETY: taken just above, unused.
                    unsafe { free(at as *mut u8) };
                }
                stuck
            });
            for at in take.recv().unwrap() {
                // SAFETY: taken by the owner, unused.
                unsafe { free(at as *mut u8) };
            }
            done.send(()).unwrap();
            assert!(!owner.join().unwrap(), "an emptied page stayed stuck");
        }
    }

    /// Requirement: a walk of a heap's segments with free pages costs those
    /// segments, not the heap. Three segments of a heap lose every free page
    /// to other heaps (taken, as `steal` takes them) behind a fresh segment
    /// with no page made; a look for a made page leaves only the fresh one
    /// in the list.
    #[test]
    fn segments_with_no_free_page_leave_the_list() {
        std::thread::spawn(|| {
            HEAP.with(|h| {
                start(h);
                let mut taken = Vec::new();
                for _ in 0..3 {
                    let seg = fresh(h).expect("a segment");
                    list_free(h, seg);
                    let free = seg.free.load(Acquire);
                    assert!(free != 0 && claim_all(seg, free));
                    taken.push((seg, free));
                }
                list_free(h, fresh(h).expect("a segment"));
                assert!(take_free(h, class_of(1000), true).is_none());
                let mut listed = 0;
                let mut at = h.with_free.get();
                while at != 0 {
                    listed += 1;
                    at = segment_of(at).next_free.load(Relaxed);
                }
                assert_eq!(listed, 1, "segments with no free page stayed in the list");
                // The pages back, as never made: the segments go back whole.
                for (seg, free) in taken {
                    seg.free.fetch_or(free, Release);
                }
            });
        })
        .join()
        .unwrap();
    }

    fn claim_all(seg: &Segment, free: u64) -> bool {
        (0..64)
            .filter(|i| free & (1 << i) != 0)
            .all(|i| claim(seg, i))
    }

    /// Requirement: a walk for orphans costs the segments that may have one,
    /// not the process. Twenty segments with every page used, which a live
    /// thread keeps, are no orphans' segments, and a thread that ends with a
    /// block out leaves one orphan at least: a walk looks at no more
    /// segments than the list of those with orphans held just before (and
    /// what joins it meanwhile, from tests alongside).
    #[test]
    fn a_walk_for_orphans_costs_the_segments_with_one() {
        let class = class_of(2000);
        let per = PAGE / class_size(class);
        let (ready_tx, ready) = std::sync::mpsc::channel::<()>();
        let (stop_tx, stop) = std::sync::mpsc::channel::<()>();
        let holder = std::thread::spawn(move || {
            let blocks: Vec<usize> = (0..20 * (PAGES - 1) * per)
                .map(|_| alloc(class) as usize)
                .collect();
            ready_tx.send(()).unwrap();
            stop.recv().unwrap();
            for at in blocks {
                // SAFETY: taken just above, unused.
                unsafe { free(at as *mut u8) };
            }
        });
        ready.recv().unwrap();
        // One orphan at least: a thread ends with a block out. A test
        // alongside may adopt it first: then again, with a new one.
        let mut tries = 0;
        let (listed, looked) = loop {
            tries += 1;
            assert!(tries <= 50, "no orphan to walk for");
            let kept = std::thread::spawn(|| alloc(class_of(100)) as usize)
                .join()
                .unwrap();
            let seen = std::thread::spawn(move || {
                let mut listed = 0;
                let mut at = *lock(&ORPHANED).unwrap();
                while at != 0 {
                    listed += 1;
                    at = segment_of(at).orphaned.next.load(Relaxed);
                }
                let (before, walks) = (LOOKED.with(Cell::get), WALKS.load(Relaxed));
                HEAP.with(|h| {
                    start(h);
                    if let Some(p) = steal_orphans(h, class_of(100)) {
                        h.avail[class_of(100)].push_front(p);
                    }
                });
                let walked = WALKS.load(Relaxed) != walks;
                (listed, LOOKED.with(Cell::get) - before, walked)
            })
            .join()
            .unwrap();
            // SAFETY: taken by the ended thread, unused.
            unsafe { free(kept as *mut u8) };
            if let (listed, looked, true) = seen {
                break (listed, looked);
            }
        };
        stop_tx.send(()).unwrap();
        holder.join().unwrap();
        assert!(
            // The margin is for what tests alongside orphan meanwhile; it
            // stays under the holder's twenty.
            looked <= listed + 15,
            "{looked} segments looked at, {listed} with orphans"
        );
    }

    /// Requirement: the two ways an orphan is adopted, with its abandoned
    /// segment and by `steal`, never give one page to two heaps. A thread
    /// leaves orphans and ends; two threads start together, one adopting
    /// the segment, one stealing; the pages in their lists are disjoint.
    #[test]
    fn adopt_and_steal_never_share_a_page() {
        use std::sync::{Arc, Barrier};
        let class = class_of(500);
        // The pages of `class` in the calling thread's lists.
        let mine = move || {
            HEAP.with(|h| {
                let mut out = Vec::new();
                for list in [&h.avail[class], &h.full[class]] {
                    let mut at = list.first();
                    while at != 0 {
                        out.push(at);
                        at = page(at).next.load(Relaxed);
                    }
                }
                out
            })
        };
        for _ in 0..if cfg!(miri) { 3 } else { 200 } {
            // Orphans: pages with blocks out, their heap ended.
            // Orphans on most pages of a segment, so the two overlap.
            let out: Vec<usize> = std::thread::spawn(move || {
                (0..if cfg!(miri) { 5 * 127 } else { 60 * 127 })
                    .map(|_| alloc(class) as usize)
                    .collect()
            })
            .join()
            .unwrap();
            let go = Arc::new(Barrier::new(2));
            let by = |stealing: bool| {
                let go = Arc::clone(&go);
                std::thread::spawn(move || {
                    HEAP.with(start);
                    go.wait();
                    HEAP.with(|h| {
                        if stealing {
                            if let Some(p) = steal_orphans(h, class) {
                                h.avail[class].push_front(p);
                            }
                        } else {
                            let _ = adopt(h);
                        }
                    });
                    let pages = mine();
                    // Neither gives its pages up before both have looked.
                    go.wait();
                    flush_and_keep(pages)
                })
            };
            let (a, b) = (by(false), by(true));
            let (a, b) = (a.join().unwrap(), b.join().unwrap());
            assert!(a.iter().all(|p| !b.contains(p)), "a page went to two heaps");
            for at in out {
                // SAFETY: taken by the ended thread, unused.
                unsafe { free(at as *mut u8) };
            }
        }
    }

    /// The pages, and the calling thread's heap given up (its thread is
    /// about to end).
    fn flush_and_keep(pages: Vec<usize>) -> Vec<usize> {
        abandon();
        pages
    }

    /// Requirement: every segment a heap owns with a free page is in its
    /// list of segments with free pages, also when a new page found both an
    /// abandoned segment and a spare one: a segment owned and not listed
    /// has pages its heap never takes.
    #[test]
    fn an_owned_segment_with_free_pages_is_listed() {
        for _ in 0..if cfg!(miri) { 3 } else { 20 } {
            std::thread::spawn(|| {
                HEAP.with(|h| {
                    start(h);
                    // One segment into the abandoned list, one into the spares.
                    let a = fresh(h).expect("a segment");
                    let b = fresh(h).expect("a segment");
                    // The abandoned one has a made page, so it is served
                    // first.
                    assert!(make(a, 1));
                    h.segments.set(0);
                    a.owner.store(0, Release);
                    b.owner.store(0, Release);
                    abandoned(a);
                    {
                        let mut spare = lock(&SPARE).unwrap();
                        b.next.store(spare.0, Relaxed);
                        spare.0 = std::ptr::from_ref(b) as usize;
                        spare.1 += 1;
                    }
                    let class = class_of(100);
                    let p = new_page(h, class).expect("a page");
                    h.avail[class].push_front(p);
                    let mut at = h.segments.get();
                    while at != 0 {
                        let seg = segment_of(at);
                        assert!(
                            seg.free.load(Acquire) == 0 || seg.listed.load(Relaxed) == 1,
                            "an owned segment with free pages is not listed"
                        );
                        at = seg.next.load(Relaxed);
                    }
                });
            })
            .join()
            .unwrap();
        }
    }

    /// Requirement: the page of an ended thread whose blocks other threads
    /// have all freed goes back to its segment at the next decay, though
    /// nobody walks for a page.
    #[test]
    fn a_decay_takes_back_the_emptied_orphans() {
        let class = class_of(3500);
        for _ in 0..if cfg!(miri) { 3 } else { 50 } {
            let out: Vec<usize> =
                std::thread::spawn(move || (0..40).map(|_| alloc(class) as usize).collect())
                    .join()
                    .unwrap();
            for &at in &out {
                // SAFETY: taken by the ended thread, unused.
                unsafe { free(at as *mut u8) };
            }
            decay();
            for &at in &out {
                let p = &segment_of(at).pages[page_index(at)];
                // Free, or already given out again, possibly to a test
                // alongside that ended in turn (another class: only this
                // test takes this one).
                assert!(
                    p.owner.load(Acquire) != ORPHAN || p.class.load(Relaxed) != class,
                    "an emptied orphan page stayed out of its segment"
                );
            }
        }
    }

    /// Requirement: a thread that takes a block after its end (as a
    /// destructor after ours would) gives its pages up at once, so none
    /// stays with a heap no destructor will abandon: the block's page is an
    /// orphan; the block stays good and another thread frees it.
    #[test]
    fn a_take_after_the_end_gives_the_segment_up() {
        let class = class_of(1000);
        assert!(class_size(class) >= 1024);
        let at = std::thread::spawn(move || {
            let first = alloc(class) as usize;
            // The end, as `End` does it.
            HEAP.with(|h| h.ended.set(true));
            abandon();
            let after = alloc(class);
            assert!(!after.is_null());
            // SAFETY: a block of 1024 bytes just taken.
            unsafe { after.write_bytes(9, 1024) };
            // An orphan, or already adopted by a heap of a test running
            // alongside: not this heap's.
            assert_ne!(
                segment_of(after as usize).pages[page_index(after as usize)]
                    .owner
                    .load(Acquire),
                HEAP.with(|h| h.id.get()),
                "the page stayed with the ended heap"
            );
            // SAFETY: taken above, not used any more.
            unsafe { free(first as *mut u8) };
            after as usize
        })
        .join()
        .unwrap();
        // SAFETY: the block is still out and good.
        unsafe {
            assert_eq!((at as *const u8).add(1023).read(), 9);
            free(at as *mut u8);
        }
    }

    /// Requirement: a thread whose end no destructor of ours sees (its first
    /// take comes after its thread-local destructors have run) leaves nothing
    /// another thread writes to in its dead memory: the list a full page
    /// tells outlives the thread.
    #[test]
    fn a_thread_never_cleaned_up_leaves_its_delayed_list_alive() {
        let class = class_of(3000);
        let (out, heap) = std::thread::spawn(move || {
            // As if arming `End` had no effect: an id, and `start` does
            // not arm it.
            HEAP.with(|h| h.id.set(NEXT_ID.fetch_add(1, Relaxed)));
            // Enough for more than a page: the first ones are full.
            let out: Vec<usize> = (0..60).map(|_| alloc(class) as usize).collect();
            (out, HEAP.with(|h| std::ptr::from_ref(h) as usize))
        })
        .join()
        .unwrap();
        let p = &segment_of(out[0]).pages[page_index(out[0])];
        assert_eq!(
            p.remote.load(Acquire) & MARKS,
            USE_DELAY,
            "the page is full"
        );
        let told = p.heap.load(Acquire);
        assert!(
            !(heap..heap + size_of::<Heap>()).contains(&told),
            "a free would write in the ended thread's memory"
        );
        for at in out {
            // SAFETY: taken by the ended thread, unused.
            unsafe { free(at as *mut u8) };
        }
    }

    #[test]
    #[cfg(any(windows, miri))]
    fn a_free_that_never_finishes_telling_is_not_waited_for_for_ever() {
        std::thread::spawn(|| {
            let block = alloc(class_of(48));
            let at = block as usize;
            let p = &segment_of(at).pages[page_index(at)];
            // As a thread ended between the two steps of `remote_free`
            // leaves the page.
            p.remote.store(FREEING, Release);
            // SAFETY: a block of `alloc`, freed once, by another thread.
            std::thread::spawn(move || unsafe { free(at as *mut u8) })
                .join()
                .unwrap();
            assert_eq!(p.remote.load(Acquire), FREEING | STUCK);
            assert!(!set_mark(p, NEVER_DELAY));
            abandon();
            // The list the free may still reach goes to no other heap.
            assert_eq!(HEAP.with(|h| h.delayed.get()), 0);
        })
        .join()
        .unwrap();

        // With every block of the page back: not free for another owner
        // while the free may still come to its last step.
        std::thread::spawn(|| {
            let block = alloc(class_of(48));
            let at = block as usize;
            let seg = segment_of(at);
            let p = &seg.pages[page_index(at)];
            // SAFETY: a block of `alloc`, freed once, by its own thread.
            unsafe { free(block) };
            p.remote.store(FREEING, Release);
            abandon();
            assert_eq!(p.owner.load(Acquire), LEFT);
            assert_eq!(seg.free.load(Acquire) & (1 << page_index(at)), 0);
        })
        .join()
        .unwrap();
    }
}
