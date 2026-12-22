//! Blocks up to 64 KiB, from pages of blocks of one class, on the plan of
//! mimalloc (Leijen, Zorn, de Moura 2019, «free list sharding»; the pages
//! that nobody owns, as its version 3).
//!
//! - Every thread has a *heap*: for each class, the pages it takes blocks
//!   from. A take pops the free list of the first one, a free by the same
//!   thread pushes on it, and neither touches anything shared.
//! - A page with no block left is let go: it is nobody's, and costs its last
//!   owner nothing more. The first block that thread gives back brings it
//!   back; the others push theirs by one atomic operation ([`Remote`]), and
//!   who brings the page to an eighth free lists it for whoever needs its
//!   class next. A thread that ends lists its pages as well.
//! - A page whose blocks are all back is free for any class, its memory kept
//!   made. A decay gives back the memory of those free for a whole step.
//!
//! There are no locks here, and no thread waits for another (but where there is
//! `fork`, to make a new segment).
//!
//! [`Remote`]: crate::remote::Remote

use std::cell::Cell;
use std::sync::atomic::{
    AtomicI64, AtomicU32, AtomicU64,
    Ordering::{Acquire, Relaxed},
};

use crate::class::{self, slab_size};
use crate::remote::Given;
use crate::segment::{MADE, PAGE, POOLS, Page, Place, SEGMENTS, Segment, pool_of};

/// A list of a heap's pages, threaded through the descriptors: doubly linked,
/// so a page leaves in O(1), with its two ends.
struct List {
    head: Cell<usize>,
    tail: Cell<usize>,
}

/// The page at a descriptor's address.
#[inline(always)]
fn page(at: usize) -> &'static Page {
    // SAFETY: descriptors are at their segment's start, never given back.
    unsafe { &*(at as *const Page) }
}

fn addr(p: &Page) -> usize {
    std::ptr::from_ref(p).addr()
}

impl List {
    const fn new() -> Self {
        Self {
            head: Cell::new(0),
            tail: Cell::new(0),
        }
    }

    fn first(&self) -> Option<&'static Page> {
        let at = self.head.get();
        (at != 0).then(|| page(at))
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
}

/// A thread's heap: `const` and without a destructor, so reading it never
/// allocates, also while the thread ends.
struct Heap {
    /// Its number, never used again; [`UNSTARTED`] before its first page.
    id: Cell<u64>,
    /// The thread has ended: what it takes from now on is given up at once.
    ended: Cell<bool>,
    avail: [List; class::SLAB],
    /// Its segment in each pool, 0 for none.
    home: [Cell<usize>; POOLS.len()],
    /// Rounding of the blocks this thread took and freed, not sent yet.
    unsent: Cell<i64>,
    /// The class the next sweep starts from.
    swept: Cell<usize>,
}

/// The number of a heap with no page: no page has it as its owner.
const UNSTARTED: u64 = u64::MAX;

thread_local! {
    static HEAP: Heap = const {
        Heap {
            id: Cell::new(UNSTARTED),
            ended: Cell::new(false),
            avail: [const { List::new() }; class::SLAB],
            home: [const { Cell::new(0) }; POOLS.len()],
            unsent: Cell::new(0),
            swept: Cell::new(0),
        }
    };
    /// Its destructor runs when the thread ends, which then leaves what it has
    /// to the others, its cache of large blocks too.
    static END: End = const { End };
}

struct End;

impl Drop for End {
    fn drop(&mut self) {
        let _ = HEAP.try_with(|h| h.ended.set(true));
        crate::flush_thread();
    }
}

/// The decay step, counted by [`next_step`].
static STEP: AtomicU32 = AtomicU32::new(0);

/// Pages made, anew or again after a decay.
static PAGES_MADE: AtomicU64 = AtomicU64::new(0);

pub(crate) fn pages_made() -> u64 {
    PAGES_MADE.load(Relaxed)
}

/// Bytes of the live blocks' classes past what they asked for, as far as the
/// threads have sent them.
static ROUNDING: AtomicI64 = AtomicI64::new(0);

pub(crate) fn rounding() -> i64 {
    ROUNDING.load(Relaxed)
}

/// The rounding a thread keeps to itself.
const UNSENT: u64 = 64 << 10;

impl Heap {
    #[inline(always)]
    fn note(&self, bytes: i64) {
        self.unsent.set(self.unsent.get() + bytes);
    }

    /// Sends the rounding, past [`UNSENT`]: on the slow paths, so it may lag
    /// by what the blocks of a page add. At once if nobody will later.
    fn send(&self) {
        if self.unsent.get().unsigned_abs() >= UNSENT || self.ended.get() {
            ROUNDING.fetch_add(self.unsent.replace(0), Relaxed);
        }
    }

    /// Gives the heap its number and arms what gives it up at the end.
    fn start(&self) {
        if self.id.get() == UNSTARTED {
            static NEXT: AtomicU64 = AtomicU64::new(1);
            self.id.set(NEXT.fetch_add(1, Relaxed));
            #[cfg(all(unix, not(miri)))]
            crate::fork::watch();
            // Arming it may allocate: the number is set, so that take does not
            // come back here.
            let _ = END.try_with(|_| ());
        }
    }
}

/// The rounding of the live blocks changed by `bytes`, by a block that is
/// large or was resized in place.
pub(crate) fn note_rounding(bytes: i64) {
    let _ = HEAP.try_with(|h| {
        h.start();
        h.note(bytes);
        h.send();
    });
}

/// What the calling thread has is given up when it ends, from now on; false
/// if it has ended.
pub(crate) fn watch_end() -> bool {
    HEAP.try_with(|h| {
        h.start();
        !h.ended.get()
    })
    .unwrap_or(false)
}

/// What a block of `class` has past `size`.
#[inline(always)]
const fn waste(class: usize, size: usize) -> i64 {
    (slab_size(class) - size) as i64
}

/// The first block of the free list of `p`, the caller's page, if any.
#[inline(always)]
fn pop(p: &Page) -> Option<usize> {
    let block = p.local.load(Relaxed);
    if block == 0 {
        return None;
    }
    // SAFETY: a block on the free list is free; its first word is the next.
    let next = unsafe { (block as *const usize).read() };
    p.local.store(next, Relaxed);
    p.used.store(p.used.load(Relaxed) + 1, Relaxed);
    Some(block)
}

/// A block of `class` for `size` bytes, null if the system has no memory.
#[inline(always)]
pub(crate) fn alloc(class: usize, size: usize) -> *mut u8 {
    debug_assert!(class < class::SLAB);
    HEAP.with(|h| {
        // The common take, from the first page with room.
        if let Some(p) = h.avail[class].first()
            && let Some(block) = pop(p)
        {
            h.note(waste(class, size));
            return block as *mut u8;
        }
        alloc_slow(h, class, size)
    })
}

#[inline(never)]
fn alloc_slow(h: &Heap, class: usize, size: usize) -> *mut u8 {
    h.start();
    // A process that only takes small blocks decays too.
    crate::decay::turn();
    let block = crate::decay::or_relieve(|| take(h, class));
    if block.is_some() {
        h.note(waste(class, size));
        h.send();
    }
    // A thread past its end (a destructor that allocates after ours) keeps
    // nothing: no destructor would give it up. (Its lists are then empty, so
    // its takes all come here.)
    if h.ended.get() {
        give_up(h);
    }
    block.map_or(std::ptr::null_mut(), |at| at as *mut u8)
}

/// A block of `class` for `h`.
fn take(h: &Heap, class: usize) -> Option<usize> {
    let avail = &h.avail[class];
    loop {
        while let Some(p) = avail.first() {
            if let Some(block) = pop(p) {
                return Some(block);
            }
            if collect(p) {
                continue;
            }
            match carve(p, class) {
                Carved::Some => continue,
                Carved::NoMemory => return None,
                Carved::NoRoom => {}
            }
            // Every block is out: the page is let go, unless one comes back
            // in the meantime. Out of the list first: then it may be another's.
            avail.unlink(p);
            p.owner.store(0, Relaxed);
            if !p.remote.let_go(p.used.load(Relaxed).into(), false) {
                p.owner.store(h.id.get(), Relaxed);
                avail.push_front(p);
            }
        }
        avail.push_front(next_page(h, class)?);
    }
}

/// The list other threads gave back goes on the owner's; whether there was
/// one.
fn collect(p: &Page) -> bool {
    let Some((first, n)) = p.remote.collect() else {
        return false;
    };
    splice(p, first);
    p.used.store(p.used.load(Relaxed) - n as u16, Relaxed);
    true
}

/// Puts the list that starts at block number `first` before the owner's.
fn splice(p: &Page, first: u32) {
    let first = at_number(Place::of_page(p).start(), first);
    let rest = p.local.load(Relaxed);
    if rest != 0 {
        let mut last = first;
        // SAFETY: blocks on a page's list are free and the caller's; their
        // first word is the next.
        unsafe {
            loop {
                let next = (last as *const usize).read();
                if next == 0 {
                    break;
                }
                last = next;
            }
            (last as *mut usize).write(rest);
        }
    }
    p.local.store(first, Relaxed);
}

/// Blocks have numbers for the page's shared word: from 1, by the 16 bytes
/// they are all aligned to.
fn number_of(start: usize, at: usize) -> u32 {
    ((at - start) / 16) as u32 + 1
}

fn at_number(start: usize, number: u32) -> usize {
    start + (number as usize - 1) * 16
}

enum Carved {
    Some,
    NoRoom,
    NoMemory,
}

/// Bytes of blocks put on the free list at a time: enough that a take of
/// a new block is as quick as any other, few enough to touch no memory long
/// before its use.
const BATCH: usize = 4 << 10;

/// For blocks of which those bytes have few, as many as [`BATCH_BLOCKS`] up to
/// these: each touches a page of the system at most.
const BATCH_MOST: usize = 4 * BATCH;
const BATCH_BLOCKS: usize = 8;

/// The bytes put on the list at a time for blocks of `size`: one's at least.
const fn batch(size: usize) -> usize {
    let few = BATCH_BLOCKS * size;
    let bytes = if few < BATCH {
        BATCH
    } else if few < BATCH_MOST {
        few
    } else {
        BATCH_MOST
    };
    if bytes < size { size } else { bytes }
}

/// Puts the next blocks never handed out of `p`, of `class` and with an empty
/// free list, on it.
fn carve(p: &Page, class: usize) -> Carved {
    let size = slab_size(class);
    let place = Place::of_page(p);
    let bump = p.bump.load(Relaxed) as usize;
    // Counted without a division: small pages come by here often.
    let most = place.bytes().min(bump + batch(size));
    let (mut end, mut n) = (bump, 0);
    while end + size <= most {
        end += size;
        n += 1;
    }
    if n == 0 {
        return Carved::NoRoom;
    }
    let made = p.made.load(Relaxed) as usize;
    if end > made {
        if !place.make(end.next_multiple_of(PAGE)) {
            return Carved::NoMemory;
        }
        if made == 0 {
            PAGES_MADE.fetch_add(1, Relaxed);
        }
    }
    let first = place.start() + bump;
    for k in 0..n {
        let next = if k + 1 < n { first + (k + 1) * size } else { 0 };
        // SAFETY: a block of the page never handed out, its memory made.
        unsafe { ((first + k * size) as *mut usize).write(next) };
    }
    p.local.store(first, Relaxed);
    p.bump.store(end as u32, Relaxed);
    Carved::Some
}

/// A page of `class` for `h`: one listed, which has blocks of the class
/// already; else a free one, with memory before without.
fn next_page(h: &Heap, class: usize) -> Option<&'static Page> {
    sweep(h);
    let n = pool_of(class);
    let pool = &POOLS[n];
    let p = if let Some((place, first, live)) = pool.take_listed(class) {
        let p = place.page();
        if first != 0 {
            splice(p, first);
        }
        p.used.store(live as u16, Relaxed);
        p
    } else {
        let mut home = h.home[n].get();
        let place = pool.take_free(&mut home);
        h.home[n].set(home);
        let place = place?;
        place.set_class(class);
        place.page()
    };
    p.home.store(h.id.get(), Relaxed);
    p.owner.store(h.id.get(), Relaxed);
    Some(p)
}

/// Classes a sweep looks at, and pages of each.
const SWEEP_CLASSES: usize = 8;
const SWEEP_PAGES: usize = 4;

/// Before a new page: of some pages with room, those whose blocks are all
/// back, given by other threads too, are freed (but see [`spare`]). Without it a
/// page whose blocks other threads free, in a class its owner no
/// longer takes, would wait for them forever. A few classes in turn: a cost
/// per new page, not per take.
fn sweep(h: &Heap) {
    let from = h.swept.get();
    h.swept.set((from + SWEEP_CLASSES) % class::SLAB);
    for k in 0..SWEEP_CLASSES {
        let avail = &h.avail[(from + k) % class::SLAB];
        let mut at = avail.head.get();
        for _ in 0..SWEEP_PAGES {
            if at == 0 {
                break;
            }
            let p = page(at);
            at = p.next.load(Relaxed);
            // The list is not taken for less: it would be followed to its end.
            if p.remote.given() != p.used.load(Relaxed).into() {
                continue;
            }
            collect(p);
            if spare(p) {
                avail.unlink(p);
                free_page(p);
            }
        }
    }
}

/// Whether `p`, in its heap's list with no block out, is one too many there.
/// The only page of a class stays: a take and a free in turn would free it
/// and start it over and over. Not if it was used past its first bytes, as many
/// as the largest block has (a medium one): a thread that then does nothing
/// would keep them.
#[inline(always)]
fn spare(p: &Page) -> bool {
    p.prev.load(Relaxed) | p.next.load(Relaxed) != 0
        || p.bump.load(Relaxed) as usize > class::SLAB_MAX
}

/// Frees a page of the caller's, in no list and with no block out.
fn free_page(p: &Page) {
    Place::of_page(p).free(STEP.load(Relaxed));
}

/// Gives `block` back.
///
/// # Safety
/// `block` came from [`alloc`] with these numbers (or got its size in place),
/// and nothing uses it any more.
#[inline(always)]
pub(crate) unsafe fn free(block: *mut u8, class: usize, size: usize) {
    let at = block.addr();
    // SAFETY: by the caller.
    let p = unsafe { Place::of(at, class) }.page();
    let done = HEAP.try_with(|h| {
        h.note(-waste(class, size));
        if p.owner.load(Relaxed) != h.id.get() {
            return false;
        }
        // SAFETY: the block is free and ours; its first word links the list.
        unsafe { block.cast::<usize>().write(p.local.load(Relaxed)) };
        p.local.store(at, Relaxed);
        let used = p.used.load(Relaxed) - 1;
        p.used.store(used, Relaxed);
        if used == 0 && spare(p) {
            emptied(h, p, class);
        }
        true
    });
    if done != Ok(true) {
        // SAFETY: by the caller.
        unsafe { far_free(block, class) };
    }
}

#[inline(never)]
fn emptied(h: &Heap, p: &Page, class: usize) {
    h.avail[class].unlink(p);
    free_page(p);
    h.send();
}

/// Gives back a block of a page that is not the calling thread's, or not now.
///
/// # Safety
/// As [`free`].
#[inline(never)]
unsafe fn far_free(block: *mut u8, class: usize) {
    // SAFETY: by the caller.
    let place = unsafe { Place::of(block.addr(), class) };
    let p = place.page();
    let id = HEAP
        .try_with(|h| {
            // A thread that only frees starts its heap too: its end then sends
            // the rounding it has not sent yet.
            h.start();
            h.send();
            if h.ended.get() { UNSTARTED } else { h.id.get() }
        })
        .unwrap_or(UNSTARTED);
    let start = place.start();
    let given = p.remote.give(
        number_of(start, block.addr()),
        || p.home.load(Relaxed) == id,
        || {
            let all = place.bytes() / slab_size(class);
            (all - (all / 8).max(1)) as u32
        },
        |next| {
            let next = if next == 0 { 0 } else { at_number(start, next) };
            // SAFETY: by the caller the block is free; its first word links it.
            unsafe { block.cast::<usize>().write(next) };
        },
    );
    let Given::Taken { live, listed } = given else {
        return;
    };
    if listed {
        place.unlist();
    }
    if live == 0 {
        free_page(p);
        return;
    }
    p.local.store(block.addr(), Relaxed);
    p.used.store(live as u16, Relaxed);
    if p.home.load(Relaxed) == id {
        let _ = HEAP.try_with(|h| {
            p.owner.store(id, Relaxed);
            // Behind the others: it gathers more blocks before its turn.
            h.avail[class].push_back(p);
        });
    } else {
        leave(p);
    }
}

/// Leaves a page of the caller's, in no list, to who needs its class: listed,
/// or free if its blocks are all back.
fn leave(p: &Page) {
    let place = Place::of_page(p);
    p.owner.store(0, Relaxed);
    loop {
        collect(p);
        let live = p.used.load(Relaxed);
        if live == 0 {
            free_page(p);
            return;
        }
        if place.list(p.class.load(Relaxed).into(), live.into()) {
            return;
        }
    }
}

/// The calling thread's heap gives up its pages and its segments.
pub(crate) fn abandon() {
    let _ = HEAP.try_with(give_up);
}

fn give_up(h: &Heap) {
    ROUNDING.fetch_add(h.unsent.replace(0), Relaxed);
    for avail in &h.avail {
        while let Some(p) = avail.first() {
            avail.unlink(p);
            leave(p);
        }
    }
    for home in &h.home {
        let at = home.replace(0);
        if at != 0 {
            Segment::of(at).taken.store(false, Relaxed);
        }
    }
}

/// A step of decay begins: the pages free since before the last one are old.
pub(crate) fn next_step() {
    STEP.fetch_add(1, Relaxed);
}

/// Gives back the memory of the pages free since `steps` steps of decay ago or
/// before, from the segment `from` on, counted over all the pools, until `most`
/// bytes are used up; where to go on from, `None` at the end.
pub(crate) fn purge(mut from: usize, most: &mut usize, steps: u32) -> Option<usize> {
    let now = STEP.load(Relaxed);
    while let Some(pool) = POOLS.get(from / SEGMENTS) {
        let first = from - from % SEGMENTS;
        if let Some(next) = pool.purge(from % SEGMENTS, most, now, steps) {
            return Some(first + next);
        }
        from = first + SEGMENTS;
    }
    None
}

/// Bytes of made memory that no block handed out uses: the free blocks, the
/// free pages, the descriptors. A block given back to a page another thread
/// owns counts as used until it takes it.
pub(crate) fn held() -> u64 {
    let mut used = 0;
    for pool in &POOLS {
        for (_, segment) in pool.segments() {
            for p in pool.taken_pages(segment) {
                let blocks = p.remote.live().unwrap_or(p.used.load(Relaxed).into());
                used += blocks as usize * slab_size(p.class.load(Relaxed).into());
            }
        }
    }
    MADE.load(Acquire).saturating_sub(used) as u64
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Barrier, mpsc};

    use super::*;
    use crate::class::small;

    // The tests run side by side on one set of segments: each takes classes
    // no other does, and looks only at its own blocks.

    fn take(size: usize) -> usize {
        let at = alloc(class(size), size);
        assert!(!at.is_null());
        at as usize
    }

    fn give(at: usize, size: usize) {
        // SAFETY: taken by a test with this size, and not used any more.
        unsafe { free(at as *mut u8, class(size), size) };
    }

    fn class(size: usize) -> usize {
        match crate::class::Class::of(size, 8) {
            crate::class::Class::Slab(class) => class,
            other => panic!("{size}: {other:?}"),
        }
    }

    fn page_at(at: usize, size: usize) -> &'static Page {
        // SAFETY: a block a test took with this size.
        unsafe { Place::of(at, class(size)) }.page()
    }

    /// The blocks a page of the class of `size` has.
    fn per_page(size: usize) -> usize {
        let page = if small(size, 8).is_some() {
            PAGE
        } else {
            8 * PAGE
        };
        page / slab_size(class(size))
    }

    fn on_a_thread<R: Send + 'static>(f: impl FnOnce() -> R + Send + 'static) -> R {
        std::thread::spawn(f).join().unwrap()
    }

    /// Requirement: no block is ever handed to two threads, and every block
    /// keeps what its taker wrote, while pages pass from one to another: a
    /// thread leaves pages with blocks out and ends; a second frees those
    /// blocks while two more take blocks of the class. Many rounds.
    #[test]
    fn a_page_is_one_threads_at_a_time() {
        const N: usize = if cfg!(miri) { 150 } else { 300 };
        for size in [500, 30_000] {
            let size = slab_size(class(size));
            let n = if size > PAGE / 8 { N / 8 } else { N };
            for _ in 0..if cfg!(miri) { 3 } else { 300 } {
                let out: Vec<usize> = on_a_thread(move || (0..n).map(|_| take(size)).collect());
                let start = Arc::new(Barrier::new(3));
                let go = Arc::clone(&start);
                let freer = std::thread::spawn(move || {
                    go.wait();
                    out.into_iter().for_each(|at| give(at, size));
                });
                let takers = [1u8, 2].map(|mark| {
                    let go = Arc::clone(&start);
                    std::thread::spawn(move || {
                        go.wait();
                        (0..n)
                            .map(|_| {
                                let at = take(size);
                                // SAFETY: a block of `size` bytes just taken.
                                unsafe { (at as *mut u8).write_bytes(mark, size) };
                                at
                            })
                            .collect::<Vec<usize>>()
                    })
                });
                freer.join().unwrap();
                let held = takers.map(|t| t.join().unwrap());
                let mut all: Vec<usize> = held.concat();
                all.sort_unstable();
                all.dedup();
                assert_eq!(all.len(), 2 * n, "a block went to two threads");
                for (mark, blocks) in [1u8, 2].into_iter().zip(held) {
                    for at in blocks {
                        // SAFETY: still out, `size` bytes, written by its taker.
                        let kept = unsafe { std::slice::from_raw_parts(at as *const u8, size) };
                        assert!(kept == vec![mark; size], "a block was written over");
                        give(at, size);
                    }
                }
            }
        }
    }

    /// Requirement: a thread that ends leaves its pages: one with a block out
    /// to the next that needs its class, one with none free.
    #[test]
    fn an_ended_thread_leaves_its_pages() {
        const SIZE: usize = 700;
        let (kept, freed) = on_a_thread(|| {
            let kept = take(SIZE);
            // A page of another class, all its blocks back before the end.
            let blocks: Vec<usize> = (0..3).map(|_| take(900)).collect();
            blocks.iter().for_each(|at| give(*at, 900));
            (kept, blocks[0])
        });
        assert_eq!(page_at(kept, SIZE).owner.load(Relaxed), 0);
        assert!(page_at(kept, SIZE).remote.is_listed());
        let p = page_at(freed, 900);
        assert!(p.owner.load(Relaxed) == 0 || usize::from(p.class.load(Relaxed)) != class(900));
        // The next thread takes from that page.
        let next = on_a_thread(|| {
            let at = take(SIZE);
            give(at, SIZE);
            at
        });
        assert_eq!(
            page_at(next, SIZE).remote.live(),
            Some(1),
            "the page was not taken up and left again"
        );
        assert!(std::ptr::eq(page_at(next, SIZE), page_at(kept, SIZE)));
        give(kept, SIZE);
    }

    /// Requirement: a full page is its last owner's again at the first block
    /// it frees; of those others free, once an eighth is back it is found by
    /// who needs the class, not before.
    #[test]
    fn a_full_page_comes_back_into_use() {
        const SIZE: usize = 3000;
        let n = per_page(SIZE);
        std::thread::spawn(move || {
            let full = || {
                // The first page may have been in use: the second is whole.
                let mut blocks: Vec<usize> = (0..2 * n + 1).map(|_| take(SIZE)).collect();
                let p = page_at(blocks[n], SIZE);
                assert_eq!(p.remote.live(), Some(n as u32), "not let go when full");
                let of_page = |at: &usize| std::ptr::eq(page_at(*at, SIZE), p);
                let rest = blocks.iter().copied().filter(|at| !of_page(at)).collect();
                blocks.retain(of_page);
                assert_eq!(blocks.len(), n);
                (p, blocks, rest)
            };
            let (p, mine, rest): (_, _, Vec<usize>) = full();
            give(mine[0], SIZE);
            assert_eq!(p.owner.load(Relaxed), HEAP.with(|h| h.id.get()));
            mine[1..].iter().chain(&rest).for_each(|at| give(*at, SIZE));

            let (p, theirs, rest): (_, Vec<usize>, Vec<usize>) = full();
            let theirs = on_a_thread(move || {
                let eighth = (n / 8).max(1);
                for (k, at) in theirs[..eighth].iter().enumerate() {
                    assert!(!p.remote.is_listed(), "listed with {k} blocks of {n} back");
                    give(*at, SIZE);
                }
                assert!(p.remote.is_listed(), "an eighth back, and not to be found");
                theirs[eighth..].to_vec()
            });
            let more: Vec<usize> = (0..2 * n).map(|_| take(SIZE)).collect();
            assert!(
                more.iter().any(|at| std::ptr::eq(page_at(*at, SIZE), p)),
                "pages taken, and not the one with room"
            );
            theirs
                .iter()
                .chain(&more)
                .chain(&rest)
                .for_each(|at| give(*at, SIZE));
        })
        .join()
        .unwrap();
    }

    /// Requirement: pages another thread emptied do not wait for a take of
    /// their class: their owner, taking other classes only, gives them up but
    /// for one, whose blocks it has back.
    #[test]
    fn emptied_pages_are_not_stuck() {
        const SIZE: usize = 1500;
        // Pages of other classes until every class was swept.
        const OTHERS: usize = class::SLAB.div_ceil(SWEEP_CLASSES) + 1;
        let n = per_page(SIZE);
        for _ in 0..if cfg!(miri) { 2 } else { 100 } {
            let (to_freer, blocks) = mpsc::channel::<Vec<usize>>();
            let (done, wait) = mpsc::channel::<()>();
            let owner = std::thread::spawn(move || {
                // Two pages with room: the second never full, the first its own
                // again with a block back.
                let mut out: Vec<usize> = (0..2 * n - 1).map(|_| take(SIZE)).collect();
                let pages = [out[0], out[n]].map(|at| page_at(at, SIZE));
                let id = HEAP.with(|h| h.id.get());
                give(out.remove(0), SIZE);
                assert!(pages.iter().all(|p| p.owner.load(Relaxed) == id));
                to_freer.send(out).unwrap();
                wait.recv().unwrap();
                let others: Vec<usize> = (0..OTHERS * per_page(3500)).map(|_| take(3500)).collect();
                let mut left = pages.into_iter().filter(|p| {
                    p.owner.load(Relaxed) == id && usize::from(p.class.load(Relaxed)) == class(SIZE)
                });
                let stuck =
                    left.next().is_some_and(|p| p.used.load(Relaxed) > 0) || left.next().is_some();
                others.into_iter().for_each(|at| give(at, 3500));
                stuck
            });
            for at in blocks.recv().unwrap() {
                give(at, SIZE);
            }
            done.send(()).unwrap();
            assert!(!owner.join().unwrap(), "an emptied page stayed stuck");
        }
    }

    /// Requirement: a thread that used a class much and then does nothing does
    /// not keep the memory: the only page of the class is not its own when
    /// empty, if it was used past the first steps; used little, it is.
    #[test]
    fn an_idle_thread_keeps_little() {
        on_a_thread(|| {
            let id = HEAP.with(|h| {
                h.start();
                h.id.get()
            });
            // Of the largest class one block is past the first steps of others.
            for (size, few) in [(19_000, 2), (class::SLAB_MAX, 1)] {
                for (blocks, kept) in [(few, true), (per_page(size), false)] {
                    let out: Vec<usize> = (0..blocks).map(|_| take(size)).collect();
                    let p = page_at(out[0], size);
                    assert!(out.iter().all(|at| std::ptr::eq(page_at(*at, size), p)));
                    out.iter().for_each(|at| give(*at, size));
                    assert_eq!(p.owner.load(Relaxed) == id, kept, "{blocks} of {size}");
                }
            }
        });
    }

    /// Requirement: a thread that takes a block after its end, in a
    /// destructor that comes after ours, keeps nothing that no destructor
    /// would give up: neither the page, nor the rounding not sent yet. The
    /// block stays good and another thread frees it.
    #[test]
    fn a_take_after_the_end_keeps_nothing() {
        const SIZE: usize = 1100;
        struct Late(usize, mpsc::Sender<(usize, [u64; 2], i64)>);
        impl Drop for Late {
            fn drop(&mut self) {
                let after = take(SIZE);
                // SAFETY: a block of `SIZE` bytes just taken.
                unsafe { (after as *mut u8).write_bytes(9, SIZE) };
                let owner = || page_at(after, SIZE).owner.load(Relaxed);
                let taken = owner();
                give(self.0, SIZE);
                let unsent = HEAP.with(|h| h.unsent.get());
                // Looked at by the test: a panic here would abort it.
                self.1.send((after, [taken, owner()], unsent)).unwrap();
            }
        }
        thread_local! {
            static LATE: Cell<Option<Late>> = const { Cell::new(None) };
        }
        let (tell, told) = mpsc::channel();
        on_a_thread(move || {
            // Before the first block: the last destructor set up goes first.
            LATE.set(None);
            LATE.set(Some(Late(take(SIZE), tell)));
        });
        let (at, owners, unsent) = told.recv().unwrap();
        assert_eq!(owners, [0; 2], "the page is a thread's that is gone");
        assert_eq!(unsent, 0, "not counted for good");
        // SAFETY: the block is still out and good.
        assert_eq!(unsafe { (at as *const u8).add(SIZE - 1).read() }, 9);
        give(at, SIZE);
    }

    /// Requirement: whatever the threads did, a free page and a listed one
    /// can be found: the words above the segments say where they are.
    #[test]
    fn what_is_free_or_listed_can_be_found() {
        let threads: Vec<_> = (0..4)
            .map(|t| {
                std::thread::spawn(move || {
                    let mut out: Vec<(usize, usize)> = Vec::new();
                    let mut seed = t as usize + 1;
                    for _ in 0..if cfg!(miri) { 300 } else { 100_000 } {
                        seed = seed.wrapping_mul(0x9E37_79B9) ^ seed >> 7;
                        if seed % 64 < out.len() {
                            let (at, size) = out.swap_remove(seed % out.len());
                            give(at, size);
                        } else {
                            let size = [250, 2500, 12_000][seed % 3];
                            out.push((take(size), size));
                        }
                    }
                    out
                })
            })
            .collect();
        // Freed here: their pages are nobody's by then.
        for t in threads {
            t.join()
                .unwrap()
                .into_iter()
                .for_each(|(at, size)| give(at, size));
        }
        for pool in &POOLS {
            // The tests alongside are between one word and the next at any
            // moment, never for long.
            let wrong = (0..1000).all(|_| {
                std::thread::yield_now();
                !pool.agrees()
            });
            assert!(!wrong, "something to find, and no word says where");
        }
    }

    /// Requirement: memory the system refuses to take back uses the budget up too,
    /// and is not tried again before it has aged anew. Under Miri it refuses all.
    #[test]
    #[cfg(miri)]
    fn a_refusal_is_paid_and_not_repeated() {
        const SIZE: usize = 25_000;
        let blocks = [(); 60].map(|()| take(SIZE));
        blocks.iter().for_each(|at| give(*at, SIZE));
        next_step();
        let mut turns = 0;
        let mut from = Some(0);
        while let Some(at) = from {
            from = purge(at, &mut 1, 1);
            turns += 1;
            assert!(turns < 1000, "the same page again and again");
        }
        assert!(turns > 1, "a refusal costs nothing");
        let mut most = usize::MAX;
        purge(0, &mut most, 1);
        assert_eq!(most, usize::MAX, "tried again in the same step");
    }

    /// Requirement: a decay gives back, as much at a time as it is told, the
    /// memory of pages free for a whole step, and of no other; given back,
    /// a page is good again and zeroed.
    #[test]
    #[cfg(not(miri))]
    fn a_decay_goes_on_from_where_it_was() {
        const NAME: &str = "slab::tests::a_decay_goes_on_from_where_it_was";
        crate::span::tests::alone(NAME, || {
            const SIZE: usize = 25_000;
            let pages = 20;
            std::thread::spawn(move || {
                let blocks: Vec<usize> = (0..pages * per_page(SIZE)).map(|_| take(SIZE)).collect();
                for at in &blocks {
                    // SAFETY: a block of `SIZE` bytes just taken.
                    unsafe { (*at as *mut u8).write_bytes(1, SIZE) };
                }
                let places: Vec<&Page> = blocks.iter().map(|at| page_at(*at, SIZE)).collect();
                let made = || places.iter().filter(|p| p.made.load(Relaxed) != 0).count();
                blocks.iter().for_each(|at| give(*at, SIZE));
                next_step();
                purge(0, &mut { usize::MAX }, 2);
                let before = made();
                assert!(before >= places.len() / 2, "given back before a whole step");
                next_step();
                // A page at a time.
                let mut from = Some(0);
                let mut turns = 0;
                while let Some(at) = from {
                    from = purge(at, &mut 1, 2);
                    turns += 1;
                }
                assert!(turns >= pages / 2, "{turns} turns");
                assert!(made() < before / 2, "{} of {before} still made", made());
                let at = take(SIZE);
                // SAFETY: a block of `SIZE` bytes just taken.
                unsafe { (at as *mut u8).write_bytes(1, SIZE) };
                give(at, SIZE);
            })
            .join()
            .unwrap();
        });
    }
}
