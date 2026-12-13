//! Segments: [`SEGMENT`] bytes of address space, aligned to their size, in
//! pages of one size, the first for the descriptors of the others. They are
//! never given back to the system, only the memory of their free pages is
//! (8 KiB of 4 MiB stay), so whoever reads a descriptor needs no lock.
//!
//! Which pages are free, with memory or without, and which are listed
//! ([`Remote`]) is in words of bits, one per segment, and above them in
//! words of a bit per segment ([`Group`]): whoever looks for a page reads a
//! word for every 64 segments, and takes what it finds with one atomic
//! operation on its bit.

use std::sync::atomic::{
    AtomicBool, AtomicPtr, AtomicU8, AtomicU16, AtomicU32, AtomicU64, AtomicUsize,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};

use crate::class;
use crate::os;
use crate::remote::{Remote, mark, prune};

/// Bytes of a segment, and its alignment.
pub const SEGMENT: usize = 4 << 20;

/// Bytes of a page of small blocks, and of the steps in which the memory of
/// a page is made.
pub const PAGE: usize = 64 << 10;

/// Bytes of a page of medium blocks.
const MEDIUM_PAGE: usize = 512 << 10;

/// A page's descriptor, in two cache lines: what the threads that give blocks
/// back look at, and what only the owner does, so that neither waits for the
/// other's line. `remote` is everybody's; the rest belongs to whoever has the
/// page (atomics only to be shared, read and written `Relaxed`), but that
/// anybody compares `owner` with itself.
#[repr(C, align(128))]
pub(crate) struct Page {
    pub(crate) remote: Remote,
    /// The heap that takes blocks from the page, 0 for none.
    pub(crate) owner: AtomicU64,
    /// The last one that did.
    pub(crate) home: AtomicU64,
    /// Bytes of the page, from its start, with memory.
    pub(crate) made: AtomicU32,
    /// The decay step it was freed at.
    pub(crate) freed_at: AtomicU32,
    _pad: [u64; 4],
    /// The owner's free list: the first word of a free block is the next.
    pub(crate) local: AtomicUsize,
    /// Links in the owner's list of pages of the class.
    pub(crate) prev: AtomicUsize,
    pub(crate) next: AtomicUsize,
    /// Offset of the first block never handed out.
    pub(crate) bump: AtomicU32,
    /// Blocks out, as far as the owner knows.
    pub(crate) used: AtomicU16,
    pub(crate) class: AtomicU8,
}

/// Pages of a segment of small blocks, the first for the descriptors.
const PAGES: usize = SEGMENT / PAGE;

#[repr(C, align(64))]
pub(crate) struct Segment {
    /// Pages nobody has (bit `i` for page `i`): taken by clearing the bit.
    free: AtomicU64,
    /// Pages with memory, changed by whoever has the page.
    warm: AtomicU64,
    /// Pages that may be listed: set before one is, cleared by who takes it.
    listed: AtomicU64,
    /// A heap takes its new pages here.
    pub(crate) taken: AtomicBool,
    /// Its number in its pool.
    number: AtomicUsize,
    _pad: [u64; 3],
    /// The class of each page: what a look for a class reads, so that it
    /// touches no page of another.
    classes: [AtomicU8; 64],
    pages: [Page; PAGES - 1],
}

/// The descriptors' bytes.
const HEADER: usize = size_of::<Segment>();
const _: () = assert!(HEADER == 2 * os::PAGE);

impl Segment {
    /// The segment of an address inside one.
    #[inline(always)]
    pub(crate) fn of(at: usize) -> &'static Self {
        // SAFETY: the caller's address is of a block handed out or of a
        // descriptor, and no segment is ever given back.
        unsafe { &*((at & !(SEGMENT - 1)) as *const Self) }
    }

    #[inline(always)]
    pub(crate) fn page(&self, i: usize) -> &Page {
        &self.pages[i - 1]
    }

    fn start(&self) -> usize {
        std::ptr::from_ref(self).addr()
    }

    /// Takes one of the free pages that are in `among`.
    fn claim(&self, among: &AtomicU64) -> Option<usize> {
        loop {
            let free = self.free.load(Acquire) & among.load(Relaxed);
            if free == 0 {
                return None;
            }
            let i = free.trailing_zeros() as usize;
            if self.claim_page(i) {
                return Some(i);
            }
        }
    }

    /// Whether a page `among` those is free.
    fn has_free(&self, among: &AtomicU64) -> bool {
        self.free.load(Relaxed) & among.load(Relaxed) != 0
    }

    fn claim_page(&self, i: usize) -> bool {
        self.free.fetch_and(!(1 << i), AcqRel) & 1 << i != 0
    }
}

/// 64 segments of a pool: where they are, and in which there may be something
/// to find.
#[repr(align(64))]
struct Group {
    segments: [AtomicPtr<Segment>; 64],
    /// A free page.
    free: AtomicU64,
    /// A free page with memory.
    warm: AtomicU64,
    /// A listed page of each class of the pool.
    listed: [AtomicU64; class::MEDIUM],
}

impl Group {
    /// `None`: numbered, and its maker not there yet (or no more).
    fn segment(&self, s: usize) -> Option<&'static Segment> {
        // SAFETY: segments are never given back.
        unsafe { self.segments[s].load(Acquire).as_ref() }
    }
}

/// The segments a pool has room for: a terabyte (four gigabytes where
/// addresses have 32 bits).
const GROUPS: usize = if cfg!(miri) {
    4
} else if cfg!(target_pointer_width = "64") {
    4096
} else {
    16
};
pub(crate) const SEGMENTS: usize = GROUPS * 64;

/// The segments with pages of one size.
pub(crate) struct Pool {
    /// Address space for [`GROUPS`], made as the segments come.
    groups: AtomicPtr<Group>,
    /// Groups with memory.
    ready: AtomicUsize,
    /// Segments numbered so far.
    count: AtomicUsize,
    page: usize,
    /// Its first class.
    first: usize,
}

/// The pages of [`PAGE`] bytes, for the classes up to 4 KiB, and those of
/// [`MEDIUM_PAGE`] for the others.
pub(crate) static POOLS: [Pool; 2] = [Pool::new(PAGE, 0), Pool::new(MEDIUM_PAGE, class::MEDIUM)];

/// The number of the pool of `class`.
#[inline(always)]
pub(crate) const fn pool_of(class: usize) -> usize {
    (class >= class::MEDIUM) as usize
}

/// Bytes of memory made in the segments, descriptors included.
pub(crate) static MADE: AtomicUsize = AtomicUsize::new(0);

/// A page and where it is.
#[derive(Clone, Copy)]
pub(crate) struct Place {
    pub(crate) pool: &'static Pool,
    pub(crate) segment: &'static Segment,
    pub(crate) i: usize,
}

impl Place {
    /// The page of the block at `at`, of `class`.
    ///
    /// # Safety
    /// There is such a block, handed out.
    #[inline(always)]
    pub(crate) unsafe fn of(at: usize, class: usize) -> Self {
        // Each arm has its size as a constant.
        let (pool, i) = if class < class::MEDIUM {
            (&POOLS[0], (at & (SEGMENT - 1)) / PAGE)
        } else {
            (&POOLS[1], (at & (SEGMENT - 1)) / MEDIUM_PAGE)
        };
        // SAFETY: the first page of a segment has no blocks.
        unsafe { std::hint::assert_unchecked(i != 0) };
        Self {
            pool,
            segment: Segment::of(at),
            i,
        }
    }

    /// The place of a page by its descriptor.
    pub(crate) fn of_page(p: &Page) -> Self {
        let at = std::ptr::from_ref(p).addr();
        let i = (at & (SEGMENT - 1)) - std::mem::offset_of!(Segment, pages);
        let i = i / size_of::<Page>() + 1;
        let class = usize::from(p.class.load(Relaxed));
        Self {
            pool: &POOLS[pool_of(class)],
            segment: Segment::of(at),
            i,
        }
    }

    #[inline(always)]
    pub(crate) fn page(&self) -> &'static Page {
        self.segment.page(self.i)
    }

    /// The first byte of its blocks.
    pub(crate) fn start(&self) -> usize {
        self.segment.start() + self.i * self.pool.page
    }

    pub(crate) fn bytes(&self) -> usize {
        self.pool.page
    }

    /// Makes the memory of the page up to `bytes` from its start; false if
    /// the system has none. The page is the caller's.
    pub(crate) fn make(&self, bytes: usize) -> bool {
        let p = self.page();
        let made = p.made.load(Relaxed) as usize;
        if bytes <= made {
            return true;
        }
        // SAFETY: inside the page, whose addresses the segment has.
        if !unsafe { os::commit((self.start() + made) as *mut u8, bytes - made) } {
            return false;
        }
        MADE.fetch_add(bytes - made, Relaxed);
        p.made.store(bytes as u32, Relaxed);
        if made == 0 {
            self.segment.warm.fetch_or(1 << self.i, Relaxed);
        }
        true
    }

    /// The page, the caller's and with no block, is of `class` from now on.
    pub(crate) fn set_class(&self, class: usize) {
        self.page().class.store(class as u8, Relaxed);
        self.segment.classes[self.i].store(class as u8, Relaxed);
    }

    /// The page, with no block out, is nobody's from now on: its memory stays
    /// for the next taker, until a decay.
    pub(crate) fn free(&self, step: u32) {
        let p = self.page();
        p.owner.store(0, Relaxed);
        p.local.store(0, Relaxed);
        p.bump.store(0, Relaxed);
        p.used.store(0, Relaxed);
        p.freed_at.store(step, Relaxed);
        self.put_back();
    }

    fn put_back(&self) {
        let warm = self.page().made.load(Relaxed) != 0;
        self.segment.free.fetch_or(1 << self.i, Release);
        let (group, bit) = self.pool.sum(self.segment);
        mark(&group.free, bit);
        if warm {
            mark(&group.warm, bit);
        }
    }

    /// Lists the page, the caller's and with `live` blocks out, for who needs
    /// its class; false, and it is not listed, if blocks came back meanwhile.
    pub(crate) fn list(&self, class: usize, live: u32) -> bool {
        self.segment.listed.fetch_or(1 << self.i, Relaxed);
        if !self.page().remote.let_go(live, true) {
            self.unlist();
            return false;
        }
        let (group, bit) = self.pool.sum(self.segment);
        mark(&group.listed[class - self.pool.first], bit);
        true
    }

    /// The page, the caller's now, is listed no more.
    pub(crate) fn unlist(&self) {
        self.segment.listed.fetch_and(!(1 << self.i), Relaxed);
    }
}

/// The set bits of `word`.
pub(crate) fn bits(mut word: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        (word != 0).then(|| {
            let i = word.trailing_zeros() as usize;
            word &= word - 1;
            i
        })
    })
}

impl Pool {
    const fn new(page: usize, first: usize) -> Self {
        Self {
            groups: AtomicPtr::new(std::ptr::null_mut()),
            ready: AtomicUsize::new(0),
            count: AtomicUsize::new(0),
            page,
            first,
        }
    }

    fn groups(&self) -> &'static [Group] {
        let ready = self.ready.load(Acquire);
        if ready == 0 {
            return &[];
        }
        // SAFETY: groups with memory, zeroed by the system (a `Group` of
        // zeros is one) and never given back.
        unsafe { std::slice::from_raw_parts(self.groups.load(Relaxed), ready) }
    }

    fn place(&'static self, segment: &'static Segment, i: usize) -> Place {
        Place {
            pool: self,
            segment,
            i,
        }
    }

    /// The pages of a segment that have blocks: all but the first.
    fn pages(&self) -> u64 {
        (!0 >> (64 - SEGMENT / self.page)) & !1
    }

    /// The group of `segment` and its bit there.
    fn sum(&self, segment: &Segment) -> (&'static Group, u64) {
        let number = segment.number.load(Relaxed);
        (&self.groups()[number / 64], 1 << (number % 64))
    }

    /// The first thing `find` finds in the segments, from the one numbered
    /// `from` on, that a word of each group says to look in; those where there
    /// is nothing `left` are struck off.
    fn search<T>(
        &'static self,
        from: usize,
        word: impl Fn(&Group) -> &AtomicU64,
        mut find: impl FnMut(&'static Segment) -> Option<T>,
        left: impl Fn(&Segment) -> bool,
    ) -> Option<T> {
        for (g, group) in self.groups().iter().enumerate().skip(from / 64) {
            let first = if g == from / 64 { from % 64 } else { 0 };
            let sum = word(group);
            for s in bits(sum.load(Relaxed) & !0 << first) {
                let Some(segment) = group.segment(s) else {
                    continue;
                };
                if let Some(found) = find(segment) {
                    return Some(found);
                }
                prune(sum, 1 << s, || left(segment));
            }
        }
        None
    }

    /// A listed page of `class`, the caller's from now on: the first block
    /// of its remote list and the blocks still out.
    pub(crate) fn take_listed(&'static self, class: usize) -> Option<(Place, u32, u32)> {
        let of_class =
            |segment: &Segment, i: usize| usize::from(segment.classes[i].load(Relaxed)) == class;
        self.search(
            0,
            |group| &group.listed[class - self.first],
            |segment| {
                bits(segment.listed.load(Relaxed)).find_map(|i| {
                    if !of_class(segment, i) {
                        return None;
                    }
                    let place = self.place(segment, i);
                    let (first, live) = place.page().remote.take(|| of_class(segment, i))?;
                    place.unlist();
                    Some((place, first, live))
                })
            },
            |segment| {
                bits(segment.listed.load(Relaxed))
                    .any(|i| of_class(segment, i) && segment.page(i).remote.is_listed())
            },
        )
    }

    /// A free page for the heap whose segment in this pool is `home`: one
    /// with memory, wherever it is, before one without; one without in its
    /// own segment, in one no heap has, or in a new one.
    pub(crate) fn take_free(&'static self, home: &mut usize) -> Option<Place> {
        let own = (*home != 0).then(|| Segment::of(*home));
        let here = |segment, i| self.place(segment, i);
        if let Some(segment) = own
            && let Some(i) = segment.claim(&segment.warm)
        {
            return Some(here(segment, i));
        }
        if let Some(place) = self.search(
            0,
            |group| &group.warm,
            |segment| Some(here(segment, segment.claim(&segment.warm)?)),
            |segment| segment.has_free(&segment.warm),
        ) {
            return Some(place);
        }
        if let Some(segment) = own {
            if let Some(i) = segment.claim(&segment.free) {
                return Some(here(segment, i));
            }
            segment.taken.store(false, Relaxed);
            *home = 0;
        }
        let left = |segment: &Segment| segment.has_free(&segment.free);
        let mine = |segment: &'static Segment| {
            if segment.taken.swap(true, AcqRel) {
                return None;
            }
            let found = segment.claim(&segment.free);
            if found.is_none() {
                segment.taken.store(false, Relaxed);
            }
            Some(here(segment, found?))
        };
        let place = self.search(0, |group| &group.free, mine, left).or_else(|| {
            let segment = self.segment()?;
            Some(here(segment, segment.claim(&segment.free)?))
        });
        if let Some(place) = place {
            *home = place.segment.start();
            return Some(place);
        }
        // No address space: the pages of the others' segments too.
        self.search(
            0,
            |group| &group.free,
            |segment| Some(here(segment, segment.claim(&segment.free)?)),
            left,
        )
    }

    /// A new segment, the calling heap's.
    fn segment(&'static self) -> Option<&'static Segment> {
        #[cfg(all(unix, not(miri)))]
        let _growing = crate::lock::lock(&GROWING);
        let at = space()?;
        // SAFETY: the start of a segment nobody has.
        if !unsafe { os::commit(at as *mut u8, HEADER) } {
            give_space(at);
            return None;
        }
        let number = self.count.fetch_add(1, Relaxed);
        if number >= SEGMENTS || !self.make_group(number / 64) {
            // The number is lost, as with a maker ended where it is.
            give_space(at);
            return None;
        }
        MADE.fetch_add(HEADER, Relaxed);
        // SAFETY: `HEADER` bytes with memory, zeroed (by the system, or never
        // written since): a `Segment` of zeros is one.
        let segment = unsafe { &*(at as *const Segment) };
        segment.number.store(number, Relaxed);
        segment.taken.store(true, Relaxed);
        segment.free.store(self.pages(), Release);
        let group = &self.groups()[number / 64];
        group.segments[number % 64].store(std::ptr::from_ref(segment).cast_mut(), Release);
        mark(&group.free, 1 << (number % 64));
        Some(segment)
    }

    /// Makes the memory of the groups up to `group`.
    fn make_group(&self, group: usize) -> bool {
        let bytes = (GROUPS * size_of::<Group>()).next_multiple_of(os::GRAIN);
        let mut at = self.groups.load(Acquire);
        if at.is_null() {
            let new = os::reserve(bytes, os::GRAIN);
            if new.is_null() {
                return false;
            }
            at = match self
                .groups
                .compare_exchange(at, new.cast(), AcqRel, Acquire)
            {
                Ok(_) => new.cast(),
                Err(now) => {
                    // SAFETY: just reserved, and nobody's.
                    unsafe { os::release(new, bytes, os::GRAIN) };
                    now
                }
            };
        }
        // From the first without memory: the maker of one before this may not
        // have come here yet.
        let ready = self.ready.load(Acquire);
        if group < ready {
            return true;
        }
        // SAFETY: inside the reservation, `group` being under `GROUPS`.
        if !unsafe {
            os::commit(
                at.add(ready).cast(),
                (group + 1 - ready) * size_of::<Group>(),
            )
        } {
            return false;
        }
        self.ready.fetch_max(group + 1, Release);
        true
    }

    /// Every segment, with its number.
    pub(crate) fn segments(&'static self) -> impl Iterator<Item = (usize, &'static Segment)> {
        self.groups().iter().enumerate().flat_map(|(g, group)| {
            (0..64).filter_map(move |s| Some((g * 64 + s, group.segment(s)?)))
        })
    }

    /// The pages of `segment` that somebody has or had blocks of.
    pub(crate) fn taken_pages(
        &self,
        segment: &'static Segment,
    ) -> impl Iterator<Item = &'static Page> {
        bits(!segment.free.load(Acquire) & self.pages()).map(|i| segment.page(i))
    }

    /// Gives back to the system the memory of the pages free since `steps`
    /// steps before `now` or earlier, from the segment numbered `from` on, until
    /// `most` bytes are used up; where to go on from, `None` at the end.
    pub(crate) fn purge(
        &'static self,
        from: usize,
        most: &mut usize,
        now: u32,
        steps: u32,
    ) -> Option<usize> {
        self.search(
            from,
            |group| &group.warm,
            |segment| {
                for i in bits(segment.free.load(Acquire) & segment.warm.load(Relaxed)) {
                    if *most == 0 {
                        return Some(segment.number.load(Relaxed));
                    }
                    let place = self.place(segment, i);
                    let freed = place.page().freed_at.load(Relaxed);
                    if now.wrapping_sub(freed) >= steps && segment.claim_page(i) {
                        *most = most.saturating_sub(place.unmake(now));
                        place.put_back();
                    }
                }
                None
            },
            |segment| segment.has_free(&segment.warm),
        )
    }
}

impl Place {
    /// Takes the memory of the page, the caller's and with no block out;
    /// the bytes tried. Refused by the system, it counts as freed `now`: who
    /// comes next goes on to the others.
    fn unmake(&self, now: u32) -> usize {
        let p = self.page();
        let made = p.made.load(Relaxed) as usize;
        if made == 0 {
            return 0;
        }
        // SAFETY: the page is the caller's and none of its blocks is out; its
        // memory is made in whole steps of `PAGE`.
        if !unsafe { os::decommit(self.start() as *mut u8, made) } {
            p.freed_at.store(now, Relaxed);
            return made;
        }
        p.made.store(0, Relaxed);
        self.segment.warm.fetch_and(!(1 << self.i), Relaxed);
        MADE.fetch_sub(made, Relaxed);
        made
    }
}

/// Had by who makes a segment, from its addresses to where the others find it:
/// no `fork` comes between.
#[cfg(all(unix, not(miri)))]
pub(crate) static GROWING: crate::lock::Mutex<()> = crate::lock::Mutex::new(());

/// Segments of address space reserved at once, so that aligning them wastes
/// little and asks little of the system.
const REGION: usize = if cfg!(miri) || cfg!(target_pointer_width = "32") {
    1
} else {
    16
};

/// What is left of the last region: the start of the next segment, and in
/// its low bits how many there are.
static SPACE: AtomicUsize = AtomicUsize::new(0);

/// The address of a segment nobody has.
fn space() -> Option<usize> {
    loop {
        let w = SPACE.load(Acquire);
        let left = w & (SEGMENT - 1);
        if left > 0 {
            // One segment on, one less left.
            let next = if left == 1 { 0 } else { w + SEGMENT - 1 };
            if SPACE.compare_exchange(w, next, AcqRel, Relaxed).is_ok() {
                return Some(w - left);
            }
            continue;
        }
        let at = os::reserve(REGION * SEGMENT, SEGMENT);
        if at.is_null() {
            // Not so many; one may still be there.
            let at = os::reserve(SEGMENT, SEGMENT);
            return (!at.is_null()).then(|| at.expose_provenance());
        }
        // The address is exposed: the blocks are reached by it.
        let first = at.expose_provenance();
        if REGION == 1 {
            return Some(first);
        }
        let rest = first + SEGMENT + (REGION - 1);
        if SPACE.compare_exchange(w, rest, AcqRel, Relaxed).is_ok() {
            return Some(first);
        }
        // Another thread's is there: this one is not needed.
        // SAFETY: just reserved, and nobody's.
        unsafe { os::release(at, REGION * SEGMENT, SEGMENT) };
    }
}

/// A segment's addresses that could not be used, for the next who asks; they
/// are lost if there are others.
fn give_space(at: usize) {
    let _ = SPACE.compare_exchange(0, at + 1, Release, Relaxed);
}

#[cfg(test)]
impl Pool {
    /// Whether the words say where everything there is to find is.
    pub(crate) fn agrees(&'static self) -> bool {
        self.segments().all(|(n, segment)| {
            let group = &self.groups()[n / 64];
            let says = |sum: &AtomicU64| sum.load(Relaxed) & 1 << (n % 64) != 0;
            let free = segment.free.load(Relaxed);
            let listed = (1..SEGMENT / self.page).all(|i| {
                let p = segment.page(i);
                let class = usize::from(p.class.load(Relaxed));
                !p.remote.is_listed()
                    || segment.listed.load(Relaxed) & 1 << i != 0
                        && says(&group.listed[class - self.first])
            });
            (free == 0 || says(&group.free))
                && (free & segment.warm.load(Relaxed) == 0 || says(&group.warm))
                && listed
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Requirement: each heap takes new pages in a segment of its own, and one
    /// whose segment is full leaves it: pages free there again are the next
    /// heap's, before a new segment.
    #[test]
    fn a_full_segment_is_left_to_others() {
        static OWN: Pool = Pool::new(PAGE, 0);
        let (mut home, mut other) = (0, 0);
        let first = OWN.take_free(&mut home).unwrap();
        let apart = OWN.take_free(&mut other).unwrap();
        assert_ne!(home, other, "two heaps in one segment");
        for _ in 2..PAGES {
            let place = OWN.take_free(&mut home).unwrap();
            assert!(std::ptr::eq(place.segment, first.segment));
        }
        // None is left there, nor in the other's: a third segment.
        OWN.take_free(&mut home).unwrap();
        assert_eq!(OWN.segments().count(), 3);

        // No memory was made, so nothing is found by that.
        first.put_back();
        apart.put_back();
        let mut next = 0;
        let place = OWN.take_free(&mut next).unwrap();
        assert!(std::ptr::eq(place.segment, first.segment));
        assert_eq!(OWN.segments().count(), 3);
    }

    /// Requirement: segments are aligned to their size and none is given
    /// twice, also with threads asking at the same moment.
    #[test]
    fn a_segments_addresses_are_one_threads() {
        let asked = if cfg!(miri) { 2 } else { 1000 };
        let start = std::sync::Arc::new(std::sync::Barrier::new(4));
        let threads: Vec<_> = (0..4)
            .map(|_| {
                let start = start.clone();
                std::thread::spawn(move || -> Vec<usize> {
                    start.wait();
                    (0..asked).map(|_| space().expect("room")).collect()
                })
            })
            .collect();
        let mut all: Vec<usize> = threads
            .into_iter()
            .flat_map(|t| t.join().unwrap())
            .collect();
        assert!(all.iter().all(|at| at.is_multiple_of(SEGMENT)));
        all.sort_unstable();
        let n = all.len();
        all.dedup();
        assert_eq!(all.len(), n, "a segment went to two threads");
    }
}
