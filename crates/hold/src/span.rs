//! Where the large blocks are: *regions* of addresses in grains of 64 KiB, a
//! block a run of them. A run given back is one with its free neighbours, so
//! the memory of blocks nobody has any more serves blocks of any other size; a
//! free list per size would hold the memory of both.
//!
//! - The regions are in [`PARTS`] parts, each with its lock. A thread takes
//!   from its own part, and from another only what has memory already: all of
//!   it, or for a block that is not small the most there is.
//! - A run belongs to who took it until it is given back. Which pages of its
//!   grains have memory is written by that owner, without the lock.
//! - Pages with memory in free grains are *warm*. Of those nobody needed for a
//!   while some are *condemned*: their number, not which. The lowest run that
//!   fits is taken, so what nobody needs is at the end, and goes from there.

use std::cell::Cell;
use std::sync::atomic::{AtomicU16, AtomicUsize, Ordering::Relaxed};

use crate::lock::{Mutex, MutexGuard, lock, try_lock};
use crate::marks::{Marks, Step};
use crate::memory::{ROOMY, addresses_are_few};
use crate::os::{self, GRAIN, PAGE};

/// Pages of a grain: a bit each in [`Region::made`].
const PAGES: usize = GRAIN / PAGE;
const _: () = assert!(PAGES == u16::BITS as usize);

/// The first region of a part has these bytes of addresses, and each other as
/// many as the part has already, up to [`REGION_MAX`]: a block in a large one has
/// room to grow. Where they cost nothing it is long enough for the largest blocks
/// a cache keeps, side by side: one that only the next region has room for finds
/// none of the memory of this one.
const REGION: usize = if ROOMY { 256 << 20 } else { 64 << 20 };
/// [`REGION`] where addresses are few; and each other a quarter of what the part
/// has, to leave some to whatever else wants them.
const REGION_FEW: usize = 4 << 20;
const REGION_MAX: usize = if os::RESERVED_IS_MADE {
    REGION_FEW
} else if cfg!(target_pointer_width = "64") {
    1 << 30
} else {
    64 << 20
};

/// The start of a region, in its first grain, which is no block's. A word of
/// bits for every 64 grains comes after it, and then the pages of each grain.
/// All but `part` and `grains`, which do not change, is for who has the lock
/// of the part.
struct Region {
    part: usize,
    grains: usize,
    /// The next of its part, 0 for none.
    next: Cell<usize>,
    /// Pages with memory in the free ones.
    warm: Cell<usize>,
    /// No free run is longer.
    longest: Cell<usize>,
    /// No grain before this one is free.
    low: Cell<usize>,
    /// No grain from this one on is free and has memory.
    top: Cell<usize>,
}

/// Where memory made up to `end` had better end: with the grain, if most of it
/// is in there. Windows makes the 16 pages of a whole grain when the first is
/// written, and those of one with less memory one by one, at twice the cost.
const fn whole_grain(end: usize) -> usize {
    if cfg!(windows) && end % GRAIN >= WHOLE_FROM {
        end.next_multiple_of(GRAIN)
    } else {
        end
    }
}

const WHOLE_FROM: usize = GRAIN / 2;

/// The bits of a grain's pages that the first `pages` pages of a run take of
/// its grain `k`.
fn need(k: usize, pages: usize) -> u16 {
    let here = pages.saturating_sub(k * PAGES).min(PAGES);
    ((1u32 << here) - 1) as u16
}

fn set_bits(word: &Cell<u64>, bits: u64, on: bool) {
    word.set(if on {
        word.get() | bits
    } else {
        word.get() & !bits
    });
}

impl Region {
    /// The region at `at`, if not 0.
    ///
    /// # Safety
    /// There is one, and it stays: the caller has the lock of its part, or a
    /// run of it.
    unsafe fn get(at: usize) -> Option<&'static Self> {
        // SAFETY: by the caller.
        unsafe { (at as *const Self).as_ref() }
    }

    /// Bytes of its start with memory.
    const fn header(grains: usize) -> usize {
        Self::made_at(grains) + grains * 2
    }

    /// Where [`Region::made`] starts in it.
    const fn made_at(grains: usize) -> usize {
        size_of::<Self>() + grains.div_ceil(64) * 16
    }

    /// A new one for part `part`, with every one of its `grains` free but the
    /// first; `None` if the system has not so much.
    fn new(part: usize, grains: usize) -> Option<&'static Self> {
        let bytes = grains * GRAIN;
        assert!(Self::header(grains) <= GRAIN);
        let at = os::reserve_made(bytes, Self::header(grains).next_multiple_of(PAGE), GRAIN);
        if at.is_null() {
            return None;
        }
        let at = at.expose_provenance();
        // SAFETY: the start of the memory just made, zeroed.
        let region = unsafe {
            (at as *mut Self).write(Self {
                part,
                grains,
                next: Cell::new(0),
                warm: Cell::new(0),
                longest: Cell::new(grains - 1),
                low: Cell::new(1),
                top: Cell::new(0),
            });
            Self::get(at)
        }?;
        region.mark(0, 1, true);
        Some(region)
    }

    /// Gives the addresses of the region at `at` back to the system.
    ///
    /// # Safety
    /// Nobody else knows it, and it has `grains`.
    unsafe fn release(at: usize, grains: usize) {
        // SAFETY: by the caller; of `Region::new` with these numbers.
        unsafe { os::release(at as *mut u8, grains * GRAIN, GRAIN) };
    }

    fn start(&self) -> usize {
        std::ptr::from_ref(self).addr()
    }

    /// It has no run out, and no memory but for its start.
    fn is_empty(&self) -> bool {
        self.warm.get() == 0 && self.next_used(1) == self.grains
    }

    /// Per grain a bit: it is somebody's. And, good for the free ones, another:
    /// all its pages have memory.
    fn words(&self) -> (&[Cell<u64>], &[Cell<u64>]) {
        let at = self.start() + size_of::<Self>();
        let n = self.grains.div_ceil(64);
        // SAFETY: they come after the header (see [`Region::header`]).
        unsafe { std::slice::from_raw_parts(at as *const _, 2 * n) }.split_at(n)
    }

    /// Per grain, its pages with memory.
    fn made(&self) -> &[AtomicU16] {
        let at = self.start() + Self::made_at(self.grains);
        // SAFETY: as in `words`.
        unsafe { std::slice::from_raw_parts(at as *const _, self.grains) }
    }

    /// It is somebody's.
    fn is_used(&self, i: usize) -> bool {
        self.words().0[i / 64].get() >> (i % 64) & 1 != 0
    }

    fn mark(&self, first: usize, grains: usize, used: bool) {
        let end = first + grains;
        let mut i = first;
        while i < end {
            let n = (64 - i % 64).min(end - i);
            let bits = (u64::MAX >> (64 - n)) << (i % 64);
            set_bits(&self.words().0[i / 64], bits, used);
            i += n;
        }
    }

    /// The first grain from `i` on whose bit is set in the words `of` says, or
    /// the end.
    fn first(&self, i: usize, of: impl Fn(u64, u64) -> u64) -> usize {
        let (used, full) = self.words();
        let words = used.iter().zip(full).enumerate().skip(i / 64);
        words
            .map(|(w, (used, full))| {
                let seen = if w == i / 64 {
                    u64::MAX << (i % 64)
                } else {
                    u64::MAX
                };
                (w, of(used.get(), full.get()) & seen)
            })
            .find(|(_, bits)| *bits != 0)
            .map_or(self.grains, |(w, bits)| {
                w * 64 + bits.trailing_zeros() as usize
            })
            .min(self.grains)
    }

    fn next_free(&self, i: usize) -> usize {
        self.first(i, |used, _| !used)
    }

    fn next_used(&self, i: usize) -> usize {
        self.first(i, |used, _| used)
    }

    /// Where the free run that ends before grain `i` starts. The first grain
    /// of a region is never free.
    fn run_start(&self, i: usize) -> usize {
        let used = self.words().0;
        let mut w = i / 64;
        let mut bits = used.get(w).map_or(0, |word| word.get()) & !(u64::MAX << (i % 64));
        while bits == 0 {
            w -= 1;
            bits = used[w].get();
        }
        (w + 1) * 64 - bits.leading_zeros() as usize
    }

    fn pages(&self, first: usize, grains: usize) -> usize {
        let made = &self.made()[first..first + grains];
        made.iter()
            .map(|m| m.load(Relaxed).count_ones() as usize)
            .sum()
    }

    /// Where the first free run of `grains` starts whose first `pages` pages
    /// have memory.
    fn find(&self, grains: usize, pages: usize) -> Option<usize> {
        if self.longest.get() < grains || self.warm.get() < pages {
            return None;
        }
        self.low.set(self.next_free(self.low.get()));
        if pages > 0 {
            return self.find_warm(grains, pages);
        }
        let mut at = self.low.get();
        let mut longest = 0;
        while at < self.grains {
            let end = self.next_used(at);
            if end - at >= grains {
                return Some(at);
            }
            longest = longest.max(end - at);
            at = self.next_free(end);
        }
        self.longest.set(longest);
        None
    }

    /// Of the free runs of `grains` the first with memory in the most of its first
    /// `pages` pages, and in how many; `None` if none has any there.
    fn find_most(&self, grains: usize, pages: usize) -> Option<(usize, usize)> {
        if self.longest.get() < grains || self.warm.get() == 0 {
            return None;
        }
        let made = |i: usize| self.made()[i].load(Relaxed);
        let (whole, rest) = (pages / PAGES, need(pages / PAGES, pages));
        // Of the grain after the whole ones, which may be past the end.
        let last = |i: usize| {
            if rest == 0 {
                0
            } else {
                (made(i) & rest).count_ones() as usize
            }
        };
        let mut best = (0, 0);
        let mut at = self.next_free(self.low.get());
        while at < self.top.get() {
            let end = self.next_used(at);
            if end - at >= grains {
                let mut sum = self.pages(at, whole);
                // From `top` on there is none to gain.
                for first in at..=(end - grains).min(self.top.get()) {
                    if first > at {
                        sum += self.pages(first + whole - 1, 1);
                        sum -= self.pages(first - 1, 1);
                    }
                    let warm = sum + last(first + whole);
                    if warm > best.1 {
                        best = (first, warm);
                    }
                }
            }
            at = self.next_free(end);
        }
        (best.1 > 0).then_some(best)
    }

    fn find_warm(&self, grains: usize, pages: usize) -> Option<usize> {
        let made = self.made();
        // Every grain that needs memory needs all of it, but for the last.
        let whole = pages / PAGES;
        let rest = need(whole, pages);
        let has_rest = |i: usize| made[i].load(Relaxed) & rest == rest;
        let fits = |at: usize| self.next_used(at) >= at + grains;
        let mut at = self.low.get();
        if whole == 0 {
            while at < self.top.get() {
                if has_rest(at) && fits(at) {
                    return Some(at);
                }
                at = self.next_free(at + 1);
            }
            return None;
        }
        loop {
            at = self.first(at, |used, full| !used & full);
            if at >= self.top.get() {
                return None;
            }
            let end = self.first(at, |used, full| used | !full);
            // Of the places in there only the first may do: if not for its
            // end, then the others are too near to it too.
            let warm = end - at > whole
                || end - at == whole && (rest == 0 || { end < self.grains && has_rest(end) });
            if warm && fits(at) {
                return Some(at);
            }
            at = end;
        }
    }

    /// The free grains `first .. first + grains` are somebody's; the pages
    /// with memory they have.
    fn take(&self, first: usize, grains: usize) -> usize {
        self.mark(first, grains, true);
        let pages = self.pages(first, grains);
        self.warm.set(self.warm.get() - pages);
        if first == self.low.get() {
            self.low.set(first + grains);
        }
        pages
    }

    /// They are free again.
    fn put(&self, first: usize, grains: usize) -> usize {
        self.mark(first, grains, false);
        let mut pages = 0;
        let full = self.words().1;
        for (i, made) in self.made().iter().enumerate().skip(first).take(grains) {
            let made = made.load(Relaxed);
            pages += made.count_ones() as usize;
            set_bits(&full[i / 64], 1 << (i % 64), made == u16::MAX);
        }
        self.warm.set(self.warm.get() + pages);
        self.low.set(self.low.get().min(first));
        if pages > 0 {
            self.top.set(self.top.get().max(first + grains));
        }
        let run = self.next_used(first) - self.run_start(first);
        self.longest.set(self.longest.get().max(run));
        pages
    }

    /// The free grains with memory at the end, with the free ones between
    /// them, of `pages` pages at least or as many as there are in one run.
    fn last_warm(&self, pages: usize) -> Option<(usize, usize)> {
        let made = self.made();
        let mut end = self.top.get();
        while end > 0 && (self.is_used(end - 1) || made[end - 1].load(Relaxed) == 0) {
            end -= 1;
        }
        self.top.set(end);
        let mut first = end;
        let mut found = 0;
        while found < pages && first > 0 && !self.is_used(first - 1) {
            first -= 1;
            found += made[first].load(Relaxed).count_ones() as usize;
        }
        (found > 0).then_some((first, end - first))
    }
}

/// The parts: so threads in a burst do not queue on one lock.
pub(crate) const PARTS: usize = 16;

#[repr(align(128))]
struct Part {
    regions: Mutex<Regions>,
    /// [`Regions::warm`] and [`Regions::condemned`] as they were when the lock
    /// was last given back, to be read without it.
    warm: AtomicUsize,
    condemned: AtomicUsize,
}

/// What a part has, in pages but for the first two.
struct Regions {
    /// The first region, 0 for none. New ones go to the end.
    first: usize,
    /// Bytes of addresses.
    bytes: usize,
    warm: usize,
    /// Of the warm ones.
    condemned: usize,
    /// Of those that are warm and not condemned.
    marks: Marks,
}

static PART: [Part; PARTS] = [const {
    Part {
        regions: Mutex::new(Regions::EMPTY),
        warm: AtomicUsize::new(0),
        condemned: AtomicUsize::new(0),
    }
}; PARTS];

impl Regions {
    const EMPTY: Self = Self {
        first: 0,
        bytes: 0,
        warm: 0,
        condemned: 0,
        marks: Marks::EMPTY,
    };

    fn each(&self) -> impl Iterator<Item = &'static Region> + use<> {
        // SAFETY: whoever has a `Regions` has the lock of the part.
        unsafe { std::iter::successors(Region::get(self.first), |r| Region::get(r.next.get())) }
    }

    /// Those of `region` from `first` on leave.
    fn take(&mut self, region: &Region, first: usize, grains: usize) -> Run {
        self.warm -= region.take(first, grains);
        self.condemned = self.condemned.min(self.warm);
        self.marks.see(self.warm - self.condemned);
        Run {
            region: region.start(),
            first,
            grains,
        }
    }

    /// `run`, of `region`, is free again, its memory `condemned` or not.
    fn put(&mut self, region: &Region, run: Run, condemned: bool) {
        let pages = region.put(run.first, run.grains);
        self.warm += pages;
        if condemned {
            self.condemned += pages;
        }
    }

    fn link(&mut self, region: &Region) {
        match self.each().last() {
            Some(last) => last.next.set(region.start()),
            None => self.first = region.start(),
        }
        self.bytes += region.grains * GRAIN;
    }

    fn unlink(&mut self, region: &Region) {
        let (at, next) = (region.start(), region.next.get());
        if self.first == at {
            self.first = next;
        } else if let Some(before) = self.each().find(|r| r.next.get() == at) {
            before.next.set(next);
        }
        self.bytes -= region.grains * GRAIN;
    }
}

/// The regions of a part, with its lock. What others read without it is said
/// again when it goes back.
struct Held<'a> {
    part: &'a Part,
    regions: MutexGuard<'a, Regions>,
}

impl std::ops::Deref for Held<'_> {
    type Target = Regions;

    fn deref(&self) -> &Regions {
        &self.regions
    }
}

impl std::ops::DerefMut for Held<'_> {
    fn deref_mut(&mut self) -> &mut Regions {
        &mut self.regions
    }
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        self.part.warm.store(self.regions.warm, Relaxed);
        self.part.condemned.store(self.regions.condemned, Relaxed);
    }
}

impl Part {
    fn held<'a>(&'a self, regions: MutexGuard<'a, Regions>) -> Held<'a> {
        Held {
            part: self,
            regions,
        }
    }

    /// As [`lock()`].
    fn lock(&self) -> Option<Held<'_>> {
        Some(self.held(lock(&self.regions)?))
    }

    /// As [`try_lock`].
    fn try_lock(&self) -> Option<Held<'_>> {
        Some(self.held(try_lock(&self.regions)?))
    }

    /// Waits for the lock only if `wait`.
    fn lock_if(&self, wait: bool) -> Option<Held<'_>> {
        if wait { self.lock() } else { self.try_lock() }
    }

    /// Takes condemned pages out, up to `most` bytes in one run and at least a
    /// grain's; `None` if there are none.
    fn take_condemned(&self, most: usize) -> Option<Run> {
        let mut regions = self.lock()?;
        let pages = regions.condemned.min(most.div_ceil(PAGE));
        let region = regions.each().filter(|r| r.warm.get() > 0).last();
        let found = region.and_then(|region| Some((region, region.last_warm(pages)?)));
        let Some((region, (first, grains))) = found else {
            regions.condemned = 0;
            return None;
        };
        // Before they leave: the marks are of what is not condemned.
        let gone = region.pages(first, grains).min(regions.condemned);
        regions.condemned -= gone;
        Some(regions.take(region, first, grains))
    }
}

/// Grains of a region, the caller's.
#[derive(Clone, Copy)]
pub(crate) struct Run {
    region: usize,
    first: usize,
    grains: usize,
}

impl Run {
    /// The one at `at`, of `grains`, in the region at `region`.
    pub(crate) fn of(region: usize, at: usize, grains: usize) -> Self {
        Self {
            region,
            first: (at - region) / GRAIN,
            grains,
        }
    }

    fn its_region(&self) -> &'static Region {
        // SAFETY: the run is the caller's, so its region stays.
        unsafe { Region::get(self.region) }.expect("a run has a region")
    }

    fn made_of(&self) -> &'static [AtomicU16] {
        &self.its_region().made()[self.first..self.first + self.grains]
    }

    pub(crate) fn region(&self) -> usize {
        self.region
    }

    pub(crate) fn part(&self) -> usize {
        self.its_region().part
    }

    pub(crate) fn start(&self) -> usize {
        self.region + self.first * GRAIN
    }

    pub(crate) fn grains(&self) -> usize {
        self.grains
    }

    /// Its first `grains`, and what is past them.
    pub(crate) fn split(self, grains: usize) -> (Self, Self) {
        let rest = Self {
            first: self.first + grains,
            grains: self.grains - grains,
            ..self
        };
        (Self { grains, ..self }, rest)
    }

    /// The bytes with memory, from its start to the first page without.
    pub(crate) fn made(&self) -> usize {
        let mut pages = 0;
        for made in self.made_of() {
            let here = made.load(Relaxed).trailing_ones() as usize;
            pages += here;
            if here < PAGES {
                break;
            }
        }
        pages * PAGE
    }

    /// All its bytes with memory.
    pub(crate) fn warm(&self) -> usize {
        self.its_region().pages(self.first, self.grains) * PAGE
    }

    /// Makes its memory up to `end` at least, where the first `made` bytes have
    /// it already, and zeroes it from `start` to there if asked to. How many have
    /// it then; `None` if the system has none.
    pub(crate) fn fill(
        &self,
        made: usize,
        start: usize,
        end: usize,
        zeroed: bool,
    ) -> Option<usize> {
        let at = self.start() + made;
        let all = if made < end { whole_grain(end) } else { made };
        // SAFETY: inside the run, the caller's; then all with memory.
        unsafe {
            if made < end && !os::commit(at as *mut u8, all - made) {
                return None;
            }
            if zeroed {
                self.clear(start, end);
            }
        }
        if made < end {
            self.set_made(all);
        }
        Some(all)
    }

    /// Its first `bytes`, or all it has, have memory.
    fn set_made(&self, bytes: usize) {
        let pages = bytes / PAGE;
        let grains = self.made_of().iter().enumerate();
        for (k, made) in grains.take(pages.div_ceil(PAGES)) {
            made.store(made.load(Relaxed) | need(k, pages), Relaxed);
        }
    }

    /// Zeroes what is not zero in the bytes `from .. to`. What had no memory
    /// until now is not said to have it yet: a grain with none is as the system
    /// makes it.
    ///
    /// # Safety
    /// Nobody else uses them, and all have memory by now.
    unsafe fn clear(&self, from: usize, to: usize) {
        for (k, made) in self.made_of().iter().enumerate().skip(from / GRAIN) {
            let (a, b) = (from.max(k * GRAIN), to.min((k + 1) * GRAIN));
            if a >= b {
                return;
            }
            if made.load(Relaxed) != 0 {
                // SAFETY: by the caller.
                unsafe { ((self.start() + a) as *mut u8).write_bytes(0, b - a) };
            }
        }
    }

    /// Gives memory back to the system, the end first, until at most `most`
    /// bytes have some; how many do: as before if the system does not take it.
    pub(crate) fn cut(&self, most: usize) -> usize {
        let made = self.made_of();
        let all = self.warm();
        let mut left = all;
        let mut from = self.grains;
        while left > most {
            from -= 1;
            left -= made[from].load(Relaxed).count_ones() as usize * PAGE;
        }
        let at = (self.start() + from * GRAIN) as *mut u8;
        // SAFETY: whole grains of a run, the caller's, that nobody uses.
        if from < self.grains && !unsafe { os::renew(at, (self.grains - from) * GRAIN) } {
            return all;
        }
        made[from..].iter().for_each(|m| m.store(0, Relaxed));
        left
    }

    /// Takes the `more` grains after it too, if they are free: they, with the
    /// memory they have.
    pub(crate) fn extend(&self, more: usize) -> Option<Self> {
        let region = self.its_region();
        let first = self.first + self.grains;
        let mut regions = PART[region.part].lock()?;
        (region.next_used(first) >= first + more).then(|| regions.take(region, first, more))
    }

    /// Gives the run back to its part. A region left with nothing goes back to
    /// the system, unless it is the only one of the part. The bytes it had, if
    /// they are lost (see [`Run::lose`]).
    pub(crate) fn give(self) -> usize {
        let region = self.its_region();
        let Some(mut regions) = PART[region.part].lock() else {
            return self.lose();
        };
        regions.put(region, self, false);
        let over = region.is_empty() && regions.bytes > region.grains * GRAIN;
        if over {
            regions.unlink(region);
        }
        drop(regions);
        if over {
            // SAFETY: out of the list and with no run out.
            unsafe { Region::release(region.start(), region.grains) };
        }
        0
    }

    /// The lock of its part is not to be had: its addresses stay taken, and its
    /// memory goes back to the system. How many bytes that was.
    fn lose(self) -> usize {
        let bytes = self.warm();
        self.cut(0);
        bytes
    }
}

/// Gives `runs`, with memory, back to their parts, `condemned` or not. The
/// bytes of those that are lost (see [`Run::lose`]).
pub(crate) fn give_all(runs: impl Iterator<Item = Run>, condemned: bool) -> usize {
    // Most are of one part: its lock is taken once.
    let mut held: Option<Held<'_>> = None;
    let mut lost = 0;
    for run in runs {
        let region = run.its_region();
        let part = &PART[region.part];
        if !held.as_ref().is_some_and(|h| std::ptr::eq(h.part, part)) {
            // Back before the next is taken: never two at a time.
            drop(held.take());
            held = part.lock();
        }
        match &mut held {
            Some(regions) => regions.put(region, run, condemned),
            None => lost += run.lose(),
        }
    }
    lost
}

/// The first run of `grains` of part `k` whose first `pages` pages have memory.
/// With `wait` not given, also `None` if another has the lock.
pub(crate) fn take(k: usize, grains: usize, pages: usize, wait: bool) -> Option<Run> {
    let part = &PART[k];
    if part.warm.load(Relaxed) < pages {
        return None;
    }
    let mut regions = part.lock_if(wait)?;
    let (region, first) = regions
        .each()
        .find_map(|region| Some((region, region.find(grains, pages)?)))?;
    Some(regions.take(region, first, grains))
}

/// Of the free runs of `grains` of every part, from `mine` on, the one with memory
/// in the most of its first `pages` pages: what the system has to add is the
/// least. `None` if none has any. Parts whose lock another has are passed over,
/// but for `mine`.
pub(crate) fn take_most(mine: usize, grains: usize, pages: usize) -> Option<Run> {
    let find = |regions: &Regions| {
        let found = regions.each().filter_map(|r| {
            r.find_most(grains, pages)
                .map(|(first, pages)| (r, first, pages))
        });
        found.reduce(|best, r| if r.2 > best.2 { r } else { best })
    };
    let mut best = (mine, 0);
    for k in (0..PARTS).map(|n| (mine + n) % PARTS) {
        let part = &PART[k];
        if part.warm.load(Relaxed) > best.1
            && let Some(regions) = part.lock_if(k == mine)
            && let Some((.., pages)) = find(&regions)
            && pages > best.1
        {
            best = (k, pages);
        }
    }
    if best.1 == 0 {
        return None;
    }
    // Looked for again: the lock was not kept.
    let mut regions = PART[best.0].lock()?;
    let (region, first, _) = find(&regions)?;
    Some(regions.take(region, first, grains))
}

/// A run of `grains` in a new region of part `k`.
pub(crate) fn take_new(k: usize, grains: usize) -> Option<Run> {
    take_new_of(k, grains, addresses_are_few)
}

/// As [`take_new`]; `few` says whether addresses are.
fn take_new_of(k: usize, grains: usize, few: impl FnOnce() -> bool) -> Option<Run> {
    let part = &PART[k];
    let has = part.lock()?.bytes;
    let bytes = if few() {
        REGION_FEW.max(has / 4)
    } else {
        REGION.max(has)
    };
    let least = grains + 1;
    let mut size = (bytes.min(REGION_MAX) / GRAIN).max(least);
    let region = loop {
        if let Some(region) = Region::new(k, size) {
            break region;
        }
        if size == least {
            return None;
        }
        // As many addresses as there are.
        size = (size / 2).max(least);
    };
    let Some(mut regions) = part.lock() else {
        // SAFETY: just made.
        unsafe { Region::release(region.start(), region.grains) };
        return None;
    };
    regions.link(region);
    Some(regions.take(region, 1, grains))
}

/// Condemns the pages part `k` kept warm the whole time since the last step of
/// this kind, until their bytes have used up `most`; whether that was all of
/// them: then the time starts again.
pub(crate) fn condemn(k: usize, step: Step, most: &mut usize) -> bool {
    let part = &PART[k];
    if part.warm.load(Relaxed) == 0 {
        return true;
    }
    let Some(mut regions) = part.lock() else {
        return true;
    };
    let kept = regions.warm - regions.condemned;
    let pages = regions.marks.unused(step, kept).min(most.div_ceil(PAGE));
    regions.condemned += pages;
    *most = most.saturating_sub(pages * PAGE);
    regions.marks.went(step, pages, kept - pages)
}

/// Gives memory of the condemned pages of any part back to the system, up to
/// `most` bytes in one go and at least a grain's; how many, `None` if there
/// are none.
pub(crate) fn release_condemned(most: usize) -> Option<usize> {
    PART.iter()
        .filter(|part| part.condemned.load(Relaxed) > 0)
        .find_map(|part| {
            let run = part.take_condemned(most)?;
            let bytes = run.warm();
            // Not with the lock: it takes the system a while.
            let gone = run.cut(0) == 0;
            (run.give() > 0 || gone).then_some(bytes)
        })
}

/// Gives the regions with nothing in them back to the system, the last ones too.
pub(crate) fn release_empty() {
    for part in &PART {
        while let Some(mut regions) = part.lock() {
            let Some(region) = regions.each().find(|r| r.is_empty()) else {
                break;
            };
            regions.unlink(region);
            drop(regions);
            // SAFETY: out of the list and with no run out.
            unsafe { Region::release(region.start(), region.grains) };
        }
    }
}

/// Takes every lock, for the time of a `fork`.
#[cfg(all(unix, not(miri)))]
pub(crate) fn shut() {
    PART.iter().for_each(|part| part.regions.shut());
}

/// Gives them back.
///
/// # Safety
/// As [`Mutex::open`], after [`shut`].
#[cfg(all(unix, not(miri)))]
pub(crate) unsafe fn open() {
    // SAFETY: by the caller.
    PART.iter().for_each(|part| unsafe { part.regions.open() });
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Runs `f` in a process of its own, where no other test has taken or
    /// given anything: `name` is the test that calls. (Miri has no processes,
    /// and runs the tests one at a time: there what the others left is dropped.)
    pub(crate) fn alone(name: &str, f: impl FnOnce()) {
        const CHILD: &str = "HOLD_ALONE";
        if cfg!(miri) {
            afresh();
            crate::large::tests::afresh();
            return f();
        }
        if std::env::var_os(CHILD).is_some() {
            return f();
        }
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name, "--nocapture"])
            .env(CHILD, "1")
            .output()
            .unwrap();
        let out = String::from_utf8_lossy(&child.stdout);
        assert!(
            child.status.success() && out.contains("1 passed"),
            "{out}{}",
            String::from_utf8_lossy(&child.stderr)
        );
    }

    fn afresh() {
        for part in &PART {
            *part.lock().unwrap() = Regions::EMPTY;
        }
    }

    /// The lock of part `k`, not given back while what is returned lives.
    #[cfg(windows)]
    pub(crate) fn taken_away(k: usize) -> impl Drop {
        PART[k].lock().unwrap()
    }

    /// The regions of part `k` as they say they are, against what their bits
    /// say; how many there are.
    fn check(k: usize) -> usize {
        let regions = PART[k].lock().unwrap();
        let mut warm = 0;
        let mut n = 0;
        for region in regions.each() {
            let free: Vec<usize> = (0..region.grains).filter(|&i| !region.is_used(i)).collect();
            let pages = |i: usize| region.made()[i].load(Relaxed).count_ones() as usize;
            assert_eq!(
                region.warm.get(),
                free.iter().map(|&i| pages(i)).sum::<usize>()
            );
            let longest = free.chunk_by(|a, b| a + 1 == *b).map(<[_]>::len).max();
            assert!(region.longest.get() >= longest.unwrap_or(0));
            assert!(free.iter().all(|&i| {
                let full = region.words().1[i / 64].get() >> (i % 64) & 1 != 0;
                full == (pages(i) == PAGES) && i >= region.low.get()
            }));
            assert!(free.iter().all(|&i| i < region.top.get() || pages(i) == 0));
            warm += region.warm.get();
            n += 1;
        }
        assert_eq!(regions.warm, warm);
        assert!(regions.condemned <= warm);
        let kept = warm - regions.condemned;
        for step in [Step::Period, Step::Room] {
            assert!(regions.marks.unused(step, kept) <= kept);
        }
        n
    }

    fn take_warm(grains: usize, pages: usize) -> Option<Run> {
        take(0, grains, pages, true)
    }

    /// A run of part 0 with memory for `pages` pages.
    fn with_memory(grains: usize, pages: usize) -> Run {
        let run = take_warm(grains, pages)
            .or_else(|| take_warm(grains, 0))
            .or_else(|| take_new(0, grains))
            .unwrap();
        // SAFETY: the run is the caller's, and as long.
        assert!(unsafe { os::commit(run.start() as *mut u8, pages * PAGE) });
        run.set_made(pages * PAGE);
        run
    }

    /// Requirement: the last grain of a block that needs most of it is made
    /// whole, so that the system makes its pages together, and no other is.
    #[test]
    #[cfg(windows)]
    fn a_grain_mostly_needed_is_made_whole() {
        let run = take_new(9, 4).unwrap();
        let little = GRAIN + WHOLE_FROM - PAGE;
        assert_eq!(run.fill(0, 0, little, false), Some(little));
        assert_eq!(run.warm(), little);
        assert_eq!(run.fill(little, 0, little + PAGE, false), Some(2 * GRAIN));
        assert_eq!((run.made(), run.warm()), (2 * GRAIN, 2 * GRAIN));
        // What is made already is not made more of.
        assert_eq!(run.fill(2 * GRAIN, 0, PAGE, false), Some(2 * GRAIN));
        assert_eq!(run.warm(), 2 * GRAIN);
        assert_eq!(run.give(), 0);
    }

    /// Requirement: runs given back are one with their neighbours, whichever
    /// comes back first, and the lowest that fits is taken.
    #[test]
    fn neighbours_given_back_are_one_run() {
        alone("span::tests::neighbours_given_back_are_one_run", || {
            let [a, b, c, d] = [3, 5, 2, 1].map(|n| with_memory(n, n * PAGES));
            let at = a.start();
            for order in [[a, b, c], [c, b, a], [b, a, c], [a, c, b]] {
                order.into_iter().for_each(|run| assert_eq!(run.give(), 0));
                // All of it has memory: nothing is asked of the system.
                let all = take_warm(10, 10 * PAGES).expect("one run of ten");
                assert_eq!(all.start(), at);
                assert_eq!(all.made(), 10 * GRAIN);
                assert_eq!(all.give(), 0);
                for run in [a, b, c] {
                    assert_eq!(take_warm(run.grains, 0).unwrap().start(), run.start());
                }
            }
            assert!(take_warm(1, 1).is_none(), "memory nobody gave");
            assert_eq!(d.give(), 0);
            check(0);
        });
    }

    /// Requirement: of two free runs the one with memory is taken, when it is
    /// asked for, though the other comes first.
    #[test]
    fn a_run_with_memory_is_found_after_one_without() {
        alone(
            "span::tests::a_run_with_memory_is_found_after_one_without",
            || {
                let cold = take_new(0, 4).unwrap();
                let _between = with_memory(1, 1);
                let warm = with_memory(4, 3 * PAGES + 5);
                let _after = with_memory(1, 1);
                assert_eq!(cold.give() + warm.give(), 0);
                assert!(take_warm(4, 3 * PAGES + 6).is_none(), "a page too many");
                let found = take_warm(4, 3 * PAGES + 5).unwrap();
                assert_eq!(found.start(), warm.start());
                assert_eq!(take_warm(4, 0).unwrap().start(), cold.start());
            },
        );
    }

    /// Requirement: with no run that has all the memory, the one with the most is
    /// taken, the lowest of equals, in whichever part it is.
    #[test]
    fn the_run_with_the_most_memory_is_taken() {
        alone("span::tests::the_run_with_the_most_memory_is_taken", || {
            assert!(take_most(0, 1, PAGES).is_none(), "nothing has memory");
            let little = with_memory(4, 1);
            let _between = with_memory(1, 1);
            let cold = take_warm(2, 0).unwrap();
            let much = with_memory(3, 3 * PAGES);
            let _after = with_memory(1, 1);
            assert_eq!(little.give() + cold.give() + much.give(), 0);
            // Not from the first free grain, which has none.
            let run = take_most(3, 4, 4 * PAGES).unwrap();
            assert_eq!(run.start(), cold.start() + GRAIN);
            assert_eq!(run.warm(), 3 * GRAIN);
            check(0);
            let other = take_most(3, 4, 4 * PAGES).unwrap();
            assert_eq!(other.start(), little.start());
            assert!(
                take_most(3, 4, 4 * PAGES).is_none(),
                "the rest has no memory"
            );
            // The most is in the second of three regions.
            let runs = [1, 3, 2].map(|n| {
                let run = take_new(1, 4).unwrap();
                // Nothing is written here: only the bits matter.
                run.set_made(n * GRAIN);
                run
            });
            runs.iter().for_each(|run| assert_eq!(run.give(), 0));
            // And more than in the part after.
            let after = [(); 2].map(|()| take_new(2, 4).unwrap());
            after.iter().for_each(|run| run.set_made(2 * GRAIN));
            after.iter().for_each(|run| assert_eq!(run.give(), 0));
            assert_eq!(
                take_most(1, 4, 4 * PAGES).unwrap().region(),
                runs[1].region()
            );
            check(0);
        });
    }

    /// Requirement: what a region finds is what a look at every grain finds,
    /// after any takes, gives, growths and returns of memory to the system.
    #[test]
    fn what_is_found_is_the_first_that_fits() {
        alone("span::tests::what_is_found_is_the_first_that_fits", || {
            let region = Region::new(0, 16).unwrap();
            PART[0].lock().unwrap().link(region);
            let first_fit = |grains: usize, pages: usize| {
                let has = |i: usize| region.made()[i / PAGES].load(Relaxed) >> (i % PAGES) & 1;
                (1..=region.grains.saturating_sub(grains)).find(|&at| {
                    (at..at + grains).all(|i| !region.is_used(i))
                        && (0..pages).all(|p| has(at * PAGES + p) == 1)
                })
            };
            let mut seed = 0x9E37_79B9_7F4A_7C15u64;
            let mut random = |n: usize| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed >> 8) as usize % n
            };
            let mut out: Vec<Run> = Vec::new();
            for _ in 0..if cfg!(miri) { 300 } else { 30_000 } {
                let most = [40, 6, 6, 6][random(4)];
                let grains = 1 + random(most);
                let pages = 1 + random(grains * PAGES);
                let pages = [0, pages, pages][random(3)];
                let mut most = None;
                let needs = random(grains * PAGES + 1);
                let has = |i: usize| region.made()[i / PAGES].load(Relaxed) >> (i % PAGES) & 1;
                for at in 1..=region.grains.saturating_sub(grains) {
                    let start = at * PAGES;
                    let pages = (start..start + needs).map(|i| has(i) as usize).sum();
                    if pages > most.map_or(0, |(_, most)| most)
                        && (at..at + grains).all(|i| !region.is_used(i))
                    {
                        most = Some((at, pages));
                    }
                }
                assert_eq!(region.find_most(grains, needs), most);
                match random(8) {
                    0..4 => {
                        let expected = first_fit(grains, pages);
                        let found = take(0, grains, pages, true);
                        assert_eq!(found.map(|run| run.first), expected);
                        if let Some(run) = found {
                            run.set_made(random(grains * PAGES + 1) * PAGE);
                            out.push(run);
                        }
                    }
                    4..7 if !out.is_empty() => {
                        let run = out.swap_remove(random(out.len()));
                        // Nothing is written here: only the bits matter.
                        if random(4) == 0 {
                            run.made_of().iter().for_each(|m| m.store(0, Relaxed));
                        }
                        assert_eq!(give_all([run].into_iter(), random(2) == 0), 0);
                    }
                    7 if !out.is_empty() => {
                        let i = random(out.len());
                        let end = out[i].first + out[i].grains;
                        let free =
                            end + grains <= region.grains && region.next_used(end) >= end + grains;
                        let more = out[i].extend(grains);
                        assert_eq!(more.is_some(), free);
                        if more.is_some() {
                            out[i].grains += grains;
                        }
                    }
                    _ => {}
                }
                check(0);
            }
        });
    }

    /// Requirement: the memory that goes back is what nobody needed since the
    /// last step of the same kind, from the end, about as much as asked.
    #[test]
    fn unused_memory_goes_from_the_end_a_piece_at_a_time() {
        alone(
            "span::tests::unused_memory_goes_from_the_end_a_piece_at_a_time",
            || {
                const ALL: usize = 40;
                let bytes = |k: usize| PART[k].warm.load(Relaxed) * PAGE;
                let run = with_memory(ALL, ALL * PAGES);
                let at = run.start();
                assert_eq!(run.give(), 0);
                // The first only looks: just given back, it is not unused.
                assert!(condemn(0, Step::Period, &mut { usize::MAX }));
                assert_eq!(release_condemned(usize::MAX), None);
                // Ten grains were needed since: thirty go, in pieces of four.
                assert_eq!(take_warm(10, 10 * PAGES).unwrap().give(), 0);
                assert!(condemn(0, Step::Room, &mut { usize::MAX }));
                assert_eq!(release_condemned(usize::MAX), None, "another kind's mark");
                assert!(!condemn(0, Step::Period, &mut { 20 * GRAIN }), "cut short");
                let mut left = ALL - release_condemned(4 * GRAIN).unwrap() / GRAIN;
                // Some went meanwhile: that the rest was not needed still holds.
                assert!(condemn(0, Step::Period, &mut { usize::MAX }));
                while let Some(gone) = release_condemned(4 * GRAIN) {
                    assert!((GRAIN..=4 * GRAIN).contains(&gone));
                    left -= gone / GRAIN;
                    assert_eq!(bytes(0), left * GRAIN);
                    check(0);
                }
                assert_eq!(left, 10);
                let kept = take_warm(10, 10 * PAGES).expect("what was needed");
                assert_eq!(kept.start(), at);
                // All of it, used or not.
                assert_eq!(kept.give(), 0);
                assert!(condemn(0, Step::All, &mut { usize::MAX }));
                assert_eq!(release_condemned(usize::MAX), Some(10 * GRAIN));
                assert_eq!(bytes(0), 0);
            },
        );
    }

    /// Requirement: a region with nothing in it goes back to the system, but
    /// for the last of its part.
    #[test]
    fn an_empty_region_goes_back() {
        alone("span::tests::an_empty_region_goes_back", || {
            let runs = [(); 3].map(|()| take_new(0, 8).unwrap());
            assert_eq!(check(0), 3);
            // With memory it stays.
            runs[1].set_made(GRAIN);
            for (i, left) in [(0, 2), (1, 2), (2, 1)] {
                assert_eq!(runs[i].give(), 0);
                assert_eq!(check(0), left);
            }
            let mut regions = PART[0].lock().unwrap();
            assert_eq!(
                regions.bytes,
                regions.each().map(|r| r.grains * GRAIN).sum()
            );
            assert_eq!(regions.each().next().unwrap().start(), runs[1].region());
            regions.condemned = regions.warm;
            drop(regions);
            while release_condemned(usize::MAX).is_some() {}
            assert_eq!(check(0), 1, "the last one went too");
            let used = take_new(0, 8).unwrap();
            release_empty();
            assert_eq!(check(0), 1, "not the one that is empty");
            assert_eq!(used.give(), 0);
            release_empty();
            assert_eq!(check(0), 0);
        });
    }

    /// Requirement: a part takes few addresses until it needs many, and then not
    /// many more than it needs.
    #[test]
    fn a_part_takes_addresses_as_it_needs_them() {
        alone(
            "span::tests::a_part_takes_addresses_as_it_needs_them",
            || {
                const RUN: usize = 5;
                for n in 1..=if cfg!(miri) { 20 } else { 400 } {
                    take_warm(RUN, 0)
                        .or_else(|| take_new_of(0, RUN, || true))
                        .expect("addresses");
                    let (bytes, needed) = (PART[0].lock().unwrap().bytes, n * RUN * GRAIN);
                    assert!(bytes <= needed * 3 / 2 + REGION_FEW, "{bytes} for {needed}");
                }
                assert!(check(0) < 20, "too many regions");
            },
        );
    }

    /// Requirement: a run whose memory went back in part, or had some left of
    /// blocks before, is zero once cleared.
    #[test]
    fn a_cleared_run_is_zero() {
        alone("span::tests::a_cleared_run_is_zero", || {
            let bytes = |run: &Run| {
                // SAFETY: the run is the test's, all of it with memory.
                unsafe { std::slice::from_raw_parts_mut(run.start() as *mut u8, 6 * GRAIN) }
            };
            let run = with_memory(6, 6 * PAGES);
            bytes(&run).fill(7);
            // Two grains go back, and one in the middle is another's for a while.
            assert_eq!(run.cut(4 * GRAIN), 4 * GRAIN);
            assert_eq!((run.made(), run.warm()), (4 * GRAIN, 4 * GRAIN));
            assert_eq!(run.split(5).1.give(), 0);
            let last = take_warm(1, 0).unwrap();
            assert_eq!(last.start(), run.start() + 5 * GRAIN);
            // SAFETY: the grain is the test's.
            unsafe {
                assert!(os::commit(last.start() as *mut u8, GRAIN));
                (last.start() as *mut u8).add(100).write(9);
            }
            last.set_made(PAGE);
            assert_eq!((run.made(), run.warm()), (4 * GRAIN, 4 * GRAIN + PAGE));
            // SAFETY: as above.
            unsafe {
                assert!(os::commit(run.start() as *mut u8, 6 * GRAIN));
                (run.start() as *mut u8).write_bytes(0, run.made());
                run.clear(run.made(), 6 * GRAIN);
            }
            assert!(bytes(&run).iter().all(|b| *b == 0));
        });
    }
}
