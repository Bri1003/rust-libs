//! Which pages of a range are free, as runs: those side by side are always one.
//!
//! A free run says how long it is at both its ends, so one given back finds
//! its neighbours at once; runs of like lengths are in a list, and a bit says
//! which lists have some. Taking and giving cost the same however many pages
//! there are.

#![forbid(unsafe_code)]

const NONE: u32 = u32::MAX;

/// Up to here a list has runs of one length; past, eight to each doubling.
const EXACT: u32 = 64;

const LISTS: usize = EXACT as usize + 26 * 8;

#[derive(Debug)]
pub(crate) struct Runs {
    /// How long a free run is, at its first page and at its last; 0 elsewhere.
    long: Vec<u32>,
    /// By its first page, the runs before and after a free one in its list.
    links: Vec<[u32; 2]>,
    /// The first run of each list.
    lists: [u32; LISTS],
    /// Which lists have one.
    some: [u64; LISTS.div_ceil(64)],
    free: u32,
}

const fn list(long: u32) -> usize {
    if long < EXACT {
        return long as usize;
    }
    let top = long.ilog2();
    (EXACT + (top - EXACT.ilog2()) * 8 + ((long >> (top - 3)) & 7)) as usize
}

impl Runs {
    /// Pages from 0 to `pages`, all free: nothing is allocated after.
    pub(crate) fn new(pages: u32) -> Self {
        let mut runs = Self {
            long: vec![0; pages as usize],
            links: vec![[NONE; 2]; pages as usize],
            lists: [NONE; LISTS],
            some: [0; LISTS.div_ceil(64)],
            free: pages,
        };
        if pages > 0 {
            runs.link(0, pages);
        }
        runs
    }

    pub(crate) fn len(&self) -> u32 {
        self.long.len() as u32
    }

    pub(crate) fn free(&self) -> u32 {
        self.free
    }

    /// The first of `pages` pages in a row, now taken; `None` if there is no
    /// such run. `pages` is not 0.
    pub(crate) fn take(&mut self, pages: u32) -> Option<u32> {
        let first = self.find(pages)?;
        let long = self.long[first as usize];
        self.unlink(first);
        if long > pages {
            self.link(first + pages, long - pages);
        }
        self.free -= pages;
        Some(first)
    }

    /// Takes some pages of the free run that starts at `run`.
    pub(crate) fn cut(&mut self, run: u32, first: u32, pages: u32) {
        let end = run + self.long[run as usize];
        debug_assert!(run <= first && first + pages <= end);
        self.unlink(run);
        if run < first {
            self.link(run, first - run);
        }
        if first + pages < end {
            self.link(first + pages, end - first - pages);
        }
        self.free -= pages;
    }

    /// Gives back pages taken before, and says how long the free run they are
    /// in is now.
    pub(crate) fn give(&mut self, first: u32, pages: u32) -> u32 {
        self.free += pages;
        let (mut from, mut to) = (first, first + pages);
        if from > 0 && self.long[from as usize - 1] != 0 {
            from -= self.long[from as usize - 1];
            self.unlink(from);
        }
        if let Some(&long) = self.long.get(to as usize)
            && long != 0
        {
            self.unlink(to);
            to += long;
        }
        self.link(from, to - from);
        to - from
    }

    /// A free run of at least `pages`, of the shortest there are.
    fn find(&self, pages: u32) -> Option<u32> {
        let own = list(pages);
        // Past the exact ones the runs of its list may be shorter.
        let mut run = self.lists[own];
        while run != NONE {
            if self.long[run as usize] >= pages {
                return Some(run);
            }
            run = self.links[run as usize][1];
        }
        let mut word = (own + 1) / 64;
        let mut some = self.some[word] & (!0 << ((own + 1) % 64));
        while some == 0 {
            word += 1;
            some = *self.some.get(word)?;
        }
        Some(self.lists[word * 64 + some.trailing_zeros() as usize])
    }

    fn link(&mut self, first: u32, long: u32) {
        self.long[first as usize] = long;
        self.long[(first + long) as usize - 1] = long;
        let list = list(long);
        let after = std::mem::replace(&mut self.lists[list], first);
        self.links[first as usize] = [NONE, after];
        if after != NONE {
            self.links[after as usize][0] = first;
        }
        self.some[list / 64] |= 1 << (list % 64);
    }

    fn unlink(&mut self, first: u32) {
        let long = std::mem::take(&mut self.long[first as usize]);
        self.long[(first + long) as usize - 1] = 0;
        let list = list(long);
        let [before, after] = self.links[first as usize];
        if after != NONE {
            self.links[after as usize][0] = before;
        }
        if before != NONE {
            self.links[before as usize][1] = after;
            return;
        }
        self.lists[list] = after;
        if after == NONE {
            self.some[list / 64] &= !(1 << (list % 64));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::{Rng, Seed};

    /// Requirement: a longer run is never in a list before a shorter one's, and
    /// each length has a list.
    #[test]
    fn the_lists_go_by_length() {
        assert_eq!((1..EXACT).map(list).collect::<Vec<_>>(), {
            (1..64).collect::<Vec<usize>>()
        });
        let mut last = 0;
        for long in (1..5000).chain((13..32).flat_map(|n| [(1 << n) - 1, 1 << n])) {
            let list = list(long);
            assert!(list >= last && list < LISTS, "{long}");
            last = list;
        }
        assert_eq!(list(u32::MAX), LISTS - 1);
    }

    /// Requirement: pages are of one taker at a time; what is given back joins
    /// what is free next to it; a run is found whenever there is one.
    #[test]
    fn a_run_is_found_whenever_there_is_one() {
        const PAGES: usize = 700;
        let (seeds, steps) = if cfg!(miri) { (3, 40) } else { (300, 400) };
        for seed in 0..seeds {
            let _seed = Seed(seed);
            let mut rng = Rng::new(seed);
            let mut runs = Runs::new(PAGES as u32);
            let mut used = [false; PAGES];
            let mut taken: Vec<(u32, u32)> = Vec::new();
            let most = [8, 64, 300][seed as usize % 3];
            for _ in 0..steps {
                if rng.one_in(2) && !taken.is_empty() {
                    let (first, pages) = taken.swap_remove(rng.below(taken.len() as u64) as usize);
                    // Any part of it goes back by itself.
                    let cut = rng.below(u64::from(pages) + 1) as u32;
                    for (first, pages) in [(first, cut), (first + cut, pages - cut)] {
                        if pages > 0 {
                            used[first as usize..(first + pages) as usize].fill(false);
                            let long = runs.give(first, pages) as usize;
                            let there = used.split(|u| *u).map(<[bool]>::len);
                            assert!(there.into_iter().any(|l| l == long));
                        }
                    }
                } else if rng.one_in(5) && used.contains(&false) {
                    // From the middle of a run.
                    let any = (0..).map(|_| rng.below(PAGES as u64) as usize);
                    let inside = any.into_iter().find(|page| !used[*page]).unwrap();
                    let from = used[..inside].iter().rposition(|u| *u).map_or(0, |u| u + 1);
                    let free = used[inside..].iter().take_while(|u| !**u).count();
                    let pages = rng.below(free as u64) as usize + 1;
                    runs.cut(from as u32, inside as u32, pages as u32);
                    used[inside..inside + pages].fill(true);
                    taken.push((inside as u32, pages as u32));
                } else {
                    let pages = rng.below(most) as u32 + 1;
                    let longest = used.split(|u| *u).map(<[bool]>::len).max().unwrap();
                    let first = runs.take(pages);
                    assert_eq!(first.is_some(), longest >= pages as usize);
                    if let Some(first) = first {
                        let range = &mut used[first as usize..(first + pages) as usize];
                        assert!(range.iter().all(|u| !u));
                        range.fill(true);
                        taken.push((first, pages));
                    }
                }
                let free = used.iter().filter(|u| !**u).count();
                assert_eq!(runs.free() as usize, free);
            }
            for (first, pages) in taken {
                runs.give(first, pages);
            }
            // Whole again.
            assert_eq!(runs.take(PAGES as u32), Some(0));
            assert_eq!((runs.take(1), runs.free()), (None, 0));
        }
    }
}
