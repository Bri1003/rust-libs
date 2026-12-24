//! Whose the pages of the arena are.
//!
//! A page is free, or has holders: the read that fills it, then each block
//! with bytes in it. The last to let it go frees it. A part of the pages is
//! kept for urgent reads, which go there when the rest is full: so many blocks
//! nobody has collected yet do not stop them.

use std::ptr::NonNull;

use crate::memory::Memory;
use crate::plan::{PAGE, RESERVE, View};
use crate::runs::Runs;
use crate::sync::{Mutex, MutexGuard};

pub(crate) struct Store {
    memory: Memory,
    pages: Mutex<Pages>,
    /// Has the thread that reads look again: it may be waiting for memory.
    wake: Box<dyn Fn() + Send + Sync>,
}

pub(crate) struct Pages {
    /// For every read.
    main: Runs,
    /// For the urgent ones, after the others.
    spare: Runs,
    /// Of each page.
    holders: Vec<u32>,
    /// How many pages in a row were asked for last, and for an urgent read or
    /// not, if there were none.
    wanted: Option<(u32, bool)>,
    #[cfg(test)]
    guard: Option<crate::memory::Guard>,
}

impl Store {
    pub(crate) fn new(memory: Memory, wake: Box<dyn Fn() + Send + Sync>) -> Self {
        let pages = (memory.len() / PAGE) as u32;
        let spare = pages / RESERVE;
        Self {
            pages: Mutex::new(Pages {
                main: Runs::new(pages - spare),
                spare: Runs::new(spare),
                holders: vec![0; pages as usize],
                wanted: None,
                #[cfg(test)]
                guard: None,
            }),
            memory,
            wake,
        }
    }

    pub(crate) fn as_ptr(&self) -> NonNull<u8> {
        self.memory.as_ptr()
    }

    pub(crate) fn len(&self) -> usize {
        self.memory.len()
    }

    /// Pages of the longest read that can ever be had.
    pub(crate) fn longest(&self) -> u32 {
        self.pages().main.len()
    }

    pub(crate) fn pages(&self) -> MutexGuard<'_, Pages> {
        self.pages.lock().unwrap()
    }

    /// The bytes of a view.
    ///
    /// # Safety
    /// The caller holds its pages for as long as it has the bytes, and no read
    /// is filling them.
    pub(crate) unsafe fn bytes(&self, view: View) -> &[u8] {
        // SAFETY: inside the memory, which was zeroed when it was made; by the
        // caller, nobody writes there.
        unsafe {
            let at = self.as_ptr().as_ptr().add(view.at);
            std::slice::from_raw_parts(at, view.len as usize)
        }
    }

    /// A holder of a view lets it go, from any thread.
    pub(crate) fn let_go(&self, view: View) {
        let (first, count) = view.pages();
        let wanted = self.pages().let_go(first, count);
        if wanted {
            (self.wake)();
        }
    }
}

impl Pages {
    /// The first of `count` pages in a row, with one holder each.
    pub(crate) fn take(&mut self, count: u32, urgent: bool) -> Option<u32> {
        let mut first = self.main.take(count);
        if first.is_none() && urgent {
            first = self.spare.take(count).map(|at| at + self.main.len());
        }
        self.wanted = match first {
            Some(_) => None,
            None => Some((count, urgent)),
        };
        let first = first?;
        #[cfg(test)]
        self.shut(first, count, false);
        self.holders[first as usize..][..count as usize].fill(1);
        Some(first)
    }

    /// One more holder for the pages of a view.
    pub(crate) fn hold(&mut self, view: View) {
        let (first, count) = view.pages();
        for holders in &mut self.holders[first as usize..][..count as usize] {
            debug_assert_ne!(*holders, 0);
            *holders += 1;
        }
    }

    /// One holder less for some pages; true if what is free now is enough for
    /// the read that waits.
    pub(crate) fn let_go(&mut self, first: u32, count: u32) -> bool {
        let mut enough = false;
        let mut from = first;
        for page in first..first + count {
            let holders = &mut self.holders[page as usize];
            debug_assert_ne!(*holders, 0);
            *holders -= 1;
            if *holders > 0 {
                enough |= self.free(from, page);
                from = page + 1;
            }
        }
        enough |= self.free(from, first + count);
        if enough {
            // One wake is enough.
            self.wanted = None;
        }
        enough
    }

    /// Frees the pages from one to another, all of one part.
    fn free(&mut self, from: u32, to: u32) -> bool {
        if from == to {
            return false;
        }
        #[cfg(test)]
        self.shut(from, to - from, true);
        let main = self.main.len();
        let long = if from < main {
            self.main.give(from, to - from)
        } else {
            self.spare.give(from - main, to - from)
        };
        self.wanted
            .is_some_and(|(count, urgent)| long >= count && (urgent || from < main))
    }

    /// Pages nobody holds.
    pub(crate) fn unused(&self) -> u32 {
        self.main.free() + self.spare.free()
    }
}

/// In the tests of real reads what is free cannot be touched: not by a block
/// that is gone, nor by a system still writing where it was told to.
#[cfg(test)]
impl Store {
    pub(crate) fn guard(&self) {
        let mut pages = self.pages();
        let all = pages.unused();
        assert_eq!(all as usize * PAGE, self.len());
        pages.guard = Some(self.memory.guard());
        pages.shut(0, all, true);
    }
}

#[cfg(test)]
impl Pages {
    fn shut(&self, first: u32, count: u32, shut: bool) {
        if let Some(guard) = &self.guard {
            // SAFETY: free pages, before anybody has them or after; the memory
            // is there as long as the store, which these are of.
            unsafe { guard.shut(first, count, shut) };
        }
    }
}
