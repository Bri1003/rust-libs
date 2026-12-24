//! The outcomes, from the threads that have them to the ones that want them.

use std::collections::VecDeque;

use crate::sync::{Condvar, Mutex, MutexGuard};

pub(crate) struct Outbox<T> {
    inside: Mutex<Inside<T>>,
    ready: Condvar,
}

struct Inside<T> {
    items: VecDeque<T>,
    /// Threads in [`Outbox::next`] with nothing to take.
    waiting: usize,
    /// Nothing else will come.
    over: bool,
}

/// The outbox while outcomes are put in it: whoever waits is told at the end.
pub(crate) struct Putting<'a, T> {
    inside: MutexGuard<'a, Inside<T>>,
    ready: &'a Condvar,
    put: usize,
}

impl<T> Outbox<T> {
    /// With room for `room` outcomes: nothing is allocated after, if there
    /// are never more.
    pub(crate) fn new(room: usize) -> Self {
        Self {
            inside: Mutex::new(Inside {
                items: VecDeque::with_capacity(room),
                waiting: 0,
                over: false,
            }),
            ready: Condvar::new(),
        }
    }

    pub(crate) fn putting(&self) -> Putting<'_, T> {
        Putting {
            inside: self.inside.lock().unwrap(),
            ready: &self.ready,
            put: 0,
        }
    }

    /// The next outcome, waited for; `None` when there will be no other.
    pub(crate) fn next(&self) -> Option<T> {
        let mut inside = self.inside.lock().unwrap();
        loop {
            if let Some(item) = inside.items.pop_front() {
                return Some(item);
            }
            if inside.over {
                return None;
            }
            inside.waiting += 1;
            inside = self.ready.wait(inside).unwrap();
            inside.waiting -= 1;
        }
    }

    /// The next outcome, if it is there.
    pub(crate) fn try_next(&self) -> Option<T> {
        self.inside.lock().unwrap().items.pop_front()
    }

    /// There will be no other.
    pub(crate) fn finish(&self) {
        self.inside.lock().unwrap().over = true;
        self.ready.notify_all();
    }
}

impl<T> Putting<'_, T> {
    pub(crate) fn put(&mut self, item: T) {
        self.inside.items.push_back(item);
        self.put += 1;
    }
}

impl<T> Drop for Putting<'_, T> {
    fn drop(&mut self) {
        // With nobody waiting there is no call to the system.
        for _ in 0..self.put.min(self.inside.waiting) {
            self.ready.notify_one();
        }
    }
}
