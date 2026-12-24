//! The open files of a system, by number.

#![forbid(unsafe_code)]

use crate::locks::lock;
use crate::sync::{Mutex, MutexGuard};

/// The number of a file that is closed is given again.
#[derive(Debug)]
pub(crate) struct Shelf<F>(Mutex<Vec<Option<F>>>);

impl<F> Default for Shelf<F> {
    fn default() -> Self {
        Self(Mutex::new(Vec::new()))
    }
}

/// The files, while nobody else opens or closes any.
pub(crate) struct Open<'a, F>(MutexGuard<'a, Vec<Option<F>>>);

impl<F> Shelf<F> {
    /// The least number that is free, from here on of this file.
    pub(crate) fn put(&self, file: F) -> u32 {
        let mut files = lock(&self.0);
        let free = files.iter().position(Option::is_none);
        let number = free.unwrap_or(files.len());
        if number == files.len() {
            files.push(None);
        }
        files[number] = Some(file);
        number as u32
    }

    pub(crate) fn close(&self, number: u32) {
        let file = lock(&self.0)[number as usize].take();
        // Without the lock: the system may take its time.
        drop(file);
    }

    pub(crate) fn close_all(&self) {
        let files = std::mem::take(&mut *lock(&self.0));
        drop(files);
    }

    pub(crate) fn open(&self) -> Open<'_, F> {
        Open(lock(&self.0))
    }
}

impl<F> Open<'_, F> {
    /// One that is not closed.
    pub(crate) fn get(&self, number: u32) -> &F {
        self.0[number as usize].as_ref().expect("it has reads")
    }

    #[cfg(windows)]
    pub(crate) fn iter(&self) -> impl Iterator<Item = &F> {
        self.0.iter().flatten()
    }
}
