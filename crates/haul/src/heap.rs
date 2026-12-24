//! A heap of slots, the least key first, in which a slot is also changed and
//! taken out from where it is.

#![forbid(unsafe_code)]

/// The place of a slot that is not in the heap.
const NOWHERE: u32 = u32::MAX;

/// Children of a place: with four, a key moves through half the levels, and
/// the ones it is compared with are side by side.
const WAYS: usize = 4;

/// What goes first: the urgent, then the lower order, then who came earlier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Key(u64, u64);

impl Key {
    /// `arrival` is under 2^63.
    pub(crate) const fn new(urgent: bool, order: u64, arrival: u64) -> Self {
        Self(
            ((!urgent as u64) << 63) | (order >> 1),
            (order << 63) | arrival,
        )
    }

    pub(crate) const fn is_urgent(self) -> bool {
        self.0 >> 63 == 0
    }
}

#[derive(Debug)]
pub(crate) struct Heap {
    items: Vec<(Key, u32)>,
    /// Where each slot is in `items`.
    place: Vec<u32>,
}

impl Heap {
    /// For the slots from 0 to `slots`: nothing is allocated after.
    pub(crate) fn new(slots: usize) -> Self {
        Self {
            items: Vec::with_capacity(slots),
            place: vec![NOWHERE; slots],
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.items.len()
    }

    /// The least key, and whose it is.
    pub(crate) fn first(&self) -> Option<(Key, u32)> {
        self.items.first().copied()
    }

    /// The key of a slot, if it is in.
    pub(crate) fn key(&self, slot: u32) -> Option<Key> {
        let item = self.items.get(self.place[slot as usize] as usize)?;
        Some(item.0)
    }

    /// Puts a slot that is not in.
    pub(crate) fn put(&mut self, slot: u32, key: Key) {
        debug_assert_eq!(self.place[slot as usize], NOWHERE);
        self.items.push((key, slot));
        self.rise(self.items.len() - 1, (key, slot));
    }

    /// Another key for a slot that is in.
    pub(crate) fn change(&mut self, slot: u32, key: Key) {
        self.settle(self.place[slot as usize] as usize, (key, slot));
    }

    /// Takes a slot out; false if it is not in.
    pub(crate) fn take(&mut self, slot: u32) -> bool {
        let at = std::mem::replace(&mut self.place[slot as usize], NOWHERE) as usize;
        if at >= self.items.len() {
            return false;
        }
        let last = self.items.pop().expect("one is in");
        if at < self.items.len() {
            self.settle(at, last);
        }
        true
    }

    /// `item` from `at`, which is free, to where it belongs.
    fn settle(&mut self, at: usize, item: (Key, u32)) {
        if at > 0 && item.0 < self.items[(at - 1) / WAYS].0 {
            self.rise(at, item);
        } else {
            self.sink(at, item);
        }
    }

    fn rise(&mut self, mut at: usize, item: (Key, u32)) {
        while at > 0 {
            let up = (at - 1) / WAYS;
            if self.items[up].0 <= item.0 {
                break;
            }
            self.set(at, self.items[up]);
            at = up;
        }
        self.set(at, item);
    }

    fn sink(&mut self, mut at: usize, item: (Key, u32)) {
        loop {
            let from = at * WAYS + 1;
            let to = (from + WAYS).min(self.items.len());
            let Some(least) = (from..to).min_by_key(|child| self.items[*child].0) else {
                break;
            };
            if item.0 <= self.items[least].0 {
                break;
            }
            self.set(at, self.items[least]);
            at = least;
        }
        self.set(at, item);
    }

    fn set(&mut self, at: usize, item: (Key, u32)) {
        self.items[at] = item;
        self.place[item.1 as usize] = at as u32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::{Rng, Seed};
    use std::collections::BTreeMap;

    /// Requirement: the urgent first, then the lower order, then the earlier,
    /// whatever the numbers.
    #[test]
    fn keys_go_by_urgency_then_order_then_arrival() {
        let orders = [0, 1, 2, u64::MAX / 2, u64::MAX / 2 + 1, u64::MAX];
        let mut all = Vec::new();
        for urgent in [true, false] {
            for order in orders {
                for arrival in [0, 1, (1 << 63) - 1] {
                    all.push(Key::new(urgent, order, arrival));
                    assert_eq!(all[all.len() - 1].is_urgent(), urgent);
                }
            }
        }
        assert!(all.is_sorted_by(|a, b| a < b));
    }

    /// Requirement: whatever goes in, out and from a key to another, the first
    /// is the least.
    #[test]
    fn the_first_is_the_least() {
        const SLOTS: u32 = 50;
        for seed in 0..if cfg!(miri) { 3 } else { 200 } {
            let _seed = Seed(seed);
            let mut rng = Rng::new(seed);
            let mut heap = Heap::new(SLOTS as usize);
            let mut model = BTreeMap::new();
            let mut key_of = [None; SLOTS as usize];
            for arrival in 0..500 {
                let slot = rng.below(SLOTS.into()) as u32;
                let key = Key::new(rng.one_in(4), rng.below(8), arrival);
                let old = &mut key_of[slot as usize];
                assert_eq!(heap.key(slot), *old);
                match *old {
                    Some(was) if rng.one_in(2) => {
                        heap.change(slot, key);
                        model.remove(&was);
                        model.insert(key, slot);
                        *old = Some(key);
                    }
                    Some(was) => {
                        assert!(heap.take(slot) && !heap.take(slot));
                        model.remove(&was);
                        *old = None;
                    }
                    None => {
                        heap.put(slot, key);
                        model.insert(key, slot);
                        *old = Some(key);
                    }
                }
                assert_eq!(heap.len(), model.len());
                assert_eq!(heap.first(), model.iter().next().map(|(k, s)| (*k, *s)));
            }
        }
    }
}
