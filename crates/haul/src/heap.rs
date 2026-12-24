//! Heaps of slots, one for each class of them, the least key first, in which a
//! slot is also changed and taken out from where it is.

#![forbid(unsafe_code)]

/// The place of a slot that is in no heap.
const NOWHERE: u32 = u32::MAX;

/// Heaps there are.
pub(crate) const CLASSES: usize = 4;

/// A place has the class in the bits from here on.
const CLASS: u32 = 30;

/// Slots there can be.
pub(crate) const MOST: usize = (1 << CLASS) - 1;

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

    /// Another rank for who came then.
    pub(crate) const fn ranked(self, urgent: bool, order: u64) -> Self {
        Self::new(urgent, order, self.1 & !(1 << 63))
    }
}

type Item = (Key, u32);

#[derive(Debug)]
pub(crate) struct Heaps {
    items: [Vec<Item>; CLASSES],
    /// Where each slot is: its class, and where in the items of that.
    place: Vec<u32>,
}

/// The class and the place in it.
const fn split(place: u32) -> (usize, usize) {
    ((place >> CLASS) as usize, place as usize & MOST)
}

impl Heaps {
    /// For the slots from 0 to `slots`: nothing is allocated after.
    pub(crate) fn new(slots: usize) -> Self {
        assert!(slots <= MOST);
        Self {
            items: std::array::from_fn(|_| Vec::with_capacity(slots)),
            place: vec![NOWHERE; slots],
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.items.iter().map(Vec::len).sum()
    }

    /// The least key of the classes under one, and whose it is.
    pub(crate) fn first(&self, under: usize) -> Option<Item> {
        let firsts = self.items[..under].iter().filter_map(|items| items.first());
        firsts.min().copied()
    }

    /// The key of a slot, if it is in.
    pub(crate) fn key(&self, slot: u32) -> Option<Key> {
        let place = self.place[slot as usize];
        let (class, at) = split(place);
        (place != NOWHERE).then(|| self.items[class][at].0)
    }

    /// Puts a slot that is not in, in a class.
    pub(crate) fn put(&mut self, slot: u32, class: usize, key: Key) {
        debug_assert_eq!(self.place[slot as usize], NOWHERE);
        let at = self.items[class].len();
        self.items[class].push((key, slot));
        self.rise(class, at, (key, slot));
    }

    /// Another key for a slot that is in.
    pub(crate) fn change(&mut self, slot: u32, key: Key) {
        let (class, at) = split(self.place[slot as usize]);
        self.settle(class, at, (key, slot));
    }

    /// Takes a slot out; false if it is not in.
    pub(crate) fn take(&mut self, slot: u32) -> bool {
        let place = std::mem::replace(&mut self.place[slot as usize], NOWHERE);
        if place == NOWHERE {
            return false;
        }
        let (class, at) = split(place);
        let last = self.items[class].pop().expect("one is in");
        if at < self.items[class].len() {
            self.settle(class, at, last);
        }
        true
    }

    /// Takes out all.
    pub(crate) fn clear(&mut self) {
        self.items.iter_mut().for_each(Vec::clear);
        self.place.fill(NOWHERE);
    }

    /// `item` from `at`, which is free, to where it belongs.
    fn settle(&mut self, class: usize, at: usize, item: Item) {
        if at > 0 && item.0 < self.items[class][(at - 1) / WAYS].0 {
            self.rise(class, at, item);
        } else {
            self.sink(class, at, item);
        }
    }

    fn rise(&mut self, class: usize, mut at: usize, item: Item) {
        while at > 0 {
            let up = (at - 1) / WAYS;
            let above = self.items[class][up];
            if above.0 <= item.0 {
                break;
            }
            self.set(class, at, above);
            at = up;
        }
        self.set(class, at, item);
    }

    fn sink(&mut self, class: usize, mut at: usize, item: Item) {
        loop {
            let items = &self.items[class];
            let from = at * WAYS + 1;
            let to = (from + WAYS).min(items.len());
            let Some(least) = (from..to).min_by_key(|child| items[*child].0) else {
                break;
            };
            let below = items[least];
            if item.0 <= below.0 {
                break;
            }
            self.set(class, at, below);
            at = least;
        }
        self.set(class, at, item);
    }

    fn set(&mut self, class: usize, at: usize, item: Item) {
        self.items[class][at] = item;
        self.place[item.1 as usize] = ((class << CLASS) | at) as u32;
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
                    let other = Key::new(!urgent, !order, arrival);
                    assert_eq!(other.ranked(urgent, order), all[all.len() - 1]);
                    assert_eq!(all[all.len() - 1].is_urgent(), urgent);
                }
            }
        }
        assert!(all.is_sorted_by(|a, b| a < b));
    }

    /// Requirement: whatever goes in, out and from a key to another, the first
    /// is the least, of all and of the classes under any.
    #[test]
    fn the_first_is_the_least() {
        const SLOTS: u32 = 50;
        for seed in 0..if cfg!(miri) { 3 } else { 200 } {
            let _seed = Seed(seed);
            let mut rng = Rng::new(seed);
            let mut heap = Heaps::new(SLOTS as usize);
            let class = |slot: u32| slot as usize % CLASSES;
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
                        heap.put(slot, class(slot), key);
                        model.insert(key, slot);
                        *old = Some(key);
                    }
                }
                assert_eq!(heap.len(), model.len());
                for under in 0..=CLASSES {
                    let mut least = model.iter().filter(|(_, slot)| class(**slot) < under);
                    assert_eq!(heap.first(under), least.next().map(|(k, s)| (*k, *s)));
                }
            }
            heap.clear();
            assert_eq!((heap.len(), heap.first(CLASSES)), (0, None));
            assert!((0..SLOTS).all(|slot| heap.key(slot).is_none()));
        }
    }
}
