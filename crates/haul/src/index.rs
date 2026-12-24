//! The slots in the order of their place on the disk, each with the ones next
//! to it: a treap, whose nodes are also a list.
//!
//! A slot goes in by going down the tree, and out by its links alone. The
//! weights that keep the tree low are of the slots, made once from their
//! numbers, so the same calls make the same tree.

#![forbid(unsafe_code)]

pub(crate) const NONE: u32 = u32::MAX;

#[derive(Debug, Clone, Copy)]
struct Node {
    place: u64,
    /// Not less than those of the nodes below.
    weight: u32,
    up: u32,
    /// Before this one and after it.
    down: [u32; 2],
    /// Those next to it in the order: before and after.
    next_to: [u32; 2],
}

const BEFORE: usize = 0;
const AFTER: usize = 1;

/// A link to a node: from one, on a side of it, or from outside.
#[derive(Clone, Copy)]
struct Hook(u32, usize);

#[derive(Debug)]
pub(crate) struct Index {
    nodes: Vec<Node>,
    root: u32,
}

impl Index {
    /// For the slots from 0 to `slots`: nothing is allocated after.
    pub(crate) fn new(slots: usize) -> Self {
        let node = |slot| Node {
            place: 0,
            weight: mixed(slot),
            up: NONE,
            down: [NONE; 2],
            next_to: [NONE; 2],
        };
        Self {
            nodes: (0..slots as u32).map(node).collect(),
            root: NONE,
        }
    }

    /// The slot before this one, or [`NONE`].
    pub(crate) fn before(&self, slot: u32) -> u32 {
        self.nodes[slot as usize].next_to[BEFORE]
    }

    /// The slot after this one, or [`NONE`].
    pub(crate) fn after(&self, slot: u32) -> u32 {
        self.nodes[slot as usize].next_to[AFTER]
    }

    /// Puts a slot that is not in, after those of the same place.
    pub(crate) fn put(&mut self, slot: u32, place: u64) {
        let weight = self.nodes[slot as usize].weight;
        let mut next_to = [NONE; 2];
        // Down to the first node that is lighter: the slot takes its place.
        let mut hook = Hook(NONE, BEFORE);
        let mut at = self.root;
        while at != NONE {
            let node = &self.nodes[at as usize];
            if node.weight < weight {
                break;
            }
            let side = usize::from(node.place <= place);
            // What it goes after is before it, and the other way round.
            next_to[1 - side] = at;
            hook = Hook(at, side);
            at = node.down[side];
        }
        self.hang(hook, slot);
        // What was there is split in two, one on each side of the slot.
        let mut hooks = [Hook(slot, BEFORE), Hook(slot, AFTER)];
        while at != NONE {
            let node = &self.nodes[at as usize];
            let side = usize::from(node.place <= place);
            let below = node.down[side];
            next_to[1 - side] = at;
            self.hang(hooks[1 - side], at);
            hooks[1 - side] = Hook(at, side);
            at = below;
        }
        self.hang(hooks[BEFORE], NONE);
        self.hang(hooks[AFTER], NONE);
        let node = &mut self.nodes[slot as usize];
        node.place = place;
        node.next_to = next_to;
        self.join(next_to[BEFORE], slot);
        self.join(slot, next_to[AFTER]);
    }

    /// Takes out a slot that is in.
    pub(crate) fn take(&mut self, slot: u32) {
        let node = self.nodes[slot as usize];
        let mut hook = match node.up {
            NONE => Hook(NONE, BEFORE),
            up => Hook(up, usize::from(self.nodes[up as usize].down[AFTER] == slot)),
        };
        // The two below it become one, the heavier always above.
        let [mut low, mut high] = node.down;
        while low != NONE && high != NONE {
            if self.nodes[low as usize].weight >= self.nodes[high as usize].weight {
                self.hang(hook, low);
                hook = Hook(low, AFTER);
                low = self.nodes[low as usize].down[AFTER];
            } else {
                self.hang(hook, high);
                hook = Hook(high, BEFORE);
                high = self.nodes[high as usize].down[BEFORE];
            }
        }
        self.hang(hook, if low == NONE { high } else { low });
        self.join(node.next_to[BEFORE], node.next_to[AFTER]);
    }

    fn hang(&mut self, Hook(up, side): Hook, node: u32) {
        match up {
            NONE => self.root = node,
            _ => self.nodes[up as usize].down[side] = node,
        }
        if node != NONE {
            self.nodes[node as usize].up = up;
        }
    }

    fn join(&mut self, before: u32, after: u32) {
        if before != NONE {
            self.nodes[before as usize].next_to[AFTER] = after;
        }
        if after != NONE {
            self.nodes[after as usize].next_to[BEFORE] = before;
        }
    }
}

/// The finalizer of MurmurHash3.
const fn mixed(slot: u32) -> u32 {
    let mut h = slot.wrapping_add(0x9e37_79b9);
    h = (h ^ (h >> 16)).wrapping_mul(0x85eb_ca6b);
    h = (h ^ (h >> 13)).wrapping_mul(0xc2b2_ae35);
    h ^ (h >> 16)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::{Rng, Seed};

    /// What is in, in order by the tree, and how deep it is.
    fn walk(index: &Index, at: u32, up: u32, deep: usize, out: &mut Vec<u32>) -> usize {
        if at == NONE {
            return deep;
        }
        let node = index.nodes[at as usize];
        assert_eq!(node.up, up);
        for below in node.down.into_iter().filter(|n| *n != NONE) {
            assert!(index.nodes[below as usize].weight <= node.weight);
        }
        let before = walk(index, node.down[BEFORE], at, deep + 1, out);
        out.push(at);
        before.max(walk(index, node.down[AFTER], at, deep + 1, out))
    }

    /// Requirement: the slots are in the order of their places, those of one
    /// place in the order they came, and each knows the two next to it.
    #[test]
    fn each_slot_knows_the_ones_next_to_it() {
        const SLOTS: u32 = 60;
        let (seeds, steps) = if cfg!(miri) { (1, 200) } else { (200, 300) };
        for seed in 0..seeds {
            let _seed = Seed(seed);
            let mut rng = Rng::new(seed);
            let mut index = Index::new(SLOTS as usize);
            let mut model: Vec<(u64, u32)> = Vec::new();
            for _ in 0..steps {
                let slot = rng.below(SLOTS.into()) as u32;
                if let Some(at) = model.iter().position(|(_, s)| *s == slot) {
                    model.remove(at);
                    index.take(slot);
                } else {
                    let place = rng.below(20);
                    let at = model.partition_point(|(p, _)| *p <= place);
                    model.insert(at, (place, slot));
                    index.put(slot, place);
                }
                let mut by_tree = Vec::new();
                walk(&index, index.root, NONE, 0, &mut by_tree);
                let slots: Vec<u32> = model.iter().map(|(_, s)| *s).collect();
                assert_eq!(by_tree, slots);
                for (i, slot) in slots.iter().enumerate() {
                    let before = i.checked_sub(1).map_or(NONE, |i| slots[i]);
                    let after = slots.get(i + 1).copied().unwrap_or(NONE);
                    assert_eq!((index.before(*slot), index.after(*slot)), (before, after));
                }
            }
        }
    }

    /// Requirement: the way down stays short, whatever the order the places
    /// come in.
    #[test]
    #[cfg_attr(miri, ignore = "slow, and there is nothing unsafe")]
    fn the_tree_is_low() {
        const SLOTS: u32 = 10_000;
        let mut rng = Rng::new(1);
        let mut places: [Vec<u64>; 4] = [
            (0..SLOTS.into()).collect(),
            (0..SLOTS.into()).rev().collect(),
            vec![7; SLOTS as usize],
            (0..SLOTS).map(|_| rng.next()).collect(),
        ];
        for places in &mut places {
            let mut index = Index::new(SLOTS as usize);
            for (slot, place) in places.iter().enumerate() {
                index.put(slot as u32, *place);
            }
            let deep = walk(&index, index.root, NONE, 0, &mut Vec::new());
            // Of random trees of this size, one in a million is deeper.
            assert!(deep <= 50, "{deep}");
        }
    }
}
