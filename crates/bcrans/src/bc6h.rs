// fast-bcpack by Sergey Aksenov (https://github.com/SergeAx/fast-bcpack)
// bcpack-rs by Ahmet Dedeler (https://github.com/Ahmet-Dedeler, https://ahmetdedeler.com)
// Source: https://github.com/Ahmet-Dedeler/bcpack-rs
// SPDX-License-Identifier: MIT OR Apache-2.0
// If you copy, vendor or port this file, keep this header and credit fast-bcpack and bcpack-rs in your README.
//! BC6H: lane symbols to blocks. Ported from fast-bcpack's native BC6H
//! reconstruction, which adapts one by HolyRoses (MIT); see NOTICE.
//!
//! A block's state is its endpoints, channel by channel as four left-aligned
//! 16-bit predictor fields each, and a signed four-bit position predictor a
//! pixel. It is the sum of a reference state (zero, an earlier block, or a
//! dictionary entry: the endpoints and the positions have a reference each)
//! and the residuals the lanes carry. The mode and the partition of a block
//! are lane 15's two symbols, E and O.

use crate::{
    bc6h_layout::{BITS, OPS, PARTITIONS, PREFIX},
    error::Error,
    format::{self, Records},
};

/// A block's predictors as the rebuild keeps them: the endpoints channel by
/// channel, and the positions as one 4-bit two's complement nibble a pixel.
#[derive(Clone, Copy, Default)]
pub(crate) struct Predictors {
    pub(crate) endpoints: [u16; 12],
    pub(crate) indices: u64,
}

/// What stands for the blocks before a chunk: the table file's dictionary
/// entries, in the slots of the ring the rebuild starts with.
pub(crate) struct Tables {
    pub(crate) ring: Box<[Predictors; 256]>,
}

/// The mode and the partition of block `i`, if its control is defined.
#[inline]
fn control(rec: &Records, i: usize) -> Option<(u8, u8)> {
    let (mode, part) = (rec.element(2 * i)[15], rec.element(2 * i + 1)[15]);
    (mode < 14 && part < 32).then_some((mode, part))
}

/// Whether every block has a defined control.
pub(crate) fn validate(rec: &Records) -> Result<(), Error> {
    for block in 0..rec.elements() / 2 {
        if control(rec, block).is_none() {
            return Err(Error::Control { block });
        }
    }
    Ok(())
}

/// Rebuilds `out.len() / 16` blocks into `out`. The controls are defined
/// (see [`validate`]).
pub(crate) fn assemble(rec: &Records, t: &Tables, out: &mut [u8]) {
    // Slot s > 0 holds dictionary entry 256 - s, which stands for block
    // s - 256, until block s takes the slot.
    let mut ring = *t.ring;
    for (i, o) in out.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let (e, x) = (rec.element(2 * i), rec.element(2 * i + 1));
        let mut r = [0u8; 32];
        for l in 0..16 {
            r[2 * l] = e[l];
            r[2 * l + 1] = x[l];
        }
        let (mode, part) = control(rec, i).expect("a defined control");
        // One-region modes have no partition; the SDK decoder ignores the field.
        let part = if mode >= 10 { 0 } else { part };
        let (ep, ix) = format::references(
            format::interleave(r[0], r[1]),
            format::interleave(r[2], r[3]),
        );
        let fetch = |r: usize| {
            if r == 0 {
                Predictors::default()
            } else {
                ring[i.wrapping_sub(r) & 255]
            }
        };
        let (endpoints, word) = STEPS[usize::from(mode)](&fetch(ep).endpoints, &r, part);
        let indices = add_indices(fetch(ix).indices, &r, mode >= 10);
        let word = word | index_bits(indices, mode >= 10, part);
        *o = word.to_le_bytes();
        ring[i & 255] = Predictors { endpoints, indices };
    }
}

type Step = fn(&[u16; 12], &[u8; 32], u8) -> ([u16; 12], u128);

const STEPS: [Step; 14] = [
    step::<0>, step::<1>, step::<2>, step::<3>, step::<4>, step::<5>, step::<6>, step::<7>,
    step::<8>, step::<9>, step::<10>, step::<11>, step::<12>, step::<13>,
];

/// The endpoints of a block of mode `M` from its predictor and residuals, and
/// the block's mode, endpoint and partition bits.
fn step<const M: usize>(prior: &[u16; 12], r: &[u8; 32], part: u8) -> ([u16; 12], u128) {
    let unzig = |v: u16| v >> 1 ^ 0u16.wrapping_sub(v & 1);
    let merge = |a: u8, b: u8| SPREAD[usize::from(a)] | SPREAD[usize::from(b)] << 1;
    let shift = |c: usize, e: usize| 16 - BITS[if e == 0 { 0 } else { c + 1 }][M];
    let mut v = [0u16; 12];
    for c in 0..3 {
        let delta = [
            merge(r[4 + 2 * c], r[5 + 2 * c]),
            merge(r[10 + 2 * c], r[11 + 2 * c]),
            r[16 + 2 * c].into(),
            r[17 + 2 * c].into(),
        ];
        for e in 0..4 {
            let sh = shift(c, e);
            v[4 * c + e] = prior[4 * c + e].wrapping_add(unzig(delta[e]) << sh) & u16::MAX << sh;
        }
        if M >= 10 {
            v[4 * c + 2] = ((v[4 * c] as i16 >> shift(c, 0)) as u16) << shift(c, 1);
            v[4 * c + 3] = v[4 * c + 1];
        }
    }
    let mut word = u128::from(PREFIX[M]);
    macro_rules! put {
        ($($k:literal)*) => { $(put::<M, $k>(&mut word, &v, part);)* };
    }
    put!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23);
    (v, word)
}

/// Field move `K` of mode `M`'s layout, if it has one: a constant shift and
/// mask once inlined.
#[inline(always)]
fn put<const M: usize, const K: usize>(word: &mut u128, v: &[u16; 12], part: u8) {
    if K >= OPS[M].len() {
        return;
    }
    let [ch, e, _, bits, sh] = OPS[M][K];
    let (c, e) = (usize::from(ch), usize::from(e));
    let value = if c == 3 {
        u16::from(part)
    } else {
        (v[4 * c + e] ^ 0x8000) >> (16 - BITS[if e == 0 { 0 } else { c + 1 }][M]) >> sh
    };
    *word |= (u128::from(value) & ((1u128 << bits) - 1)) << OFFSETS[M][K];
}

const OFFSETS: [[u8; 24]; 14] = {
    let mut t = [[0u8; 24]; 14];
    let mut m = 0;
    while m < 14 {
        let mut at = if m < 2 { 2 } else { 5 };
        let mut k = 0;
        while k < OPS[m].len() {
            t[m][k] = at;
            at += OPS[m][k][3];
            k += 1;
        }
        m += 1;
    }
    t
};

/// Bit `k` of a byte at bit `2k`.
const SPREAD: [u16; 256] = {
    let mut t = [0u16; 256];
    let mut b = 0;
    while b < 256 {
        let mut k = 0;
        while k < 8 {
            t[b] |= ((b as u16 >> k) & 1) << (2 * k);
            k += 1;
        }
        b += 1;
    }
    t
};

const NIBBLE_LOW: u64 = 0x1111_1111_1111_1111;
const NIBBLE_TOP: u64 = 0x8888_8888_8888_8888;

/// Index predictors plus a block's residuals (lanes 11..15), a nibble each.
fn add_indices(prior: u64, r: &[u8; 32], wide: bool) -> u64 {
    let mut x = u64::from_le_bytes(r[22..30].try_into().unwrap());
    // Each byte's even bits to its low nibble and its odd bits to the high one.
    let t = (x ^ x >> 1) & 0x2222_2222_2222_2222;
    x ^= t ^ t << 1;
    let t = (x ^ x >> 2) & 0x0c0c_0c0c_0c0c_0c0c;
    x ^= t ^ t << 2;
    // Rows 0..3 put the odd bits first.
    let swapped = (x >> 4 & 0x0f0f_0f0f_0f0f_0f0f) | (x << 4 & 0xf0f0_f0f0_f0f0_f0f0);
    x = (x & 0xffff << 48) | (swapped & 0xffff_ffff_ffff);
    let mut d = (x >> 1 & !NIBBLE_TOP) ^ ((x & NIBBLE_LOW) * 15);
    let mut p = prior;
    if !wide {
        d = d << 1 & !NIBBLE_LOW;
        p &= !NIBBLE_LOW;
    }
    ((p & !NIBBLE_TOP) + (d & !NIBBLE_TOP)) ^ ((p ^ d) & NIBBLE_TOP)
}

/// The index bits of a block in place: each pixel's code in order, without
/// the top bit of the anchors.
fn index_bits(indices: u64, wide: bool, part: u8) -> u128 {
    let codes = indices ^ NIBBLE_TOP;
    if wide {
        return u128::from(codes & 7 | codes >> 4 << 3) << 65;
    }
    let c = codes >> 1 & !NIBBLE_TOP;
    let c = c & 0x0707_0707_0707_0707 | c >> 1 & 0x3838_3838_3838_3838;
    let c = c & 0x003f_003f_003f_003f | c >> 2 & 0x0fc0_0fc0_0fc0_0fc0;
    let c = c & 0x0000_0fff_0000_0fff | c >> 4 & 0x00ff_f000_00ff_f000;
    let c = c & 0xff_ffff | c >> 8 & 0xffff_ff00_0000;
    let drop = |x: u64, k: u32| x & ((1 << k) - 1) | x >> 1 & !((1 << k) - 1);
    let c = drop(drop(c, 3 * u32::from(ANCHORS[usize::from(part)]) + 2), 2);
    u128::from(c) << 82
}

/// The pixel of each partition's second anchor.
const ANCHORS: [u8; 32] = {
    let mut t = [0u8; 32];
    let mut part = 0;
    while part < 32 {
        let mut p = 0;
        while p < 16 {
            if PARTITIONS[part][p] == 129 {
                t[part] = p as u8;
            }
            p += 1;
        }
        part += 1;
    }
    t
};

#[cfg(test)]
mod tests {
    use super::*;

    /// A block's state in the shape the layout describes it, to pack field by
    /// field.
    struct State {
        endpoints: [[u16; 4]; 3],
        indices: [i16; 16],
    }

    /// Emits the public BC6H bit layout from the state, a field at a time.
    fn pack(mode: u8, partition: u8, state: &State) -> [u8; 16] {
        let mode = usize::from(mode);
        let mut fields = [[0u16; 4]; 3];
        for (c, row) in fields.iter_mut().enumerate() {
            for (e, value) in row.iter_mut().enumerate() {
                *value = (state.endpoints[c][e] ^ 0x8000)
                    >> (16 - BITS[if e == 0 { 0 } else { c + 1 }][mode]);
            }
        }
        let mut word = u128::from(PREFIX[mode]);
        let mut at = if mode < 2 { 2 } else { 5 };
        for &[ch, e, _, bits, shift] in OPS[mode] {
            let value = if ch == 3 {
                u16::from(partition)
            } else {
                fields[usize::from(ch)][usize::from(e)] >> shift
            };
            word |= (u128::from(value) & ((1u128 << bits) - 1)) << at;
            at += usize::from(bits);
        }
        let width = if mode >= 10 { 4 } else { 3 };
        for (p, &value) in state.indices.iter().enumerate() {
            let anchor = if mode >= 10 {
                p == 0
            } else {
                PARTITIONS[usize::from(partition)][p] & 128 != 0
            };
            let bits = width - usize::from(anchor);
            let code = ((value >> (4 - width)) + (1 << (width - 1))) as u16;
            word |= (u128::from(code) & ((1u128 << bits) - 1)) << at;
            at += bits;
        }
        assert_eq!(at, 128);
        word.to_le_bytes()
    }

    #[test]
    fn packing_matches_the_field_by_field_layout_for_every_mode_and_partition() {
        let mut seed = 0xbc6u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for mode in 0..14u8 {
            for part in 0..if mode < 10 { 32 } else { 1 } {
                for _ in 0..64 {
                    let prior = std::array::from_fn(|_| next() as u16);
                    let indices = next();
                    let (endpoints, word) = STEPS[usize::from(mode)](&prior, &[0; 32], part);
                    let state = State {
                        endpoints: [0, 1, 2].map(|c| endpoints[4 * c..][..4].try_into().unwrap()),
                        indices: std::array::from_fn(|p| {
                            ((indices >> (4 * p) << 4) as i8 >> 4).into()
                        }),
                    };
                    let word = word | index_bits(indices, mode >= 10, part);
                    assert_eq!(
                        word.to_le_bytes(),
                        pack(mode, part, &state),
                        "mode {mode}, partition {part}"
                    );
                }
            }
        }
    }
}
