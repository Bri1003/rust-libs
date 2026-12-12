// fast-bcpack by Sergey Aksenov (https://github.com/SergeAx/fast-bcpack)
// SPDX-License-Identifier: MIT OR Apache-2.0
// If you copy, vendor or port this file, keep this header and credit fast-bcpack in your README.
//! The vector operations the clock of the lanes is written in. The search of a
//! symbol's segment is adapted from fast-bcpack's AVX2 decoder; see NOTICE.

#![expect(
    clippy::undocumented_unsafe_blocks,
    reason = "every block is sound for the same reason: what the trait asks of the caller"
)]

use std::hint::select_unpredictable;

use super::{Columns, Rows};
use crate::simd::{Bytes, Half, Wide};

/// Registers that hold the lanes of `C` chunks side by side.
///
/// A *set* of lanes is a bit a lane, the lanes of chunk `c` from bit `16 * c`. It
/// is kept so, and not in a vector, because the feeder is a chain of steps on
/// sets from one clock to the next, and those are much faster there.
///
/// # Safety
///
/// Every function may only be called where the CPU has the instructions of the
/// implementation, and so that they inline: from a function that enables them.
pub(super) trait Registers<const C: usize>: Copy {
    /// A `u16` a lane. The halves of the states are kept *biased*: XORed with
    /// what [`Lanes`](super::Lanes)' `bias` says, so that they compare as the registers do.
    type V: Copy;
    /// A condition a lane, as the registers select with.
    type M: Copy;
    /// A symbol a lane.
    type B: Copy;

    const SIDE_BY_SIDE: bool;
    unsafe fn load(a: &Columns<C>) -> Self::V;
    unsafe fn store(a: &mut Columns<C>, v: Self::V);
    unsafe fn splat(v: u16) -> Self::V;
    unsafe fn sub(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn or(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn mul_low(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn mul_high(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn min(a: Self::V, b: Self::V) -> Self::V;

    /// The condition of being in a set.
    unsafe fn spread(set: u32) -> Self::M;
    unsafe fn both(a: Self::M, b: Self::M) -> Self::M;
    /// `a` and not `b`.
    unsafe fn except(a: Self::M, b: Self::M) -> Self::M;
    unsafe fn is_empty(a: Self::M) -> bool;
    unsafe fn bits(a: Self::M) -> u32;
    /// The lanes of `set`, whose condition is `spread`, where `a >= b`, as both.
    unsafe fn at_least(a: Self::V, b: Self::V, set: u32, spread: Self::M) -> (Self::M, u32);
    unsafe fn equal(a: Self::V, b: Self::V) -> Self::M;

    /// `b` in the lanes of `m`, `a` in the others.
    unsafe fn pick(m: Self::M, a: Self::V, b: Self::V) -> Self::V;
    /// `v`, 0 in the lanes of `m`.
    unsafe fn clear(m: Self::M, v: Self::V) -> Self::V;
    /// `v`, one more where `a >= b`.
    unsafe fn more_if_at_least(v: Self::V, a: Self::V, b: Self::V) -> Self::V;
    /// `v`, one less in the lanes of `m`.
    unsafe fn less(v: Self::V, m: Self::M) -> Self::V;

    /// Biases a half of the states, or takes the bias away.
    unsafe fn bias(v: Self::V) -> Self::V;
    /// The lanes of `set`, whose condition is `spread`, whose state is under the
    /// floor; `xh` is its biased high half.
    unsafe fn under(xh: Self::V, set: u32, spread: Self::M) -> Under<Self::M>;
    /// The states, biased, after the lanes of `under` took the byte of `ib`.
    unsafe fn take(under: &Under<Self::M>, x: [Self::V; 2], ib: Self::V) -> Taken<Self::V>;
    /// The rows of the segment of each biased slot: base, frequency and
    /// reciprocal. The base is biased too.
    unsafe fn search(slot: Self::V, rows: &Rows<C>) -> [Self::V; 3];
    /// The biased halves of `high << 16 | low` and `rest` more.
    unsafe fn sum(high: Self::V, low: Self::V, rest: Self::V) -> [Self::V; 2];

    /// Serves the first eight lanes of each chunk in `asks` the next bytes of
    /// its stream, in their order, and moves the stream past them: the bytes,
    /// as the top byte of their lane and 0 in the others, and the lanes served.
    /// Reads 8 bytes of each stream.
    unsafe fn serve(streams: &mut [*const u8; C], asks: u32) -> (Self::V, u32);

    unsafe fn load_bytes(records: [*mut [u8; 16]; C]) -> Self::B;
    unsafe fn store_bytes(records: [*mut [u8; 16]; C], b: Self::B);
    /// The low bytes of `v` in the lanes of `m`, `b` in the others.
    unsafe fn fill_bytes(m: Self::M, b: Self::B, v: Self::V) -> Self::B;
    /// The full slots, without those of `valid` in the chunks that have every
    /// one full, whose records move on.
    unsafe fn release(records: &mut [*mut [u8; 16]; C], slots: u32, valid: u32) -> u32;
}

/// The lanes whose state is under the floor, among those of a set.
#[derive(Clone, Copy)]
pub(super) struct Under<M> {
    pub(super) among: M,
    pub(super) set: u32,
    /// Those and maybe others, as soon as it is known.
    pub(super) any: M,
}

/// The states after a byte was taken.
#[derive(Clone, Copy)]
pub(super) struct Taken<V> {
    /// The high halves, without bias.
    pub(super) high: V,
    /// The low halves.
    pub(super) low: V,
    /// The same, in the lanes that can make a symbol.
    pub(super) slot: V,
}

/// The lanes of one chunk in the registers of `W`, a set as a mask.
#[derive(Clone, Copy)]
pub(super) struct Masks<W>(std::marker::PhantomData<W>);

/// For every set of eight lanes, where in a window each finds its byte, as the
/// top byte of the lane, if the window is the next bytes of the stream in their
/// order. The other lanes have a value that stays above all of those.
static PLACES: [[u8; 16]; 256] = {
    let mut table = [[NOWHERE; 16]; 256];
    let mut set = 0;
    while set < 256 {
        let (mut lane, mut next) = (0, 0);
        while lane < 8 {
            if set >> lane & 1 != 0 {
                table[set][2 * lane + 1] = next;
                next += 1;
            }
            lane += 1;
        }
        set += 1;
    }
    table
};
const NOWHERE: u8 = 0x70;

/// For every set of the second eight lanes, its lanes that are among the first
/// eight that ask, by how many of the first eight lanes do.
static FIRST: [[u8; 16]; 256] = {
    let mut table = [[0; 16]; 256];
    let mut set = 0;
    while set < 256 {
        let (mut rest, mut kept, mut before) = (set, 0, 9);
        while before > 0 {
            before -= 1;
            table[set][before] = kept as u8;
            kept |= rest & rest.wrapping_neg();
            rest &= rest.wrapping_sub(1);
        }
        set += 1;
    }
    table
};

/// What is added to the places of the first eight lanes and of the others, by
/// how many of the first ask. The top bit, with which a shuffle gives 0, is then
/// set in the places from the eighth byte on, and in the lanes that did not ask;
/// and the low bits of the others are the bytes 8 to 15 of a window.
static AFTER: [Bytes; 9] = {
    let mut table = [Bytes([0; 32]); 9];
    let mut asks = 0;
    while asks < 9 {
        let mut k = 0;
        while k < 32 {
            table[asks].0[k] = if k < 16 { 120 } else { 120 + asks as u8 };
            k += 1;
        }
        asks += 1;
    }
    table
};

impl<W: Wide> Registers<1> for Masks<W> {
    type V = W;
    type M = W;
    /// As halves.
    type B = W;
    const SIDE_BY_SIDE: bool = false;

    #[inline(always)]
    unsafe fn load(a: &Columns<1>) -> W {
        unsafe { W::load(a.as_ptr().cast()) }
    }
    #[inline(always)]
    unsafe fn store(a: &mut Columns<1>, v: W) {
        unsafe { v.store(a.as_mut_ptr().cast()) }
    }
    #[inline(always)]
    unsafe fn splat(v: u16) -> W {
        unsafe { W::splat_halves(v) }
    }
    #[inline(always)]
    unsafe fn sub(a: W, b: W) -> W {
        unsafe { a.sub_halves(b) }
    }
    #[inline(always)]
    unsafe fn or(a: W, b: W) -> W {
        unsafe { a.or(b) }
    }
    #[inline(always)]
    unsafe fn mul_low(a: W, b: W) -> W {
        unsafe { a.mul_low(b) }
    }
    #[inline(always)]
    unsafe fn mul_high(a: W, b: W) -> W {
        unsafe { a.mul_high(b) }
    }
    #[inline(always)]
    unsafe fn min(a: W, b: W) -> W {
        unsafe { a.min(b) }
    }

    #[inline(always)]
    unsafe fn spread(set: u32) -> W {
        static BITS: Columns<1> = {
            let mut b = [0; 16];
            let mut k = 0;
            while k < 16 {
                b[k] = 1 << k;
                k += 1;
            }
            [b]
        };
        unsafe {
            let bits = Self::load(&BITS);
            W::splat_halves(set as u16).and(bits).equal(bits)
        }
    }
    #[inline(always)]
    unsafe fn bits(a: W) -> u32 {
        unsafe { a.low().set(a.high()) }
    }
    #[inline(always)]
    unsafe fn is_empty(a: W) -> bool {
        unsafe { a.is_zero() }
    }
    #[inline(always)]
    unsafe fn both(a: W, b: W) -> W {
        unsafe { a.and(b) }
    }
    #[inline(always)]
    unsafe fn except(a: W, b: W) -> W {
        unsafe { a.except(b) }
    }
    #[inline(always)]
    unsafe fn at_least(a: W, b: W, set: u32, spread: W) -> (W, u32) {
        unsafe {
            let m = a.at_least(b);
            (m.and(spread), Self::bits(m) & set)
        }
    }
    #[inline(always)]
    unsafe fn equal(a: W, b: W) -> W {
        unsafe { a.equal(b) }
    }
    #[inline(always)]
    unsafe fn pick(m: W, a: W, b: W) -> W {
        unsafe { m.pick(a, b) }
    }
    #[inline(always)]
    unsafe fn clear(m: W, v: W) -> W {
        unsafe { v.except(m) }
    }
    #[inline(always)]
    unsafe fn more_if_at_least(v: W, a: W, b: W) -> W {
        unsafe { v.sub_halves(a.at_least(b)) }
    }
    #[inline(always)]
    unsafe fn less(v: W, m: W) -> W {
        unsafe { v.add_halves(m) }
    }
    #[inline(always)]
    unsafe fn bias(v: W) -> W {
        unsafe { v.xor(W::splat_halves(super::BIAS)) }
    }
    #[inline(always)]
    unsafe fn under(xh: W, set: u32, spread: W) -> Under<W> {
        unsafe {
            let any = W::splat_halves(0x100 ^ super::BIAS).greater(xh);
            Under {
                among: any.and(spread),
                set: Self::bits(any) & set,
                any,
            }
        }
    }
    /// A lane under the floor that does not read makes no symbol either: its slot
    /// is free to be wrong, and does not wait for what tells those apart.
    #[inline(always)]
    unsafe fn take(under: &Under<W>, [xh, xl]: [W; 2], ib: W) -> Taken<W> {
        unsafe {
            let moved = Self::bias(xl.shift_left_halves::<8>()).or(ib.shift_right_halves::<8>());
            let over = Self::bias(xl).shift_right_halves::<8>();
            let high = xh.shift_left_halves::<8>().or(over);
            Taken {
                high: under.among.pick(Self::bias(xh), high),
                low: under.among.pick(xl, moved),
                slot: under.any.pick(xl, moved),
            }
        }
    }

    /// Three passes side by side, over three segments each, that keep the row of
    /// the last one the slot is past; and then the same over the three.
    #[inline(always)]
    unsafe fn search(slot: W, rows: &Rows<1>) -> [W; 3] {
        unsafe {
            let mut found = [[slot; 3]; 3];
            for (third, found) in found.iter_mut().enumerate() {
                let first = 3 * third;
                *found = [
                    Self::load(&rows.base[first]),
                    Self::load(&rows.freq[first]),
                    Self::load(&rows.magic[first]),
                ];
                for k in first + 1..first + 3 {
                    let past = slot.greater(Self::load(&rows.past[k - 1]));
                    found[0] = past.pick(found[0], Self::load(&rows.base[k]));
                    found[1] = past.pick(found[1], Self::load(&rows.freq[k]));
                    found[2] = past.pick(found[2], Self::load(&rows.magic[k]));
                }
            }
            let [mut a, b, c] = found;
            let (second, third) = (
                slot.greater(Self::load(&rows.past[2])),
                slot.greater(Self::load(&rows.past[5])),
            );
            for (row, a) in a.iter_mut().enumerate() {
                *a = second.pick(*a, third.pick(b[row], c[row]));
            }
            a
        }
    }
    #[inline(always)]
    unsafe fn sum(high: W, low: W, rest: W) -> [W; 2] {
        unsafe {
            let low = Self::bias(low);
            let sum = low.add_halves(rest);
            [Self::bias(high).sub_halves(low.greater(sum)), sum]
        }
    }

    #[inline(always)]
    unsafe fn serve([stream]: &mut [*const u8; 1], asks: u32) -> (W, u32) {
        unsafe {
            let (first, second) = ((asks & 0xFF) as usize, (asks >> 8 & 0xFF) as usize);
            let before = first.count_ones() as usize;
            let served = first as u32 | u32::from(FIRST[second][before]) << 8;
            let places = W::of_pair(&PLACES[first], &PLACES[second]);
            let places = places.add_bytes(W::of(&AFTER[before]));
            let next = stream.cast::<[u8; 8]>().read();
            *stream = stream.add(served.count_ones() as usize);
            (W::splat_word(next).shuffle_wrapping(places), served)
        }
    }

    #[inline(always)]
    unsafe fn load_bytes([record]: [*mut [u8; 16]; 1]) -> W {
        static WIDEN: Bytes = Bytes::each(
            [0, -1, 1, -1, 2, -1, 3, -1, 4, -1, 5, -1, 6, -1, 7, -1],
            [8, -1, 9, -1, 10, -1, 11, -1, 12, -1, 13, -1, 14, -1, 15, -1],
        );
        unsafe { W::splat_16(&*record).shuffle(W::of(&WIDEN)) }
    }
    #[inline(always)]
    unsafe fn store_bytes([record]: [*mut [u8; 16]; 1], b: W) {
        unsafe { b.low().narrow(b.high()).store(record.cast()) }
    }
    #[inline(always)]
    unsafe fn fill_bytes(m: W, b: W, v: W) -> W {
        unsafe { m.pick(b, v) }
    }
    #[inline(always)]
    unsafe fn release([record]: &mut [*mut [u8; 16]; 1], slots: u32, valid: u32) -> u32 {
        unsafe { release(record, slots, valid) }
    }
}

/// [`Registers::release`] for one chunk: the lanes over its sixteen count as full.
#[inline(always)]
pub(super) unsafe fn release(record: &mut *mut [u8; 16], slots: u32, valid: u32) -> u32 {
    let full = slots == !0;
    // SAFETY: the records have room, by the caller.
    *record = unsafe { record.add(usize::from(full)) };
    select_unpredictable(full, !valid, slots)
}
