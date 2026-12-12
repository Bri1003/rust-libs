//! The indices of the pixels, which BC6H and BC7 carry the same way.
//!
//! A symbol holds two pixels: its even bits and its odd bits are two zigzag
//! residuals. Of the two symbols of a row, E covers columns 0-1 and O columns 2-3;
//! the odd-bit residual is the left pixel in rows 0-2 and the right pixel in row
//! 3. An index of `b` bits is the reference's, cut to as many, plus the residual,
//! modulo `2^b`. A state holds each in a byte, aligned to the top, in the order
//! of [`index_byte`]. The anchor indices are written without their top bit.

use crate::{
    format,
    simd::{Bytes, Wide},
};

/// The byte of a state that holds an index: those that take the odd bits of
/// their symbol first, then those that take the even ones, in the order of the
/// symbols.
pub(super) const fn index_byte(set: usize, pixel: usize) -> usize {
    let left = pixel.is_multiple_of(2);
    let odd = left != (pixel / 4 == 3);
    32 + 16 * set + pixel / 2 + if odd { 0 } else { 8 }
}

/// The lane, from 16 for an O symbol, of symbol `k` of an index set: two a row.
pub(super) const fn index_symbol(set: usize, k: usize) -> u8 {
    const LANES: [[u8; 4]; 2] = [[11, 12, 13, 14], [6, 7, 8, 10]];
    LANES[set][k / 2] + 16 * (k % 2) as u8
}

/// The residual in the odd or in the even bits of a symbol, for an index of
/// `bits` bits, aligned to the top.
pub(super) fn index_residual(symbol: u8, odd: bool, bits: u32) -> u8 {
    let code = (0..4).fold(0, |acc, k| {
        acc | (symbol >> (2 * k + u32::from(odd)) & 1) << k
    });
    if bits == 0 {
        0
    } else {
        (format::unzigzag(code) << (8 - bits)) as u8
    }
}

/// The shifts that put a word at bit `at` of the block: in the low half, and
/// up and down in the high one. One of 64 leaves nothing.
pub(super) fn place(at: u32) -> [u64; 3] {
    let at = i64::from(at);
    [at, at - 64, 64 - at].map(|by| {
        if by >= 0 {
            by.cast_unsigned().min(64)
        } else {
            64
        }
    })
}

pub(super) const fn ones(n: u32) -> u64 {
    if n < 64 { (1 << n) - 1 } else { !0 }
}

/// Which bytes of a record [`symbols`] takes, as a shuffle of E and one
/// of O.
#[derive(Clone, Copy)]
pub(super) struct Symbols {
    e: Bytes,
    o: Bytes,
}

impl Symbols {
    /// Each byte is a lane, of E under 16 and of O from 16, or 0 for `None`.
    pub(super) const fn new(at: [Option<u8>; 32]) -> Symbols {
        let (mut e, mut o) = ([0x80; 32], [0x80; 32]);
        let mut k = 0;
        while k < 32 {
            match at[k] {
                Some(l) if l < 16 => e[k] = l,
                Some(l) => o[k] = l - 16,
                None => {}
            }
            k += 1;
        }
        Symbols {
            e: Bytes(e),
            o: Bytes(o),
        }
    }
}

/// The bytes `at` of a record, E's 16 and then O's.
///
/// # Safety
///
/// The CPU has the instructions of `W`.
#[inline(always)]
pub(super) unsafe fn symbols<W: Wide>([e, o]: &[[u8; 16]; 2], at: &Symbols) -> W {
    // SAFETY: the caller's.
    unsafe {
        let e = W::splat_16(e).shuffle(W::of(&at.e));
        e.or(W::splat_16(o).shuffle(W::of(&at.o)))
    }
}

/// How a kind of blocks has its indices: two sets of 16, side by side in a
/// vector.
#[derive(Clone)]
pub(super) struct Indices {
    /// The residuals of the high and of the low four bits of a symbol, and the
    /// bits that count of the reference.
    residual_high: Bytes,
    residual_low: Bytes,
    keep: Bytes,
    /// Their packing: the shift down from the top, what joins two bytes and then
    /// two pairs of 16 bits, the shift that joins 32, the bits there are then, and
    /// the shift that joins 64.
    down: Bytes,
    join_8: Bytes,
    join_16: Bytes,
    down_32: Bytes,
    bits: Bytes,
    join_64: Bytes,
    /// Where each set goes: the shift for the low half of the block, and up and
    /// down for the high half.
    low: Bytes,
    high: Bytes,
    over: Bytes,
}

/// What drops the top bits of the anchors from packed indices: the indices
/// without them, and the bits below each, the last first, as they are when its
/// turn comes.
#[derive(Clone)]
pub(super) struct Anchors {
    others: Bytes,
    below: [Bytes; 3],
}

impl Anchors {
    pub(super) const NONE: Anchors = Anchors {
        others: Bytes::ZERO,
        below: [Bytes::ZERO; 3],
    };

    /// For sets of indices of `bits` bits whose anchors are the pixels `anchors`.
    pub(super) fn new(bits: [u32; 2], anchors: [u16; 2]) -> Anchors {
        let mut others = [ones(16 * bits[0]), 0, ones(16 * bits[1]), 0];
        let mut below = [[0; 4]; 3];
        for set in (0..2).filter(|&set| bits[set] != 0) {
            // The last of them leaves its place to the bits below first; those
            // are then a bit higher.
            let pixels = (0..16).rev().filter(|p| anchors[set] >> p & 1 != 0);
            for (k, pixel) in pixels.enumerate() {
                let top = bits[set] * pixel + bits[set] - 1;
                others[2 * set] &= !(1 << top);
                below[k][2 * set] = ones(top + k as u32);
            }
        }
        Anchors {
            others: Bytes::of_words(others),
            below: below.map(Bytes::of_words),
        }
    }
}

/// The symbols of the indices: each twice, for the two pixels that share it.
static SYMBOLS: Symbols = {
    let mut at = [None; 32];
    let mut k = 0;
    while k < 32 {
        at[k] = Some(index_symbol(k / 16, k % 8));
        k += 1;
    }
    Symbols::new(at)
};

/// The bytes of the indices that take the even bits of their symbol.
static EVEN: Bytes = {
    let mut b = [0; 32];
    let mut k = 0;
    while k < 32 {
        if k % 16 >= 8 {
            b[k] = 0xFF;
        }
        k += 1;
    }
    Bytes(b)
};

/// The indices of a set in the order of the pixels.
static PIXELS: Bytes = {
    let mut b = [0; 32];
    let mut k = 0;
    while k < 32 {
        b[k] = (index_byte(0, k % 16) - 32) as u8;
        k += 1;
    }
    Bytes(b)
};

impl Indices {
    /// For sets of indices of `bits` bits that would start at bit `first` of the
    /// block if their anchors had a top bit: they end where they do.
    pub(super) fn new(bits: [u32; 2], first: [u32; 2]) -> Indices {
        // A set is two words: what is per word is in the first.
        let sets = |f: &dyn Fn(usize) -> u64| {
            Bytes::of_words(std::array::from_fn(
                |w| if w % 2 == 0 { f(w / 2) } else { 0 },
            ))
        };
        let words =
            |f: &dyn Fn(u32) -> u64| Bytes::of_words(std::array::from_fn(|w| f(bits[w / 2])));
        let places: [[u64; 3]; 2] = std::array::from_fn(|set| match bits[set] {
            0 => [64; 3],
            _ => place(first[set]),
        });
        Indices {
            residual_high: Bytes(std::array::from_fn(|k| {
                index_residual((k as u8 & 15) << 4, true, bits[k / 16])
            })),
            residual_low: Bytes(std::array::from_fn(|k| {
                index_residual(k as u8 & 15, true, bits[k / 16])
            })),
            keep: Bytes(std::array::from_fn(|k| !ones(8 - bits[k / 16]) as u8)),
            down: words(&|b| u64::from(8 - b)),
            join_8: Bytes(std::array::from_fn(|k| {
                if k % 2 == 0 { 1 } else { 1 << bits[k / 16] }
            })),
            join_16: Bytes::of_halves(std::array::from_fn(|k| {
                if k % 2 == 0 {
                    1
                } else {
                    1 << (2 * bits[k / 8])
                }
            })),
            down_32: words(&|b| u64::from(32 - 4 * b)),
            bits: words(&|b| ones(8 * b)),
            join_64: words(&|b| u64::from(8 * b)),
            low: sets(&|set| places[set][0]),
            high: sets(&|set| places[set][1]),
            over: sets(&|set| places[set][2]),
        }
    }

    /// The indices of a block from its record and those of its reference.
    ///
    /// # Safety
    ///
    /// For this and the next: the CPU has the instructions of `W`.
    #[inline(always)]
    pub(super) unsafe fn next<W: Wide>(&self, record: &[[u8; 16]; 2], reference: W) -> W {
        // SAFETY: the caller's.
        unsafe {
            // The bits that count of every symbol at 7, 5, 3 and 1.
            let v = symbols::<W>(record, &SYMBOLS);
            let v = v.add_bytes(v.and(W::of(&EVEN)));
            let nibble = W::splat(15);
            let high = W::of(&self.residual_high).shuffle(v.shift_right_halves::<4>().and(nibble));
            let low = W::of(&self.residual_low).shuffle(v.and(nibble));
            reference.and(W::of(&self.keep)).add_bytes(high.xor(low))
        }
    }

    /// The indices in their place in the block: its low half and its high half, a
    /// set in each 16 bytes.
    #[inline(always)]
    pub(super) unsafe fn pack<W: Wide>(&self, indices: W, anchors: &Anchors) -> [W; 2] {
        // SAFETY: the caller's.
        unsafe {
            let v = indices
                .shuffle(W::of(&PIXELS))
                .shift_right_words(W::of(&self.down));
            let v = v
                .join_bytes(W::of(&self.join_8))
                .join_halves(W::of(&self.join_16));
            let v = v
                .or(v.shift_right_words(W::of(&self.down_32)))
                .and(W::of(&self.bits));
            let v = v.or(v.second_words().shift_left_words(W::of(&self.join_64)));
            let mut v = v.and(W::of(&anchors.others));
            for below in &anchors.below {
                v = v.add_words(v.and(W::of(below)));
            }
            let high = v.shift_left_words(W::of(&self.high));
            [
                v.shift_left_words(W::of(&self.low)),
                high.or(v.shift_right_words(W::of(&self.over))),
            ]
        }
    }
}
