//! BC1, BC3, BC4 and BC5: lane symbols to blocks, and what BC2 shares with them.
//!
//! All of them keep, per block, a state of endpoint fields and per-pixel index
//! *positions*. A position is where the pixel sits on the line from endpoint 0
//! to endpoint 1: for the 3-bit alpha indices 0 is endpoint 0, 7 is endpoint 1
//! and 1 to 6 are the interpolants in order (BC4 codes 0, 2, 3, 4, 5, 6, 7, 1);
//! for the 2-bit colour indices the positions 0 to 3 are the BC1 codes 0, 2,
//! 3, 1. Alpha endpoints are held 128 below their stored value, so the zero
//! state is the flat value 128.
//!
//! A block's state is the sum, element by element and modulo the element's
//! width, of a reference state (the endpoints of the endpoint reference, the
//! positions of the index reference) and of the residuals the lanes carry:
//! zigzag residuals for the endpoints, and for the indices one symbol per pixel
//! pair (3-bit) or per 2x2 quadrant (2-bit) that a rank table turns into
//! position residuals.
//!
//! The state of a half-block (8 bytes of the block) is held as one word, its
//! endpoint fields in the low bits and a field per pixel above them, so that
//! the sum and the rebuild of the stored bytes are word arithmetic.
//!
//! Lanes (E and O are a lane's first and second symbol of a block):
//!
//! | format | lanes 0, 1 | endpoints | indices |
//! |---|---|---|---|
//! | BC1 | one symbol each | lanes 2-7 = R0 G0 B0 R1 G1 B1 | lanes 8-11 = quadrants TL, TR, BL, BR |
//! | BC4 | one symbol each | lane 2 = e0, lane 3 = e1 | lane 4 + k = pixels 2k, 2k + 1 |
//! | BC5 | E and O interleaved | lane 2 = red e0 (E), e1 (O); lane 3 = green | lanes 4-7 red, 8-11 green: a lane's E = pixels 4k, 4k + 1, O = 4k + 2, 4k + 3 |
//! | BC3 | E and O interleaved | lane 2 = alpha e0, e1; lanes 7, 8, 9 = R, G, B of colour 0 (E) and 1 (O) | lanes 3-6 alpha as BC5; lane 10 = quadrants TL (E), TR (O), lane 11 = BL, BR |
//!
//! The blocks are rebuilt in three passes over a batch of them: the residuals of
//! each, in vectors; the sums, each after those it refers to; and the stored
//! form of the states, in vectors again.

use super::Ring;
use crate::simd::{Bytes, Level, Task, Wide};

/// The constant tables of one of the formats, whose state has `H` words.
pub(crate) struct Tables<const H: usize> {
    ranks: Ranks,
    pub(crate) dictionary: Box<[[u64; H]; 256]>,
}

/// The position residuals of the index symbols; a format may lack one of them.
pub(super) struct Ranks {
    /// Of the two pixels of a pair, 3 bits each.
    pairs: [u8; 64],
    /// Of the pixels TL, TR, BL, BR of a quadrant, 2 bits each.
    quads: [u8; 256],
}

impl<const H: usize> Tables<H> {
    /// The tables from the table file's ranks (a pair rank holds its residuals
    /// in bits 0-2 and 4-6, a quadrant rank as they are here).
    pub(crate) fn new(pairs: [u8; 64], quads: [u8; 256], dictionary: Box<[[u64; H]; 256]>) -> Self {
        Tables {
            ranks: Ranks {
                pairs: pairs.map(|p| p & 7 | (p >> 4 & 7) << 3),
                quads,
            },
            dictionary,
        }
    }
}

/// A half-block as one word: its endpoint fields in the low bits, then one
/// field per pixel.
#[derive(Clone, Copy)]
pub(super) struct Half {
    /// The fields that come from the endpoint reference: the endpoints.
    pub(super) endpoints: u64,
    /// The top bit of each field: a field-wise add keeps its carries below.
    pub(super) tops: u64,
    /// The lowest bit of each position field.
    pub(super) ones: u64,
    /// The lowest bit of each 3-bit position field (0 for 2-bit ones).
    pub(super) wide: u64,
    /// The bits that differ between the state and the stored endpoints.
    pub(super) flip: u64,
}

/// The lowest bits of `count` fields of `width` bits from bit `start`.
const fn run(start: u32, width: u32, count: u32) -> u64 {
    let mut v = 0;
    let mut k = 0;
    while k < count {
        v |= 1 << (start + width * k);
        k += 1;
    }
    v
}

/// The endpoints, 8 bits each, then 16 positions of 3 bits.
const ALPHA: Half = Half {
    endpoints: 0xffff,
    tops: 0x8080 | run(18, 3, 16),
    ones: run(16, 3, 16),
    wide: run(16, 3, 16),
    flip: 0x8080,
};

/// BC1's two 5:6:5 endpoints as stored, `c0 | c1 << 16`, then 16 positions of
/// 2 bits.
pub(super) const COLOUR: Half = Half {
    endpoints: 0xffff_ffff,
    tops: (0x8410 | 0x8410 << 16) | run(33, 2, 16),
    ones: run(32, 2, 16),
    wide: 0,
    flip: 0,
};

impl Half {
    /// The state of a block from the states it refers to and its residuals.
    #[inline(always)]
    fn sum(self, endpoints: u64, positions: u64, residuals: u64) -> u64 {
        let a = endpoints & self.endpoints | positions & !self.endpoints;
        ((a & !self.tops) + (residuals & !self.tops)) ^ ((a ^ residuals) & self.tops)
    }

    /// The stored half-block: a position's code is the position plus one,
    /// except that the two ends come out as 0 and 1 and swap.
    #[inline(always)]
    fn block(self, s: u64) -> u64 {
        let c = self.sum(0, s, self.ones);
        let ends = !(c >> 1 & self.ones | c >> 2 & self.wide) & self.ones;
        (s & self.endpoints ^ self.flip) | c ^ ends
    }
}

/// An alpha half as a word, from its endpoints and its positions; `None` if a
/// position is out of range.
pub(crate) fn alpha_state(ep: [u8; 2], ix: &[u8; 16]) -> Option<u64> {
    let fits = ix.iter().all(|&x| x < 8);
    fits.then(|| {
        let ends = u64::from(u16::from_le_bytes(ep));
        (0..16).fold(ends, |acc, p| acc | u64::from(ix[p]) << (16 + 3 * p))
    })
}

/// A colour half as a word, from its endpoint fields, R0 G0 B0 R1 G1 B1, and
/// its positions; `None` if one is out of range.
pub(crate) fn colour_state(ep: &[u8; 6], ix: &[u8; 16]) -> Option<u64> {
    let fits =
        ep.iter().zip([5, 6, 5, 5, 6, 5]).all(|(&v, w)| v >> w == 0) && ix.iter().all(|&x| x < 4);
    fits.then(|| {
        let e = ep.map(u64::from);
        let ends = e[0] << 11 | e[1] << 5 | e[2] | (e[3] << 11 | e[4] << 5 | e[5]) << 16;
        (0..16).fold(ends, |acc, p| acc | u64::from(ix[p]) << (32 + 2 * p))
    })
}

/// The residuals of a half-block, and, in the first one of a block, its
/// references: the endpoints' in the low byte, the indices' in the next.
pub(super) type Residuals = [u64; 2];

/// A format by the residuals of its blocks: `E` records and `H` halves each.
pub(super) trait Layout<const E: usize, const H: usize> {
    const HALVES: [Half; H];

    /// The residuals of two blocks.
    ///
    /// # Safety
    ///
    /// The CPU has the instructions of `W`.
    unsafe fn residuals<W: Wide>(
        ranks: &Ranks,
        blocks: [&[[u8; 16]; E]; 2],
        out: [&mut [Residuals; H]; 2],
    );
}

pub(super) struct Bc1;
pub(super) struct Bc3;
pub(super) struct Bc4;
pub(super) struct Bc5;

/// Zigzag bytes as signed ones.
///
/// # Safety
///
/// For this and the functions below: the CPU has the instructions of `W`.
#[inline(always)]
pub(super) unsafe fn unzigzag<W: Wide>(v: W) -> W {
    // SAFETY: the caller's.
    unsafe {
        let magnitude = v.shift_right_halves::<1>().and(W::splat(0x7F));
        magnitude.xor(W::splat(0).sub_bytes(v.and(W::splat(1))))
    }
}

/// The residuals of two alpha halves. `ends` has the zigzag residuals of the
/// endpoints in bytes 0 and 1 and the first reference in byte 8, `pairs` the
/// pair ranks in bytes 0 to 7, `index` the index reference in bytes 8 and 9.
#[inline(always)]
unsafe fn alpha<W: Wide>(ranks: &Ranks, ends: W, pairs: W, index: W) -> W {
    static SIXES: Bytes = Bytes::twice([1, 64, 1, 64, 1, 64, 1, 64, 0, 0, 0, 0, 0, 0, 0, 0]);
    static TWELVES: Bytes = Bytes::twice([1, 0, 0, 16, 1, 0, 0, 16, 0, 0, 0, 0, 0, 0, 0, 0]);
    static PLACE: Bytes = Bytes::twice([-1, -1, 0, 1, 2, 4, 5, 6, -1, -1, -1, -1, -1, -1, -1, -1]);
    // SAFETY: the caller's.
    unsafe {
        let sixes = pairs.lookup_64(&ranks.pairs);
        let positions = sixes
            .join_bytes(W::of(&SIXES))
            .join_halves(W::of(&TWELVES))
            .shuffle(W::of(&PLACE));
        unzigzag(ends).add_bytes(positions.or(index))
    }
}

/// The residuals of two colour halves. `ends` has the zigzag residuals B0 G0 R0
/// in bytes 0 to 2 and B1 G1 R1 in bytes 4 to 6 and the first reference in byte
/// 8, `quads` the quadrant ranks in bytes 4 to 7, `index` as for alpha.
#[inline(always)]
pub(super) unsafe fn colour<W: Wide>(ranks: &Ranks, ends: W, quads: W, index: W) -> W {
    static BITS: Bytes = Bytes::twice([31, 63, 31, 0, 31, 63, 31, 0, -1, 0, 0, 0, 0, 0, 0, 0]);
    static FIVES: Bytes = Bytes::twice([1, 32, 1, 0, 1, 32, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0]);
    static ELEVENS: Bytes = Bytes::twice([1, 0, 0, 8, 1, 0, 0, 8, 1, 0, 0, 0, 0, 0, 0, 0]);
    static PLACE: Bytes = Bytes::twice([0, 1, 4, 5, -1, -1, -1, -1, 8, -1, -1, -1, -1, -1, -1, -1]);
    static MIDDLE: Bytes = Bytes::twice([-16, 0, -16, 0, -16, 0, -16, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    // SAFETY: the caller's.
    unsafe {
        let ends = unzigzag(ends)
            .and(W::of(&BITS))
            .join_bytes(W::of(&FIVES))
            .join_halves(W::of(&ELEVENS))
            .shuffle(W::of(&PLACE));
        // Two quadrants side by side have the low four bits of each in a row
        // and the high ones in the next: the two in the middle swap.
        let q = quads.lookup_ranks(&ranks.quads);
        let t = q.xor(q.shift_right_halves::<4>()).and(W::of(&MIDDLE));
        let positions = q.xor(t).xor(t.shift_left_halves::<4>());
        ends.add_bytes(positions.or(index))
    }
}

/// The references of two blocks, or of one twice, whose symbols in lanes 0 and
/// 1 are four bits of E and four of O, interleaved: the first one's zigzag
/// difference in byte 8, and the index reference in bytes 8 and 9.
#[inline(always)]
pub(super) unsafe fn interleaved<W: Wide>(e: W, o: W) -> (W, W) {
    static FIRST_TWO: Bytes =
        Bytes::twice([-1, -1, -1, -1, -1, -1, -1, -1, 0, 1, -1, -1, -1, -1, -1, -1]);
    static SPREAD: Bytes = Bytes::twice([
        0x00, 0x01, 0x04, 0x05, 0x10, 0x11, 0x14, 0x15, 0x40, 0x41, 0x44, 0x45, 0x50, 0x51, 0x54,
        0x55,
    ]);
    static DIFFERENCE: Bytes = Bytes::twice([0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0]);
    static INDEX: Bytes =
        Bytes::twice([-1, -1, -1, -1, -1, -1, -1, -1, 9, 9, -1, -1, -1, -1, -1, -1]);
    // SAFETY: the caller's.
    unsafe {
        let (first, spread) = (W::of(&FIRST_TWO), W::of(&SPREAD));
        let (e, o) = (
            spread.shuffle(e.shuffle(first)),
            spread.shuffle(o.shuffle(first)),
        );
        let both = e.add_bytes(o.add_bytes(o));
        (both.and(W::of(&DIFFERENCE)), both.shuffle(W::of(&INDEX)))
    }
}

impl Layout<1, 1> for Bc1 {
    const HALVES: [Half; 1] = [COLOUR];

    #[inline(always)]
    unsafe fn residuals<W: Wide>(
        ranks: &Ranks,
        [a, b]: [&[[u8; 16]; 1]; 2],
        [x, y]: [&mut [Residuals; 1]; 2],
    ) {
        static ENDS: Bytes =
            Bytes::twice([4, 3, 2, -1, 7, 6, 5, -1, 0, -1, -1, -1, -1, -1, -1, -1]);
        static QUADS: Bytes =
            Bytes::twice([-1, -1, -1, -1, 8, 9, 10, 11, -1, -1, -1, -1, -1, -1, -1, -1]);
        static INDEX: Bytes =
            Bytes::twice([-1, -1, -1, -1, -1, -1, -1, -1, 1, 1, -1, -1, -1, -1, -1, -1]);
        // SAFETY: the caller's.
        unsafe {
            let v = W::of_pair(&a[0], &b[0]);
            let ends = v.shuffle(W::of(&ENDS));
            let quads = v.shuffle(W::of(&QUADS));
            let index = v.shuffle(W::of(&INDEX));
            colour(ranks, ends, quads, index).store_pair(&mut x[0], &mut y[0]);
        }
    }
}

impl Layout<1, 1> for Bc4 {
    const HALVES: [Half; 1] = [ALPHA];

    #[inline(always)]
    unsafe fn residuals<W: Wide>(
        ranks: &Ranks,
        [a, b]: [&[[u8; 16]; 1]; 2],
        [x, y]: [&mut [Residuals; 1]; 2],
    ) {
        static ENDS: Bytes =
            Bytes::twice([2, 3, -1, -1, -1, -1, -1, -1, 0, -1, -1, -1, -1, -1, -1, -1]);
        static PAIRS: Bytes =
            Bytes::twice([4, 5, 6, 7, 8, 9, 10, 11, -1, -1, -1, -1, -1, -1, -1, -1]);
        static INDEX: Bytes =
            Bytes::twice([-1, -1, -1, -1, -1, -1, -1, -1, 1, 1, -1, -1, -1, -1, -1, -1]);
        // SAFETY: the caller's.
        unsafe {
            let v = W::of_pair(&a[0], &b[0]);
            let ends = v.shuffle(W::of(&ENDS));
            let pairs = v.shuffle(W::of(&PAIRS));
            let index = v.shuffle(W::of(&INDEX));
            alpha(ranks, ends, pairs, index).store_pair(&mut x[0], &mut y[0]);
        }
    }
}

impl Layout<2, 2> for Bc5 {
    const HALVES: [Half; 2] = [ALPHA; 2];

    #[inline(always)]
    unsafe fn residuals<W: Wide>(
        ranks: &Ranks,
        [a, b]: [&[[u8; 16]; 2]; 2],
        [x, y]: [&mut [Residuals; 2]; 2],
    ) {
        // Red, then green.
        static ENDS_E: Bytes = Bytes::each(
            [
                2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
            ],
            [
                3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
            ],
        );
        static ENDS_O: Bytes = Bytes::each(
            [
                -1, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
            ],
            [
                -1, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
            ],
        );
        static PAIRS_E: Bytes = Bytes::each(
            [4, -1, 5, -1, 6, -1, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [8, -1, 9, -1, 10, -1, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        );
        static PAIRS_O: Bytes = Bytes::each(
            [-1, 4, -1, 5, -1, 6, -1, 7, -1, -1, -1, -1, -1, -1, -1, -1],
            [-1, 8, -1, 9, -1, 10, -1, 11, -1, -1, -1, -1, -1, -1, -1, -1],
        );
        for (r, out) in [(a, x), (b, y)] {
            // SAFETY: the caller's.
            unsafe {
                let (e, o) = (W::of_pair(&r[0], &r[0]), W::of_pair(&r[1], &r[1]));
                let (difference, index) = interleaved(e, o);
                let ends = e.shuffle(W::of(&ENDS_E)).or(o.shuffle(W::of(&ENDS_O)));
                let pairs = e.shuffle(W::of(&PAIRS_E)).or(o.shuffle(W::of(&PAIRS_O)));
                let [red, green] = out;
                alpha(ranks, ends.or(difference), pairs, index).store_pair(red, green);
            }
        }
    }
}

impl Layout<2, 2> for Bc3 {
    const HALVES: [Half; 2] = [ALPHA, COLOUR];

    #[inline(always)]
    unsafe fn residuals<W: Wide>(
        ranks: &Ranks,
        [a, b]: [&[[u8; 16]; 2]; 2],
        [x, y]: [&mut [Residuals; 2]; 2],
    ) {
        static ENDS_E: Bytes = Bytes::twice([
            2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        ]);
        static ENDS_O: Bytes = Bytes::twice([
            -1, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        ]);
        static PAIRS_E: Bytes =
            Bytes::twice([3, -1, 4, -1, 5, -1, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1]);
        static PAIRS_O: Bytes =
            Bytes::twice([-1, 3, -1, 4, -1, 5, -1, 6, -1, -1, -1, -1, -1, -1, -1, -1]);
        static COLOURS_E: Bytes =
            Bytes::twice([9, 8, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]);
        static COLOURS_O: Bytes =
            Bytes::twice([-1, -1, -1, -1, 9, 8, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1]);
        static QUADS_E: Bytes = Bytes::twice([
            -1, -1, -1, -1, 10, -1, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        ]);
        static QUADS_O: Bytes = Bytes::twice([
            -1, -1, -1, -1, -1, 10, -1, 11, -1, -1, -1, -1, -1, -1, -1, -1,
        ]);
        // SAFETY: the caller's.
        unsafe {
            let (e, o) = (W::of_pair(&a[0], &b[0]), W::of_pair(&a[1], &b[1]));
            let (difference, index) = interleaved(e, o);
            let ends = e.shuffle(W::of(&ENDS_E)).or(o.shuffle(W::of(&ENDS_O)));
            let pairs = e.shuffle(W::of(&PAIRS_E)).or(o.shuffle(W::of(&PAIRS_O)));
            let colours = e
                .shuffle(W::of(&COLOURS_E))
                .or(o.shuffle(W::of(&COLOURS_O)));
            let quads = e.shuffle(W::of(&QUADS_E)).or(o.shuffle(W::of(&QUADS_O)));
            let ([x0, x1], [y0, y1]) = (x, y);
            alpha(ranks, ends.or(difference), pairs, index).store_pair(x0, y0);
            colour(ranks, colours, quads, W::splat(0)).store_pair(x1, y1);
        }
    }
}

/// Blocks of a batch; even.
const BATCH: usize = 128;

/// The blocks of `records`, `E` records each; the first is block `first` of the
/// chunk, and goes first in `out`.
struct Blocks<'a, L, const E: usize, const H: usize> {
    records: &'a [[u8; 16]],
    first: usize,
    ring: &'a mut Ring,
    ranks: &'a Ranks,
    out: &'a mut [u8],
    layout: std::marker::PhantomData<L>,
}

impl<L: Layout<E, H>, const E: usize, const H: usize> Task for Blocks<'_, L, E, H> {
    type Output = ();

    #[inline(always)]
    unsafe fn run<W: Wide>(self) {
        let ring = self.ring.slots::<H>();
        let records = self.records.as_chunks::<E>().0;
        let out = &mut self.out.as_chunks_mut().0.as_chunks_mut().0[..records.len()];
        let mut residuals = [[[0; 2]; H]; BATCH];
        for (n, (records, out)) in records.chunks(BATCH).zip(out.chunks_mut(BATCH)).enumerate() {
            let (twos, last) = records.as_chunks::<2>();
            let (places, _) = residuals.as_chunks_mut::<2>();
            for ([a, b], [x, y]) in twos.iter().zip(&mut *places) {
                // SAFETY: the caller's.
                unsafe { L::residuals::<W>(self.ranks, [a, b], [x, y]) };
            }
            if let [a] = last {
                let [x, y] = &mut places[twos.len()];
                // SAFETY: the caller's.
                unsafe { L::residuals::<W>(self.ranks, [a, a], [x, y]) };
            }
            sums::<H>(&residuals, self.first + n * BATCH, ring, L::HALVES, out);
        }
    }
}

/// The passes after the residuals: the states of the blocks, the first of which
/// is block `first` of the chunk, and their stored form.
#[inline(always)]
fn sums<const H: usize>(
    residuals: &[[Residuals; H]],
    first: usize,
    ring: &mut [[u64; H]; 256],
    halves: [Half; H],
    out: &mut [[[u8; 8]; H]],
) {
    for (k, (block, residuals)) in out.iter_mut().zip(residuals).enumerate() {
        let i = first + k;
        let references = residuals[0][1];
        ring[i & 255] = [0; H];
        let endpoints = ring[i.wrapping_sub((references & 255) as usize) & 255];
        let positions = ring[i.wrapping_sub((references >> 8 & 255) as usize) & 255];
        for h in 0..H {
            let state = halves[h].sum(endpoints[h], positions[h], residuals[h][0]);
            ring[i & 255][h] = state;
            block[h] = state.to_le_bytes();
        }
    }
    for block in out {
        for h in 0..H {
            block[h] = halves[h].block(u64::from_le_bytes(block[h])).to_le_bytes();
        }
    }
}

/// Rebuilds the blocks of `records`, the first of which is block `first` of the
/// chunk.
pub(super) fn blocks<L: Layout<E, H>, const E: usize, const H: usize>(
    level: Level,
    records: &[[u8; 16]],
    first: usize,
    ring: &mut Ring,
    t: &Tables<H>,
    out: &mut [u8],
) {
    level.run(Blocks::<L, E, H> {
        records,
        first,
        ring,
        ranks: &t.ranks,
        out,
        layout: std::marker::PhantomData,
    });
}

#[cfg(test)]
mod tests {
    //! The rebuilds against the straightforward one, field by field.

    use std::array::from_fn;

    use super::*;
    use crate::{
        format::{Format, interleave, references, unzigzag},
        rebuild::{bc2::Bc2, dictionary, tests::Rng},
    };

    /// Where a symbol is: its lane, and 0 for the first of the block, E, or 1
    /// for O.
    type At = (usize, usize);

    /// A half-block by where the symbols of its fields are.
    enum Fields {
        /// The two endpoints, and the pairs of pixels.
        Alpha([At; 2], [At; 8]),
        /// R0 G0 B0 R1 G1 B1, and the quadrants.
        Colour([At; 6], [At; 4]),
        /// The pixels of BC2, whose reference is the endpoints'.
        Values([At; 16]),
    }

    /// The endpoints of a half-block, and what it has for each pixel.
    type State = ([u8; 6], [u8; 16]);

    const COLOUR_BITS: [u32; 6] = [5, 6, 5, 5, 6, 5];

    impl Fields {
        fn any(&self, r: &mut Rng) -> State {
            let mut field = |bits: u32| r.next() as u8 >> (8 - bits);
            match self {
                Fields::Alpha(..) => ([field(8), field(8), 0, 0, 0, 0], from_fn(|_| field(3))),
                Fields::Colour(..) => (COLOUR_BITS.map(&mut field), from_fn(|_| field(2))),
                Fields::Values(_) => ([0; 6], from_fn(|_| field(4))),
            }
        }

        fn word(&self, (ends, pixels): &State) -> u64 {
            match self {
                Fields::Alpha(..) => alpha_state([ends[0], ends[1]], pixels).unwrap(),
                Fields::Colour(..) => colour_state(ends, pixels).unwrap(),
                Fields::Values(_) => packed(pixels, 4, |v| v),
            }
        }

        fn next(
            &self,
            record: &[[u8; 16]],
            ends: &State,
            positions: &State,
            pairs: &[u8; 64],
            quads: &[u8; 256],
        ) -> State {
            let symbol = |(lane, element): At| record[element][lane];
            let sum = |reference: u8, at: At, bits: u32| {
                reference.wrapping_add(unzigzag(symbol(at)) as u8) & (0xFF >> (8 - bits))
            };
            let mut state = ([0; 6], [0; 16]);
            match self {
                Fields::Alpha(e, p) => {
                    for (k, &at) in e.iter().enumerate() {
                        state.0[k] = sum(ends.0[k], at, 8);
                    }
                    for pixel in 0..16 {
                        let rank = pairs[usize::from(symbol(p[pixel / 2]))];
                        state.1[pixel] = (positions.1[pixel] + (rank >> (4 * (pixel % 2)) & 7)) & 7;
                    }
                }
                Fields::Colour(e, q) => {
                    for (k, &at) in e.iter().enumerate() {
                        state.0[k] = sum(ends.0[k], at, COLOUR_BITS[k]);
                    }
                    for pixel in 0..16 {
                        let (x, y) = (pixel % 4, pixel / 4);
                        let rank = quads[usize::from(symbol(q[y / 2 * 2 + x / 2]))];
                        let residual = rank >> (2 * (y % 2 * 2 + x % 2)) & 3;
                        state.1[pixel] = (positions.1[pixel] + residual) & 3;
                    }
                }
                Fields::Values(v) => {
                    for (pixel, &at) in v.iter().enumerate() {
                        state.1[pixel] = sum(ends.1[pixel], at, 4);
                    }
                }
            }
            state
        }

        fn block(&self, (ends, pixels): &State) -> u64 {
            let e = ends.map(u64::from);
            match self {
                Fields::Alpha(..) => {
                    let codes = packed(pixels, 3, |p| [0, 2, 3, 4, 5, 6, 7, 1][usize::from(p)]);
                    e[0] ^ 128 | (e[1] ^ 128) << 8 | codes << 16
                }
                Fields::Colour(..) => {
                    let codes = packed(pixels, 2, |p| [0, 2, 3, 1][usize::from(p)]);
                    let colour = |e: &[u64]| e[0] << 11 | e[1] << 5 | e[2];
                    colour(&e[..3]) | colour(&e[3..]) << 16 | codes << 32
                }
                Fields::Values(_) => packed(pixels, 4, |v| v ^ 8),
            }
        }
    }

    /// The codes of the pixels, `bits` each.
    fn packed(pixels: &[u8; 16], bits: usize, code: impl Fn(u8) -> u8) -> u64 {
        let place = |(k, &p): (usize, &u8)| u64::from(code(p)) << (bits * k);
        pixels.iter().enumerate().map(place).sum()
    }

    /// Two symbols of each lane from `first` on.
    fn both<const N: usize>(first: usize) -> [At; N] {
        from_fn(|k| (first + k / 2, k % 2))
    }

    fn check<L: Layout<E, H>, const E: usize, const H: usize>(format: Format, fields: [Fields; H]) {
        let mut r = Rng::new(3);
        let pairs = from_fn(|_| r.next() as u8);
        let quads = from_fn(|_| r.next() as u8);
        let mut states: Vec<[State; H]> = (0..255)
            .map(|_| fields.each_ref().map(|f| f.any(&mut r)))
            .collect();
        let entry = |k: usize| Ok(from_fn(|h| fields[h].word(&states[254 - k][h])));
        let t = Tables::new(pairs, quads, dictionary(entry).unwrap());

        // The last block is without another beside it.
        let records: Vec<[[u8; 16]; E]> = (0..if cfg!(miri) { 41 } else { 1001 })
            .map(|_| {
                let near = r.one_in(2);
                from_fn(|_| {
                    let mut record = [0; 16];
                    for (lane, &bits) in format.alphabets().iter().enumerate() {
                        record[lane] = r.next() as u8 >> (7 - bits);
                        if near && lane < 2 {
                            record[lane] &= 3;
                        }
                    }
                    record
                })
            })
            .collect();

        let mut want = Vec::new();
        for record in &records {
            let lane = |lane: usize| match E {
                1 => record[0][lane],
                _ => interleave(record[0][lane], record[1][lane]),
            };
            let (er, xr) = references(lane(0), lane(1));
            let back = |by: usize, h: usize| match by {
                0 => ([0; 6], [0; 16]),
                _ => states[states.len() - by][h],
            };
            let state: [State; H] =
                from_fn(|h| fields[h].next(record, &back(er, h), &back(xr, h), &pairs, &quads));
            for (f, s) in fields.iter().zip(&state) {
                want.extend(f.block(s).to_le_bytes());
            }
            states.push(state);
        }

        for level in Level::all() {
            let mut ring = Ring::new();
            ring.start(&t.dictionary);
            let mut got = vec![0; want.len()];
            // In two parts: the second goes on from the ring of the first.
            let half = records.len() / 2;
            let (a, b) = got.split_at_mut(8 * H * half);
            let (first, second) = records.as_flattened().split_at(E * half);
            blocks::<L, E, H>(level, first, 0, &mut ring, &t, a);
            blocks::<L, E, H>(level, second, half, &mut ring, &t, b);
            let differs = got
                .chunks(8 * H)
                .zip(want.chunks(8 * H))
                .position(|(a, b)| a != b);
            assert_eq!(differs, None, "{format:?} on {level:?}");
        }
    }

    #[test]
    fn every_level_rebuilds_what_the_fields_say() {
        let colour = |[r, g, b]: [usize; 3]| [(r, 0), (g, 0), (b, 0), (r, 1), (g, 1), (b, 1)];
        check::<Bc1, 1, 1>(
            Format::Bc1,
            [Fields::Colour(
                from_fn(|k| (2 + k, 0)),
                from_fn(|k| (8 + k, 0)),
            )],
        );
        check::<Bc2, 2, 2>(
            Format::Bc2,
            [
                Fields::Values(both(2)),
                Fields::Colour(colour([10, 11, 12]), both(13)),
            ],
        );
        check::<Bc3, 2, 2>(
            Format::Bc3,
            [
                Fields::Alpha(both(2), both(3)),
                Fields::Colour(colour([7, 8, 9]), both(10)),
            ],
        );
        check::<Bc4, 1, 1>(
            Format::Bc4,
            [Fields::Alpha([(2, 0), (3, 0)], from_fn(|k| (4 + k, 0)))],
        );
        check::<Bc5, 2, 2>(
            Format::Bc5,
            [
                Fields::Alpha(both(2), both(4)),
                Fields::Alpha(both(3), both(8)),
            ],
        );
    }
}
