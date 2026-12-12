// fast-bcpack by Sergey Aksenov (https://github.com/SergeAx/fast-bcpack)
// SPDX-License-Identifier: MIT OR Apache-2.0
// If you copy, vendor or port this file, keep this header and credit fast-bcpack in your README.
//! Block rebuild for BC2: lane symbols to blocks. The reconstruction is
//! adapted, through fast-bcpack, from Xbox2Windows (MIT); see NOTICE.
//!
//! A BC2 block is 16 explicit 4-bit alpha values and a BC1 colour half. Its
//! state, like BC3's, is the sum of a reference state and the
//! residuals in the lanes, but the alpha values come with the endpoints from
//! the endpoint reference. Alpha is held 8 below its stored value
//! (`stored = state ^ 8`), so the zero state is the flat value 8.
//!
//! Its 15 lanes carry two symbols a block, E and O:
//!
//! | lanes | symbols |
//! |---|---|
//! | 0, 1 | the references, E/O interleaved |
//! | 2 + k | zigzag alpha residuals of pixels 2k (E) and 2k + 1 (O) |
//! | 10, 11, 12 | zigzag R, G, B residuals of colour 0 (E) and 1 (O) |
//! | 13, 14 | quadrant ranks TL (E), TR (O), then BL, BR |
//!
//! The rank table and the dictionary are constants of the format that the
//! table file lacks; [`Tables::with_bc2`](crate::Tables::with_bc2) takes them
//! as they are.

use super::bcn::{self, COLOUR, Half, Layout, Ranks, Residuals, Tables};
use crate::{
    error::Error,
    simd::{Bytes, Wide},
};

/// Quadrant rank to the position residuals of TL, TR, BL, BR.
pub type Bc2Rank = [[u8; 4]; 256];

/// The 255 dictionary entries, entry k standing for the block -1 - k: 16 alpha
/// values held 8 below the stored ones, R0 G0 B0 R1 G1 B1, and 16 positions on
/// the colour line (0 to 3, as for BC3).
pub type Bc2Dictionary = [([u8; 16], [u8; 6], [u8; 16]); 255];

/// The rank table and the dictionary, as the rebuild has them.
pub(crate) fn tables(rank: &Bc2Rank, dictionary: &Bc2Dictionary) -> Result<Tables<2>, Error> {
    if rank.iter().flatten().any(|&v| v > 3) {
        return Err(Error::Tables("a BC2 rank is out of range"));
    }
    let ranks = rank.map(|[tl, tr, bl, br]| tl | tr << 2 | bl << 4 | br << 6);
    let dictionary = super::dictionary(|k| {
        let (alpha, endpoints, indices) = &dictionary[k];
        match bcn::colour_state(endpoints, indices) {
            Some(colour) if alpha.iter().all(|&v| v < 16) => {
                let alpha = (0..16).fold(0, |acc, p| acc | u64::from(alpha[p]) << (4 * p));
                Ok([alpha, colour])
            }
            _ => Err(Error::Tables("a BC2 dictionary entry is out of range")),
        }
    })?;
    Ok(Tables::new([0; 64], ranks, dictionary))
}

/// The alpha half: every field comes with the endpoints.
const ALPHA: Half = Half {
    endpoints: !0,
    tops: 0x8888_8888_8888_8888,
    ones: 0,
    wide: 0,
    flip: 0x8888_8888_8888_8888,
};

pub(super) struct Bc2;

impl Layout<2, 2> for Bc2 {
    const HALVES: [Half; 2] = [ALPHA, COLOUR];

    #[inline(always)]
    unsafe fn residuals<W: Wide>(
        ranks: &Ranks,
        [a, b]: [&[[u8; 16]; 2]; 2],
        [x, y]: [&mut [Residuals; 2]; 2],
    ) {
        // Lane 2 + k's symbols are the pixels 2k and 2k + 1: a byte of the word.
        static PIXELS: Bytes =
            Bytes::twice([2, 3, 4, 5, 6, 7, 8, 9, -1, -1, -1, -1, -1, -1, -1, -1]);
        static COLOURS_E: Bytes = Bytes::twice([
            12, 11, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        ]);
        static COLOURS_O: Bytes = Bytes::twice([
            -1, -1, -1, -1, 12, 11, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        ]);
        static QUADS_E: Bytes = Bytes::twice([
            -1, -1, -1, -1, 13, -1, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        ]);
        static QUADS_O: Bytes = Bytes::twice([
            -1, -1, -1, -1, -1, 13, -1, 14, -1, -1, -1, -1, -1, -1, -1, -1,
        ]);
        static NIBBLES: Bytes =
            Bytes::twice([15, 15, 15, 15, 15, 15, 15, 15, -1, 0, 0, 0, 0, 0, 0, 0]);
        // SAFETY: the caller's.
        unsafe {
            let (e, o) = (W::of_pair(&a[0], &b[0]), W::of_pair(&a[1], &b[1]));
            let (difference, index) = bcn::interleaved(e, o);
            let pixels = W::of(&PIXELS);
            let nibbles = W::of(&NIBBLES);
            let even = bcn::unzigzag(e.shuffle(pixels).or(difference)).and(nibbles);
            let odd = bcn::unzigzag(o.shuffle(pixels)).and(nibbles);
            let alpha = even
                .add_bytes(odd.shift_left_halves::<4>())
                .add_bytes(index);
            let colours = e
                .shuffle(W::of(&COLOURS_E))
                .or(o.shuffle(W::of(&COLOURS_O)));
            let quads = e.shuffle(W::of(&QUADS_E)).or(o.shuffle(W::of(&QUADS_O)));
            let ([x0, x1], [y0, y1]) = (x, y);
            alpha.store_pair(x0, y0);
            bcn::colour(ranks, colours, quads, W::splat(0)).store_pair(x1, y1);
        }
    }
}
