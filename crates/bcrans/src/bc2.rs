// fast-bcpack by Sergey Aksenov (https://github.com/SergeAx/fast-bcpack)
// SPDX-License-Identifier: MIT OR Apache-2.0
// If you copy, vendor or port this file, keep this header and credit fast-bcpack in your README.
//! Block rebuild for BC2: lane symbols to blocks. The reconstruction is
//! adapted, through fast-bcpack, from Xbox2Windows (MIT); see NOTICE.
//!
//! A BC2 block is 16 explicit 4-bit alpha values and a BC1 colour half. Its
//! state, like BC3's ([`crate::bcn`]), is the sum of a reference state and the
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

use crate::{
    bcn::{self, COLOUR, Half},
    error::Error,
    format::{self, Records},
};

/// Quadrant rank to the position residuals of TL, TR, BL, BR.
pub type Rank = [[u8; 4]; 256];

/// The 255 dictionary entries, entry k standing for the block -1 - k: 16 alpha
/// values held 8 below the stored ones, R0 G0 B0 R1 G1 B1, and 16 positions on
/// the colour line (0 to 3, as for BC3).
pub type Dictionary = [([u8; 16], [u8; 6], [u8; 16]); 255];

const ENDPOINT_BITS: [u32; 6] = [5, 6, 5, 5, 6, 5];

/// The rank table and the dictionary, as words for the rebuild.
pub(crate) struct Tables {
    quads: [u32; 256],
    dictionary: Vec<[u64; 2]>,
}

impl Tables {
    pub(crate) fn new(rank: &Rank, dictionary: &Dictionary) -> Result<Tables, Error> {
        if rank.iter().flatten().any(|&v| v > 3) {
            return Err(Error::Tables("a BC2 rank is out of range"));
        }
        let mut words = Vec::with_capacity(dictionary.len());
        for (alpha, endpoints, indices) in dictionary {
            let fit = endpoints
                .iter()
                .zip(ENDPOINT_BITS)
                .all(|(&v, bits)| u32::from(v) >> bits == 0);
            if alpha.iter().any(|&v| v > 15) || !fit || indices.iter().any(|&v| v > 3) {
                return Err(Error::Tables("a BC2 dictionary entry is out of range"));
            }
            let alpha = alpha
                .iter()
                .enumerate()
                .fold(0, |acc, (p, &a)| acc | u64::from(a) << (4 * p));
            let e = endpoints.map(u64::from);
            let ends = e[0] << 11 | e[1] << 5 | e[2] | (e[3] << 11 | e[4] << 5 | e[5]) << 16;
            let colour = indices
                .iter()
                .enumerate()
                .fold(ends, |acc, (p, &x)| acc | u64::from(x) << (32 + 2 * p));
            words.push([alpha, colour]);
        }
        Ok(Tables {
            quads: std::array::from_fn(|s| {
                bcn::quad_word(
                    rank[s]
                        .iter()
                        .enumerate()
                        .fold(0, |w, (k, &q)| w | q << (2 * k)),
                )
            }),
            dictionary: words,
        })
    }
}

/// The alpha half: every field comes with the endpoints.
const ALPHA: Half = Half {
    endpoints: !0,
    tops: 0x8888_8888_8888_8888,
    ones: 0,
    wide: 0,
    flip: 0x8888_8888_8888_8888,
};

/// Eight 4-bit zigzag symbols, one a byte, as residuals modulo 16, one a byte.
#[inline]
fn residuals(v: u64) -> u64 {
    const LOW: u64 = 0x0101_0101_0101_0101;
    let (half, negative) = ((v >> 1) & (7 * LOW), (v & LOW) * 15);
    (half ^ negative) & (15 * LOW)
}

pub(crate) fn assemble(rec: &Records, t: &Tables, out: &mut [u8]) {
    bcn::rebuild(out, [ALPHA, COLOUR], &t.dictionary, |i| {
        let (e, o) = (rec.element(2 * i), rec.element(2 * i + 1));
        let refs = format::references(
            format::interleave(e[0], o[0]),
            format::interleave(e[1], o[1]),
        );
        // Lane 2 + k's symbols are pixels 2k and 2k + 1: a byte of the word.
        let pixels = |r: &[u8; 16]| residuals(u64::from_le_bytes(r[2..10].try_into().unwrap()));
        let alpha = pixels(e) | pixels(o) << 4;
        (refs, [alpha, bcn::colour_residuals(&t.quads, e, o, 10)])
    })
}
