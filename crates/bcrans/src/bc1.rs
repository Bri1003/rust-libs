//! BC1: lane symbols to blocks.
//!
//! Twelve lanes, one symbol each per block:
//!
//! | lane | width | content |
//! |---|---|---|
//! | 0, 1 | 8 | the references (see [`crate::format`]) |
//! | 2-7 | 5, 6, 5, 5, 6, 5 | zigzag residuals of R0 G0 B0 R1 G1 B1 |
//! | 8-11 | 8 | ranks of the index quadrants TL, TR, BL, BR |
//!
//! The endpoint fields of a block are those of the endpoint reference, plus
//! the residuals, each modulo its width. A quadrant rank selects, from a
//! table of the format, four residuals of the pixels' *positions* along the
//! endpoint line (codes 0, 2, 3, 1 of BC1 are the positions 0, 1, 2, 3); a
//! pixel's position is the same pixel's position in the index reference's
//! block plus the residual, modulo 4.
//!
//! The block is the colour half of BC3, as one word (see [`crate::bcn`]).

use crate::{
    bcn::{self, COLOUR},
    format::{self, Records},
};

/// The constant tables of BC1.
pub(crate) struct Tables {
    /// Quadrant rank to its position residuals, as bits of a position word
    /// with the quadrant at the top left.
    quads: [u32; 256],
    /// Dictionary entry k stands for the block -1 - k, as a half-block word.
    dictionary: Vec<[u64; 2]>,
}

impl Tables {
    /// The tables from the table file's quadrant ranks (four 2-bit residuals
    /// each) and dictionary entries: the endpoint fields and the 16 pixel
    /// positions.
    pub(crate) fn new(ranks: &[u8; 256], dictionary: &[([u8; 6], [u8; 16])]) -> Tables {
        let word = |(e, p): &([u8; 6], [u8; 16])| {
            let e = e.map(u64::from);
            let endpoints = e[0] << 11 | e[1] << 5 | e[2] | (e[3] << 11 | e[4] << 5 | e[5]) << 16;
            [
                p.iter().enumerate().fold(endpoints, |acc, (k, &pos)| {
                    acc | u64::from(pos) << (32 + 2 * k)
                }),
                0,
            ]
        };
        Tables {
            quads: std::array::from_fn(|s| bcn::quad_word(ranks[s])),
            dictionary: dictionary.iter().map(word).collect(),
        }
    }
}

pub(crate) fn assemble(rec: &Records, t: &Tables, out: &mut [u8]) {
    bcn::rebuild(out, [COLOUR], &t.dictionary, |i| {
        let r = rec.element(i);
        let residuals = bcn::colour_word(
            &t.quads,
            [[r[2], r[3], r[4]], [r[5], r[6], r[7]]],
            [r[8], r[9], r[10], r[11]],
        );
        (format::references(r[0], r[1]), [residuals])
    });
}
