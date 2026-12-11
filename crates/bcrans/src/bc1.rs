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

use crate::format::{self, Lanes};

/// Bits of the endpoint fields R0 G0 B0 R1 G1 B1.
const WIDTHS: [u32; 6] = [5, 6, 5, 5, 6, 5];
/// Position on the endpoint line to BC1 code.
const CODE: [u8; 4] = [0, 2, 3, 1];

/// The constant tables of BC1.
pub(crate) struct Tables {
    /// Quadrant rank to the position residuals of its TL, TR, BL, BR pixels.
    pub(crate) quads: [[u8; 4]; 256],
    /// Dictionary entry k stands for the block -1 - k: its endpoint fields and
    /// the 16 pixel positions.
    pub(crate) dictionary: Vec<([u8; 6], [u8; 16])>,
}

pub(crate) fn assemble(lanes: &Lanes, t: &Tables, out: &mut [u8]) {
    let l: [&[u8]; 12] = std::array::from_fn(|k| lanes.lane(k));
    // A reference reaches back at most 255 blocks: a ring of 256. Its slots
    // that no block of the chunk has taken yet hold the dictionary.
    let mut endpoints = [[0u8; 6]; 256];
    let mut positions = [[0u8; 16]; 256];
    for (k, (e, p)) in t.dictionary.iter().enumerate() {
        endpoints[255 - k] = *e;
        positions[255 - k] = *p;
    }
    for (i, block) in out.chunks_exact_mut(8).enumerate() {
        let (er, xr) = format::references(l[0][i], l[1][i]);
        let from = if er == 0 {
            [0; 6]
        } else {
            endpoints[i.wrapping_sub(er) & 255]
        };
        let mut e = [0u8; 6];
        for k in 0..6 {
            e[k] =
                from[k].wrapping_add(format::unzigzag(l[2 + k][i]) as u8) & ((1 << WIDTHS[k]) - 1);
        }
        let reference = if xr == 0 {
            [0; 16]
        } else {
            positions[i.wrapping_sub(xr) & 255]
        };
        let mut p = [0u8; 16];
        for q in 0..4 {
            let res = &t.quads[usize::from(l[8 + q][i])];
            let (ox, oy) = ((q & 1) * 2, (q >> 1) * 2);
            for (k, (dx, dy)) in [(0, 0), (1, 0), (0, 1), (1, 1)].into_iter().enumerate() {
                let px = 4 * (oy + dy) + ox + dx;
                p[px] = (reference[px] + res[k]) & 3;
            }
        }
        endpoints[i & 255] = e;
        positions[i & 255] = p;
        let c0 = u16::from(e[0]) << 11 | u16::from(e[1]) << 5 | u16::from(e[2]);
        let c1 = u16::from(e[3]) << 11 | u16::from(e[4]) << 5 | u16::from(e[5]);
        let word = p.iter().enumerate().fold(0u32, |w, (k, &pos)| {
            w | u32::from(CODE[usize::from(pos)]) << (2 * k)
        });
        block[0..2].copy_from_slice(&c0.to_le_bytes());
        block[2..4].copy_from_slice(&c1.to_le_bytes());
        block[4..8].copy_from_slice(&word.to_le_bytes());
    }
}
