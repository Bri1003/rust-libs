//! BC3, BC4 and BC5: lane symbols to blocks.
//!
//! All three keep, per block, a state of endpoint fields and per-pixel index
//! *positions*. A position is where the pixel sits on the line from endpoint 0
//! to endpoint 1: for the 3-bit alpha indices 0 is endpoint 0, 7 is endpoint 1
//! and 1 to 6 are the interpolants in order (BC4 codes 0, 2, 3, 4, 5, 6, 7, 1);
//! for BC3's 2-bit colour indices the positions 0 to 3 are the BC1 codes 0, 2,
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
//! | mode | lanes 0, 1 | endpoints | indices |
//! |---|---|---|---|
//! | BC4 | one symbol each | lane 2 = e0, lane 3 = e1 | lane 4 + k = pixels 2k, 2k + 1 |
//! | BC5 | E and O interleaved | lane 2 = red e0 (E), e1 (O); lane 3 = green | lanes 4-7 red, 8-11 green: a lane's E = pixels 4k, 4k + 1, O = 4k + 2, 4k + 3 |
//! | BC3 | E and O interleaved | lane 2 = alpha e0, e1; lanes 7, 8, 9 = R, G, B of colour 0 (E) and 1 (O) | lanes 3-6 alpha as BC5; lane 10 = quadrants TL (E), TR (O), lane 11 = BL, BR |

use std::array::from_fn;

use crate::format::{self, Mode, Records};

/// Element widths of a mode's state.
pub(crate) struct Layout {
    pub(crate) mode: Mode,
    /// Bits of each endpoint field; the endpoints are the leading nonzero ones.
    pub(crate) ep_bits: [u8; 8],
    /// How many 3-bit alpha positions, and how many 2-bit colour positions.
    pub(crate) alpha_ix: usize,
    pub(crate) colour_ix: usize,
}

pub(crate) const BC3: Layout = Layout {
    mode: Mode::Bc3,
    ep_bits: [8, 8, 5, 6, 5, 5, 6, 5],
    alpha_ix: 16,
    colour_ix: 16,
};
pub(crate) const BC4: Layout = Layout {
    mode: Mode::Bc4,
    ep_bits: [8, 8, 0, 0, 0, 0, 0, 0],
    alpha_ix: 16,
    colour_ix: 0,
};
pub(crate) const BC5: Layout = Layout {
    mode: Mode::Bc5,
    ep_bits: [8, 8, 8, 8, 0, 0, 0, 0],
    alpha_ix: 32,
    colour_ix: 0,
};

impl Layout {
    pub(crate) fn endpoints(&self) -> usize {
        self.ep_bits.iter().filter(|&&b| b != 0).count()
    }

    pub(crate) fn indices(&self) -> usize {
        self.alpha_ix + self.colour_ix
    }

    /// Bits of the position `p`.
    pub(crate) fn ix_bits(&self, p: usize) -> u32 {
        if p < self.alpha_ix { 3 } else { 2 }
    }
}

/// Endpoint fields and positions of one dictionary entry.
///
/// | mode | `ep` | `ix` |
/// |---|---|---|
/// | BC4 | e0, e1 | 16 positions, raster order |
/// | BC5 | red e0, e1, green e0, e1 | red 0..16, green 16..32 |
/// | BC3 | alpha e0, e1, then R0 G0 B0 R1 G1 B1 | alpha 0..16, colour 16..32 |
#[derive(Clone, Copy, Default)]
pub(crate) struct State {
    pub(crate) ep: [u8; 8],
    pub(crate) ix: [u8; 32],
}

/// The constant tables of one of the three modes.
pub(crate) struct Tables {
    mode: Mode,
    /// A pair rank's two position residuals as one 6-bit field.
    pairs: [u8; 64],
    /// A quadrant rank's residuals at the top-left quadrant of a colour index
    /// word (BC3 only).
    quads: [u32; 256],
    /// Dictionary entry k stands for the block -1 - k, as half-block words.
    dictionary: Vec<[u64; 2]>,
}

impl Tables {
    /// The tables from the table file's ranks (a pair rank holds its residuals
    /// in bits 0-2 and 4-6; a quadrant rank four 2-bit ones) and entries.
    pub(crate) fn new(
        layout: &Layout,
        pairs: &[u8; 64],
        quads: Option<&[u8; 256]>,
        dictionary: &[State],
    ) -> Tables {
        Tables {
            mode: layout.mode,
            pairs: from_fn(|s| (pairs[s] & 7) | (pairs[s] >> 4 & 7) << 3),
            quads: from_fn(|s| quads.map_or(0, |q| quad_word(q[s]))),
            dictionary: dictionary.iter().map(|st| words(layout, st)).collect(),
        }
    }
}

/// A quadrant rank's residuals of TL, TR, BL, BR as bits of a colour index
/// word with the quadrant at the top left.
pub(crate) fn quad_word(rank: u8) -> u32 {
    let q = |k: u32| u32::from(rank >> (2 * k) & 3);
    q(0) | q(1) << 2 | q(2) << 8 | q(3) << 10
}

/// A half-block as one word: its endpoint fields in the low bits, then one
/// field per pixel.
#[derive(Clone, Copy)]
pub(crate) struct Half {
    /// The fields that come from the endpoint reference: the endpoints.
    pub(crate) endpoints: u64,
    /// The top bit of each field: a field-wise add keeps its carries below.
    pub(crate) tops: u64,
    /// The lowest bit of each position field.
    pub(crate) ones: u64,
    /// The lowest bit of each 3-bit position field (0 for 2-bit ones).
    pub(crate) wide: u64,
    /// The bits that differ between the state and the stored endpoints.
    pub(crate) flip: u64,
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
pub(crate) const ALPHA: Half = Half {
    endpoints: 0xffff,
    tops: 0x8080 | run(18, 3, 16),
    ones: run(16, 3, 16),
    wide: run(16, 3, 16),
    flip: 0x8080,
};

/// BC1's two 5:6:5 endpoints as stored, `c0 | c1 << 16`, then 16 positions of
/// 2 bits.
pub(crate) const COLOUR: Half = Half {
    endpoints: 0xffff_ffff,
    tops: (0x8410 | 0x8410 << 16) | run(33, 2, 16),
    ones: run(32, 2, 16),
    wide: 0,
    flip: 0,
};

impl Half {
    /// The field-wise sum of two words.
    #[inline]
    pub(crate) fn add(self, a: u64, b: u64) -> u64 {
        ((a & !self.tops) + (b & !self.tops)) ^ ((a ^ b) & self.tops)
    }

    /// The stored half-block: a position's code is the position plus one,
    /// except that the two ends come out as 0 and 1 and swap.
    #[inline]
    pub(crate) fn block(self, s: u64) -> u64 {
        let c = self.add(s & !self.endpoints, self.ones);
        let ends = !(c >> 1 & self.ones | c >> 2 & self.wide) & self.ones;
        (s & self.endpoints ^ self.flip) | c ^ ends
    }
}

/// A dictionary entry as half-block words.
fn words(layout: &Layout, st: &State) -> [u64; 2] {
    let alpha = |ep: &[u8], ix: &[u8]| {
        ix[..16]
            .iter()
            .enumerate()
            .fold(u64::from(ep[0]) | u64::from(ep[1]) << 8, |acc, (p, &x)| {
                acc | u64::from(x) << (16 + 3 * p)
            })
    };
    match layout.mode {
        Mode::Bc4 => [alpha(&st.ep, &st.ix), 0],
        Mode::Bc5 => [alpha(&st.ep, &st.ix), alpha(&st.ep[2..], &st.ix[16..])],
        _ => [
            alpha(&st.ep, &st.ix),
            colour_state(&st.ep[2..], &st.ix[16..]),
        ],
    }
}

/// The widths of a colour half's endpoint fields: R0 G0 B0 R1 G1 B1.
pub(crate) const COLOUR_BITS: [u8; 6] = [5, 6, 5, 5, 6, 5];

/// A colour half as a word, from its endpoint fields and its positions.
pub(crate) fn colour_state(ep: &[u8], ix: &[u8]) -> u64 {
    let e = |k: usize| u64::from(ep[k]);
    let endpoints = e(0) << 11 | e(1) << 5 | e(2) | (e(3) << 11 | e(4) << 5 | e(5)) << 16;
    ix.iter()
        .enumerate()
        .fold(endpoints, |acc, (p, &x)| acc | u64::from(x) << (32 + 2 * p))
}

/// A zigzag symbol as a residual modulo 256.
#[inline]
fn zigzag(v: u8) -> u64 {
    u64::from(format::unzigzag(v) as u8)
}

/// Two alpha endpoint residuals as the endpoint fields of a word.
#[inline]
fn endpoints(e0: u8, e1: u8) -> u64 {
    zigzag(e0) | zigzag(e1) << 8
}

impl Tables {
    /// The position residuals of 16 pixels from 8 pair ranks, one a byte at
    /// `r[from..]`.
    #[inline]
    fn pairs_of(&self, r: &[u8; 16], from: usize) -> u64 {
        (0..8).fold(0, |acc, k| {
            acc | u64::from(self.pairs[usize::from(r[from + k] & 63)]) << (16 + 6 * k)
        })
    }

    /// The same from the pair ranks of 4 lanes from `lane`: the E symbols are
    /// the even pairs, the O symbols the odd ones.
    #[inline]
    fn pairs_eo(&self, e: &[u8; 16], o: &[u8; 16], lane: usize) -> u64 {
        (0..4).fold(0, |acc, l| {
            let (a, b) = (e[lane + l], o[lane + l]);
            acc | u64::from(self.pairs[usize::from(a & 63)]) << (16 + 12 * l)
                | u64::from(self.pairs[usize::from(b & 63)]) << (22 + 12 * l)
        })
    }
}

/// The residuals of a colour half from the symbols of its two endpoints (R, G,
/// B each) and of its quadrants (TL, TR, BL, BR).
#[inline]
pub(crate) fn colour_word(quads: &[u32; 256], ends: [[u8; 3]; 2], ranks: [u8; 4]) -> u64 {
    let c = |r: [u8; 3]| (zigzag(r[0]) & 31) << 11 | (zigzag(r[1]) & 63) << 5 | zigzag(r[2]) & 31;
    let q = |r: u8, shift: u32| u64::from(quads[usize::from(r)]) << shift;
    let quads = q(ranks[0], 0) | q(ranks[1], 4) | q(ranks[2], 16) | q(ranks[3], 20);
    c(ends[0]) | c(ends[1]) << 16 | quads << 32
}

/// The colour half's residuals from the E and O symbols: the endpoints from
/// lanes `lane` to `lane` + 2, the quadrants from `lane` + 3 and + 4.
#[inline]
pub(crate) fn colour_residuals(quads: &[u32; 256], e: &[u8; 16], o: &[u8; 16], lane: usize) -> u64 {
    let ends = |r: &[u8; 16]| [r[lane], r[lane + 1], r[lane + 2]];
    colour_word(
        quads,
        [ends(e), ends(o)],
        [e[lane + 3], o[lane + 3], e[lane + 4], o[lane + 4]],
    )
}

/// Rebuilds the blocks of `out`, `8 * H` bytes each, from the references and
/// the residual words that `block` gives for each.
#[inline(always)]
pub(crate) fn rebuild<const H: usize>(
    out: &mut [u8],
    halves: [Half; H],
    dictionary: &[[u64; 2]],
    block: impl Fn(usize) -> ((usize, usize), [u64; H]),
) {
    // Slot s > 0 holds dictionary entry 255 - s, which stands for block
    // s - 256, until block s takes the slot.
    let mut ring: [[u64; H]; 256] =
        from_fn(|s| from_fn(|h| if s == 0 { 0 } else { dictionary[255 - s][h] }));
    for (i, o) in out.chunks_exact_mut(8 * H).enumerate() {
        let ((er, xr), res) = block(i);
        let e = if er == 0 {
            [0; H]
        } else {
            ring[i.wrapping_sub(er) & 255]
        };
        let x = if xr == 0 {
            [0; H]
        } else {
            ring[i.wrapping_sub(xr) & 255]
        };
        let st: [u64; H] = from_fn(|h| {
            let half = halves[h];
            half.add(e[h] & half.endpoints | x[h] & !half.endpoints, res[h])
        });
        for (h, half) in halves.iter().enumerate() {
            o[8 * h..8 * h + 8].copy_from_slice(&half.block(st[h]).to_le_bytes());
        }
        ring[i & 255] = st;
    }
}

pub(crate) fn assemble(rec: &Records, t: &Tables, out: &mut [u8]) {
    let refs = |e: &[u8; 16], o: &[u8; 16]| {
        format::references(
            format::interleave(e[0], o[0]),
            format::interleave(e[1], o[1]),
        )
    };
    match t.mode {
        Mode::Bc4 => rebuild(out, [ALPHA], &t.dictionary, |i| {
            let r = rec.element(i);
            let alpha = endpoints(r[2], r[3]) | t.pairs_of(r, 4);
            (format::references(r[0], r[1]), [alpha])
        }),
        Mode::Bc5 => rebuild(out, [ALPHA; 2], &t.dictionary, |i| {
            let (e, o) = (rec.element(2 * i), rec.element(2 * i + 1));
            let red = endpoints(e[2], o[2]) | t.pairs_eo(e, o, 4);
            let green = endpoints(e[3], o[3]) | t.pairs_eo(e, o, 8);
            (refs(e, o), [red, green])
        }),
        _ => rebuild(out, [ALPHA, COLOUR], &t.dictionary, |i| {
            let (e, o) = (rec.element(2 * i), rec.element(2 * i + 1));
            let alpha = endpoints(e[2], o[2]) | t.pairs_eo(e, o, 3);
            (refs(e, o), [alpha, colour_residuals(&t.quads, e, o, 7)])
        }),
    }
}
