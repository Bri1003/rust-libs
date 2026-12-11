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
//! Lanes (E and O are a lane's first and second symbol of a block):
//!
//! | mode | lanes 0, 1 | endpoints | indices |
//! |---|---|---|---|
//! | BC4 | one symbol each | lane 2 = e0, lane 3 = e1 | lane 4 + k = pixels 2k, 2k + 1 |
//! | BC5 | E and O interleaved | lane 2 = red e0 (E), e1 (O); lane 3 = green | lanes 4-7 red, 8-11 green: a lane's E = pixels 4k, 4k + 1, O = 4k + 2, 4k + 3 |
//! | BC3 | E and O interleaved | lane 2 = alpha e0, e1; lanes 7, 8, 9 = R, G, B of colour 0 (E) and 1 (O) | lanes 3-6 alpha as BC5; lane 10 = quadrants TL (E), TR (O), lane 11 = BL, BR |

use crate::format::{self, Mode, Records};

/// Position on the alpha line to BC4 3-bit code.
const ALPHA_CODE: [u8; 8] = [0, 2, 3, 4, 5, 6, 7, 1];
/// Position on the colour line to BC1 2-bit code.
const COLOUR_CODE: [u8; 4] = [0, 2, 3, 1];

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

/// Endpoint fields and positions of one block or dictionary entry.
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
    pub(crate) layout: &'static Layout,
    /// Pair rank to the position residuals of two pixels.
    pub(crate) pairs: [[u8; 2]; 64],
    /// Quadrant rank to the position residuals of TL, TR, BL, BR (BC3 only).
    pub(crate) quads: [[u8; 4]; 256],
    /// Dictionary entry k stands for the block -1 - k.
    pub(crate) dictionary: Vec<State>,
}

/// A block's references and the residual part of its state.
fn record(layout: &Layout, rec: &Records, i: usize, t: &Tables) -> (usize, usize, State) {
    let mut st = State::default();
    let pair = |st: &mut State, base: usize, k: usize, sym: u8| {
        let r = t.pairs[usize::from(sym) & 63];
        st.ix[base + 2 * k] = r[0];
        st.ix[base + 2 * k + 1] = r[1];
    };
    if layout.mode == Mode::Bc4 {
        let r = rec.element(i);
        let (e, x) = format::references(r[0], r[1]);
        st.ep[0] = format::residual(r[2], 8);
        st.ep[1] = format::residual(r[3], 8);
        for k in 0..8 {
            pair(&mut st, 0, k, r[4 + k]);
        }
        return (e, x, st);
    }
    let (even, odd) = (rec.element(2 * i), rec.element(2 * i + 1));
    let eo = |lane: usize| (even[lane], odd[lane]);
    let (d, x) = (eo(0), eo(1));
    let (e, x) = format::references(format::interleave(d.0, d.1), format::interleave(x.0, x.1));
    if layout.mode == Mode::Bc5 {
        for c in 0..2 {
            let (a, b) = eo(2 + c);
            st.ep[2 * c] = format::residual(a, 8);
            st.ep[2 * c + 1] = format::residual(b, 8);
            for k in 0..4 {
                let (a, b) = eo(4 + 4 * c + k);
                pair(&mut st, 16 * c, 2 * k, a);
                pair(&mut st, 16 * c, 2 * k + 1, b);
            }
        }
    } else {
        let (a, b) = eo(2);
        st.ep[0] = format::residual(a, 8);
        st.ep[1] = format::residual(b, 8);
        for k in 0..4 {
            let (a, b) = eo(3 + k);
            pair(&mut st, 0, 2 * k, a);
            pair(&mut st, 0, 2 * k + 1, b);
        }
        for c in 0..3 {
            let (a, b) = eo(7 + c);
            st.ep[2 + c] = format::residual(a, u32::from(layout.ep_bits[2 + c]));
            st.ep[5 + c] = format::residual(b, u32::from(layout.ep_bits[5 + c]));
        }
        let (tl, tr) = eo(10);
        let (bl, br) = eo(11);
        for (q, sym) in [tl, tr, bl, br].into_iter().enumerate() {
            let (ox, oy) = ((q & 1) * 2, (q >> 1) * 2);
            for (k, (dx, dy)) in [(0, 0), (1, 0), (0, 1), (1, 1)].into_iter().enumerate() {
                st.ix[16 + 4 * (oy + dy) + ox + dx] = t.quads[usize::from(sym)][k];
            }
        }
    }
    (e, x, st)
}

/// 16 alpha positions with their endpoints as a BC4 half-block.
fn pack_alpha(e0: u8, e1: u8, ix: &[u8], out: &mut [u8]) {
    let mut v = u64::from(e0 ^ 0x80) | u64::from(e1 ^ 0x80) << 8;
    for (p, &pos) in ix.iter().take(16).enumerate() {
        v |= u64::from(ALPHA_CODE[usize::from(pos & 7)]) << (16 + 3 * p);
    }
    out[..8].copy_from_slice(&v.to_le_bytes());
}

/// R0 G0 B0 R1 G1 B1 and 16 colour positions as a BC1 half-block.
fn pack_colour(ep: &[u8], ix: &[u8], out: &mut [u8]) {
    let c0 = u16::from(ep[0]) << 11 | u16::from(ep[1]) << 5 | u16::from(ep[2]);
    let c1 = u16::from(ep[3]) << 11 | u16::from(ep[4]) << 5 | u16::from(ep[5]);
    let w = ix.iter().take(16).enumerate().fold(0u32, |w, (p, &pos)| {
        w | u32::from(COLOUR_CODE[usize::from(pos & 3)]) << (2 * p)
    });
    out[0..2].copy_from_slice(&c0.to_le_bytes());
    out[2..4].copy_from_slice(&c1.to_le_bytes());
    out[4..8].copy_from_slice(&w.to_le_bytes());
}

fn pack(layout: &Layout, st: &State, out: &mut [u8]) {
    match layout.mode {
        Mode::Bc4 => pack_alpha(st.ep[0], st.ep[1], &st.ix[..16], out),
        Mode::Bc5 => {
            pack_alpha(st.ep[0], st.ep[1], &st.ix[..16], &mut out[..8]);
            pack_alpha(st.ep[2], st.ep[3], &st.ix[16..], &mut out[8..]);
        }
        _ => {
            pack_alpha(st.ep[0], st.ep[1], &st.ix[..16], &mut out[..8]);
            pack_colour(&st.ep[2..8], &st.ix[16..], &mut out[8..]);
        }
    }
}

pub(crate) fn assemble(rec: &Records, t: &Tables, out: &mut [u8]) {
    let layout = t.layout;
    let block_bytes = layout.mode.block_bytes();
    let mut ring = [State::default(); 256];
    for (k, st) in t.dictionary.iter().enumerate() {
        ring[255 - k] = *st;
    }
    let zero = State::default();
    let (ne, ni) = (layout.endpoints(), layout.indices());
    for (i, block) in out.chunks_exact_mut(block_bytes).enumerate() {
        let (er, xr, mut st) = record(layout, rec, i, t);
        let e = if er == 0 {
            &zero
        } else {
            &ring[i.wrapping_sub(er) & 255]
        };
        for k in 0..ne {
            st.ep[k] = st.ep[k].wrapping_add(e.ep[k]) & (0xFF >> (8 - layout.ep_bits[k]));
        }
        let x = if xr == 0 {
            &zero
        } else {
            &ring[i.wrapping_sub(xr) & 255]
        };
        for p in 0..ni {
            st.ix[p] = (st.ix[p] + x.ix[p]) & ((1 << layout.ix_bits(p)) - 1);
        }
        pack(layout, &st, block);
        ring[i & 255] = st;
    }
}
