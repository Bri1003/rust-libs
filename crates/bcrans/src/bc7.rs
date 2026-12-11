//! BC7: lane symbols to blocks.
//!
//! Sixteen lanes, two symbols (E, O) per lane and block:
//!
//! | lane | content |
//! |---|---|
//! | 0, 1 | the two references (see [`crate::format`]) |
//! | 2-5 | subset 0 endpoint residuals R, G, B, A (E = endpoint 0, O = endpoint 1) |
//! | 6-9 | subset 1 R, G, B, A; in modes 4 and 5 lanes 6, 7, 8 are rows 0-2 of the second index set |
//! | 10 | subset 2 R; in modes 4 and 5 row 3 of the second index set |
//! | 5, 9 | in the three-subset modes (0, 2): subset 2 G and B instead of alpha |
//! | 11-14 | rows 0-3 of the first index set |
//! | 15 | the control code: mode, partition, rotation, index selection |
//!
//! **State.** A block's state is its subset count, its endpoints as 8-bit
//! values aligned to the top bit (per subset R0 R1 G0 G1 B0 B1 A0 A1, in the
//! channel order after undoing the rotation) and two sets of 16 indices as
//! 4-bit values aligned to the top bit.
//!
//! **Endpoints.** A field of `p` bits is `(reference >> (8 - p)) + residual`
//! modulo `2^p`, stored back shifted. `p` is the mode's width for the channel;
//! the modes with p-bits carry the p-bit as the lowest bit of red, which is one
//! bit wider, and a rotation swaps the widths of alpha and the rotated channel.
//! A subset the reference does not have is predicted from the reference's
//! subset 0. Channels and subsets the mode lacks are zero.
//!
//! **Indices.** An index symbol holds two pixels: its even bits and its odd
//! bits are two zigzag residuals. E covers columns 0-1 of the row, O columns
//! 2-3; the odd-bit residual is the left pixel in rows 0-2 and the right pixel
//! in row 3. An index of `b` bits is `(reference >> (4 - b)) + residual` modulo
//! `2^b`. A set the mode lacks is zero (every mode but 4 and 5 has no second
//! set). The anchor indices are written without their top bit.
//!
//! The block layouts are Microsoft's public BC7 format.

use crate::{
    error::Error,
    format::{self, Records},
};

/// Subsets per mode.
const SUBSETS: [u8; 8] = [3, 2, 3, 2, 1, 1, 1, 2];
/// Endpoint bits of R, G, B, A per mode, without p-bits.
const CHANNEL_BITS: [[u8; 4]; 8] = [
    [4, 4, 4, 0],
    [6, 6, 6, 0],
    [5, 5, 5, 0],
    [7, 7, 7, 0],
    [5, 5, 5, 6],
    [7, 7, 7, 8],
    [7, 7, 7, 7],
    [5, 5, 5, 5],
];
/// Index bits of the first and second set per mode.
const INDEX_BITS: [[u8; 2]; 8] = [
    [3, 0],
    [3, 0],
    [2, 0],
    [2, 0],
    [3, 2],
    [2, 2],
    [4, 0],
    [2, 0],
];
/// Partition bits per mode.
const PARTITION_BITS: [u8; 8] = [4, 6, 6, 6, 0, 0, 0, 6];

/// The anchor pixel of the second subset of the two-subset partitions.
const ANCHOR_2: [u8; 64] = [
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2, 8, 2, 2, 8, 8, 15, 2, 8,
    2, 2, 8, 8, 2, 2, 15, 15, 6, 8, 2, 8, 15, 15, 2, 8, 2, 2, 2, 15, 15, 6, 6, 2, 6, 8, 15, 15, 2,
    2, 15, 15, 15, 15, 15, 2, 2, 15,
];
/// The anchor pixel of the second subset of the three-subset partitions.
const ANCHOR_3A: [u8; 64] = [
    3, 3, 15, 15, 8, 3, 15, 15, 8, 8, 6, 6, 6, 5, 3, 3, 3, 3, 8, 15, 3, 3, 6, 10, 5, 8, 8, 6, 8, 5,
    15, 15, 8, 15, 3, 5, 6, 10, 8, 15, 15, 3, 15, 5, 15, 15, 15, 15, 3, 15, 5, 5, 5, 8, 5, 10, 5,
    10, 8, 13, 15, 12, 3, 3,
];
/// The anchor pixel of the third subset of the three-subset partitions.
const ANCHOR_3B: [u8; 64] = [
    15, 8, 8, 3, 15, 15, 3, 8, 15, 15, 15, 15, 15, 15, 15, 8, 15, 8, 15, 3, 15, 8, 15, 8, 3, 15, 6,
    10, 15, 15, 10, 8, 15, 3, 15, 10, 10, 8, 9, 10, 6, 15, 8, 15, 3, 6, 6, 8, 15, 3, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 3, 15, 15, 8,
];

/// The lanes of the four rows of each index set.
const INDEX_LANES: [[usize; 4]; 2] = [[11, 12, 13, 14], [6, 7, 8, 10]];

/// What a control code selects.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Control {
    pub(crate) mode: u8,
    pub(crate) partition: u8,
    pub(crate) rotation: u8,
    pub(crate) index_selection: u8,
}

impl Control {
    fn subsets(self) -> usize {
        usize::from(SUBSETS[usize::from(self.mode)])
    }

    /// The modes whose endpoints end in a p-bit.
    fn has_pbits(self) -> bool {
        matches!(self.mode, 0 | 1 | 3 | 6 | 7)
    }

    /// Bits of the state's R, G, B, A fields: the p-bit widens red, a rotation
    /// swaps alpha's width with the rotated channel's.
    fn precision(self) -> [u8; 4] {
        let mut p = CHANNEL_BITS[usize::from(self.mode)];
        if self.rotation != 0 {
            p.swap(3, usize::from(self.rotation) - 1);
        } else if self.has_pbits() {
            p[0] += 1;
        }
        p
    }

    /// The pixels whose index has no top bit stored.
    fn anchors(self) -> u16 {
        let part = usize::from(self.partition & 63);
        match self.subsets() {
            2 => 1 | 1 << ANCHOR_2[part],
            3 => 1 | 1 << ANCHOR_3A[part] | 1 << ANCHOR_3B[part],
            _ => 1,
        }
    }

    /// The control as the table file stores it: mode in bits 0-2, rotation in
    /// 3-4, index selection in 5, the subset count in 6-7, the partition above.
    fn word(self) -> u16 {
        u16::from(self.mode)
            | u16::from(self.rotation) << 3
            | u16::from(self.index_selection) << 5
            | (self.subsets() as u16) << 6
            | u16::from(self.partition) << 8
    }

    /// The control of a table file word; `None` for a word no BC7 header has.
    pub(crate) fn from_word(w: u16) -> Option<Control> {
        let c = Control {
            mode: (w & 7) as u8,
            partition: (w >> 8) as u8,
            rotation: (w >> 3 & 3) as u8,
            index_selection: (w >> 5 & 1) as u8,
        };
        let valid = c.partition >> PARTITION_BITS[usize::from(c.mode)] == 0
            && (c.rotation == 0 || matches!(c.mode, 4 | 5))
            && (c.index_selection == 0 || c.mode == 4);
        (valid && c.word() == w).then_some(c)
    }
}

/// One block's state, or a dictionary entry.
#[derive(Clone, Copy, Default)]
pub(crate) struct State {
    pub(crate) subsets: u8,
    /// Per subset: R0 R1 G0 G1 B0 B1 A0 A1, top-aligned.
    pub(crate) ep: [[u8; 8]; 3],
    /// Two index sets, 4 bits, top-aligned.
    pub(crate) ix: [[u8; 16]; 2],
}

/// The constant tables of BC7.
pub(crate) struct Tables {
    /// Control code to control; `None` for the codes the format does not use.
    pub(crate) control: Vec<Option<Control>>,
    /// Dictionary entry k stands for the block -1 - k.
    pub(crate) dictionary: Vec<State>,
}

/// The control code of a block: lane 15's E in its low 5 bits, O's 4 above.
#[inline]
fn control_code(e: u8, o: u8) -> usize {
    usize::from(o & 15) << 5 | usize::from(e & 31)
}

/// Checks that every block's control exists, before anything is written.
pub(crate) fn validate(rec: &Records, t: &Tables) -> Result<(), Error> {
    for block in 0..rec.elements() / 2 {
        let (e, o) = (rec.element(2 * block)[15], rec.element(2 * block + 1)[15]);
        if o & 16 != 0 || t.control[control_code(e, o)].is_none() {
            return Err(Error::Control { block });
        }
    }
    Ok(())
}

/// The lane that holds the residuals of endpoint row `row`, channel `ch`.
fn endpoint_lane(subsets: usize, row: usize, ch: usize) -> Option<usize> {
    match (row, ch) {
        (0 | 1, 3) if subsets == 3 => None,
        (0, c) => Some(2 + c),
        (1, c) => Some(6 + c),
        (2, 0) => Some(10),
        (2, 1) if subsets == 3 => Some(5),
        (2, 2) if subsets == 3 => Some(9),
        _ => None,
    }
}

/// The residual a 4-bit index symbol half carries, as a top-aligned nibble.
fn index_residual(code: u8, bits: u32) -> u8 {
    ((format::unzigzag(code) << (4 - bits)) & 0xF) as u8
}

/// Rebuilds the blocks of `out`. Every control must exist (see [`validate`]).
pub(crate) fn assemble(rec: &Records, t: &Tables, out: &mut [u8]) {
    let mut ring = [State::default(); 256];
    for (k, st) in t.dictionary.iter().enumerate() {
        ring[255 - k] = *st;
    }
    let zero = State::default();
    for (i, block) in out.chunks_exact_mut(16).enumerate() {
        let (even, odd) = (rec.element(2 * i), rec.element(2 * i + 1));
        let eo = |lane: usize, h: usize| if h == 0 { even[lane] } else { odd[lane] };
        let (er, xr) = format::references(
            format::interleave(eo(0, 0), eo(0, 1)),
            format::interleave(eo(1, 0), eo(1, 1)),
        );
        let c = t.control[control_code(eo(15, 0), eo(15, 1))].expect("validated");
        let e = if er == 0 {
            &zero
        } else {
            &ring[i.wrapping_sub(er) & 255]
        };
        let x = if xr == 0 {
            &zero
        } else {
            &ring[i.wrapping_sub(xr) & 255]
        };
        let subsets = c.subsets();
        let prec = c.precision();
        let mut st = State {
            subsets: subsets as u8,
            ..State::default()
        };
        let common = subsets.min(usize::from(e.subsets));
        for row in 0..subsets {
            let from = if row < common { row } else { 0 };
            for (ch, &p) in prec.iter().enumerate() {
                if p == 0 {
                    continue;
                }
                let shift = 8 - u32::from(p);
                let lane = endpoint_lane(subsets, row, ch);
                for end in 0..2 {
                    let col = 2 * ch + end;
                    let base = e.ep[from][col] & (0xFF << shift);
                    let res =
                        lane.map_or(0, |lane| (format::unzigzag(eo(lane, end)) << shift) as u8);
                    st.ep[row][col] = base.wrapping_add(res);
                }
            }
        }
        for set in 0..2 {
            let b = u32::from(INDEX_BITS[usize::from(c.mode)][set]);
            if b == 0 {
                continue;
            }
            let keep = (0xF << (4 - b)) & 0xF;
            for (row, &lane) in INDEX_LANES[set].iter().enumerate() {
                for half in 0..2 {
                    let (even, odd) = format::deinterleave(eo(lane, half));
                    let (left, right) = if row < 3 { (odd, even) } else { (even, odd) };
                    for (h, code) in [left, right].into_iter().enumerate() {
                        let p = 4 * row + 2 * half + h;
                        let base = x.ix[set][p] & keep;
                        st.ix[set][p] = base.wrapping_add(index_residual(code, b)) & 0xF;
                    }
                }
            }
        }
        pack(c, &st, block);
        ring[i & 255] = st;
    }
}

/// Little-endian bit writer for one 128-bit block.
struct Bits {
    v: u128,
    at: u32,
}

impl Bits {
    fn put(&mut self, value: u32, n: u32) {
        if n > 0 && self.at < 128 {
            self.v |= (u128::from(value) & ((1u128 << n) - 1)) << self.at;
        }
        self.at += n;
    }
}

/// The channel each stored position holds: a rotation swaps alpha with one.
fn channel_order(rotation: u8) -> [usize; 4] {
    let mut o = [0, 1, 2, 3];
    if rotation != 0 {
        o.swap(3, usize::from(rotation) - 1);
    }
    o
}

/// A state as BC7 block bytes.
fn pack(c: Control, st: &State, out: &mut [u8]) {
    let mode = u32::from(c.mode);
    let subsets = c.subsets();
    let prec = c.precision();
    let mut w = Bits { v: 0, at: 0 };
    w.put(1 << mode, mode + 1);
    w.put(
        u32::from(c.partition),
        u32::from(PARTITION_BITS[usize::from(c.mode)]),
    );
    if mode == 4 || mode == 5 {
        w.put(u32::from(c.rotation), 2);
    }
    if mode == 4 {
        w.put(u32::from(c.index_selection), 1);
    }
    let field = |row: usize, col: usize, p: u8| u32::from(st.ep[row][col] >> (8 - p));
    for ch in channel_order(c.rotation) {
        let p = prec[ch];
        if p == 0 {
            continue;
        }
        // Red's lowest bit is the p-bit, written after the colours.
        let drop = u32::from(ch == 0 && c.has_pbits());
        for e in 0..2 * subsets {
            w.put(field(e / 2, 2 * ch + e % 2, p) >> drop, u32::from(p) - drop);
        }
    }
    if mode == 1 {
        // One p-bit shared by the two endpoints of a subset.
        for row in 0..subsets {
            w.put(field(row, 0, prec[0]) & 1, 1);
        }
    } else if c.has_pbits() {
        for e in 0..2 * subsets {
            w.put(field(e / 2, e % 2, prec[0]) & 1, 1);
        }
    }
    let anchors = c.anchors();
    let bits = INDEX_BITS[usize::from(c.mode)];
    let mut set = |s: usize| {
        let b = u32::from(bits[s]);
        for p in 0..16 {
            let anchor = u32::from(anchors >> p & 1);
            w.put(u32::from(st.ix[s][p] >> (4 - b)), b - anchor);
        }
    };
    match mode {
        4 => {
            set(1);
            set(0);
        }
        5 => {
            set(0);
            set(1);
        }
        _ => set(0),
    }
    out[..16].copy_from_slice(&w.v.to_le_bytes());
}
