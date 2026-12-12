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

/// What a block's control fixes, worked out once per control code: which
/// lanes the endpoint bytes come from, the masks of the prediction, and where
/// every field lands in the block.
#[derive(Clone, Default)]
struct Plan {
    subsets: u8,
    /// Per row: the bytes of the reference's endpoints the block builds on.
    ep_mask: [u64; 3],
    /// Per row: the endpoint bytes that get a residual.
    ep: [[EpField; 8]; 3],
    ep_count: [u8; 3],
    /// Bits of the two index sets, 0 for a set the mode lacks.
    ix_bits: [u8; 2],
    /// Per set: the bits of the reference's indices the block builds on.
    ix_keep: [u128; 2],
    /// The bits the mode, partition, rotation and index selection write.
    header: u128,
    /// The endpoint and p-bit fields of the state, in the block.
    puts: Vec<Put>,
    /// Per index set: the bit of the block its indices start at, and where in
    /// the set's packed bits each anchor's dropped top bit is, from the last
    /// pixel back.
    ix_dst: [u8; 2],
    ix_cuts: [[u8; 3]; 2],
}

/// An endpoint byte of a row and the lane symbol that moves it.
#[derive(Clone, Copy, Default)]
struct EpField {
    col: u8,
    lane: u8,
    /// 0 for the E symbol, 1 for O.
    end: u8,
    shift: u8,
}

/// Bits of the state in the block: endpoint byte `src` (24 of them) shifted
/// right by `sh`, masked, at bit `dst`.
#[derive(Clone, Copy, Default)]
struct Put {
    src: u8,
    sh: u8,
    mask: u8,
    dst: u8,
}

impl Plan {
    fn new(c: Control) -> Plan {
        let mode = usize::from(c.mode);
        let subsets = c.subsets();
        let prec = c.precision();
        let mut plan = Plan {
            subsets: subsets as u8,
            ..Plan::default()
        };
        for row in 0..subsets {
            for (ch, &p) in prec.iter().enumerate() {
                if p == 0 {
                    continue;
                }
                let shift = 8 - u32::from(p);
                for end in 0..2 {
                    let col = 2 * ch + end;
                    plan.ep_mask[row] |= u64::from(0xFFu8 << shift) << (8 * col);
                    if let Some(lane) = endpoint_lane(subsets, row, ch) {
                        plan.ep[row][usize::from(plan.ep_count[row])] = EpField {
                            col: col as u8,
                            lane: lane as u8,
                            end: end as u8,
                            shift: shift as u8,
                        };
                        plan.ep_count[row] += 1;
                    }
                }
            }
        }
        let bits = INDEX_BITS[mode];
        for (set, &b) in bits.iter().enumerate() {
            if b != 0 {
                let keep = (0xF << (4 - b)) & 0xF;
                plan.ix_bits[set] = b;
                plan.ix_keep[set] = u128::from_le_bytes([keep; 16]);
            }
        }

        // Where the fields go, in the order the format writes them.
        let mut at = 0u32;
        let mut put_const = |plan: &mut Plan, value: u32, n: u32| {
            plan.header |= (u128::from(value) & ((1u128 << n) - 1)) << at;
            at += n;
        };
        put_const(&mut plan, 1 << mode, mode as u32 + 1);
        put_const(
            &mut plan,
            u32::from(c.partition),
            u32::from(PARTITION_BITS[mode]),
        );
        if mode == 4 || mode == 5 {
            put_const(&mut plan, u32::from(c.rotation), 2);
        }
        if mode == 4 {
            put_const(&mut plan, u32::from(c.index_selection), 1);
        }
        let mut put = |plan: &mut Plan, src: usize, sh: u32, n: u32| {
            if n > 0 && at < 128 {
                plan.puts.push(Put {
                    src: src as u8,
                    sh: sh as u8,
                    mask: ((1u32 << n) - 1) as u8,
                    dst: at as u8,
                });
            }
            at += n;
        };
        for ch in channel_order(c.rotation) {
            let p = u32::from(prec[ch]);
            if p == 0 {
                continue;
            }
            // Red's lowest bit is the p-bit, written after the colours.
            let drop = u32::from(ch == 0 && c.has_pbits());
            for e in 0..2 * subsets {
                put(
                    &mut plan,
                    e / 2 * 8 + 2 * ch + e % 2,
                    8 - p + drop,
                    p - drop,
                );
            }
        }
        let p0 = u32::from(prec[0]);
        if mode == 1 {
            // One p-bit shared by the two endpoints of a subset.
            for row in 0..subsets {
                put(&mut plan, row * 8, 8 - p0, 1);
            }
        } else if c.has_pbits() {
            for e in 0..2 * subsets {
                put(&mut plan, e / 2 * 8 + e % 2, 8 - p0, 1);
            }
        }
        let anchors = c.anchors();
        let mut set = |plan: &mut Plan, s: usize| {
            let b = u32::from(bits[s]);
            plan.ix_dst[s] = at as u8;
            let cuts = (0..16).rev().filter(|p| anchors >> p & 1 != 0);
            for (k, p) in cuts.enumerate() {
                plan.ix_cuts[s][k] = (b * p + b - 1) as u8;
            }
            at += 16 * b - anchors.count_ones();
        };
        match mode {
            4 => {
                set(&mut plan, 1);
                set(&mut plan, 0);
            }
            5 => {
                set(&mut plan, 0);
                set(&mut plan, 1);
            }
            _ => set(&mut plan, 0),
        }
        plan
    }
}

/// The constant tables of BC7.
pub(crate) struct Tables {
    /// Control code to control; `None` for the codes the format does not use.
    control: Vec<Option<Control>>,
    plans: Vec<Plan>,
    /// Dictionary entry k stands for the block -1 - k.
    dictionary: Vec<State>,
}

impl Tables {
    pub(crate) fn new(control: Vec<Option<Control>>, dictionary: Vec<State>) -> Tables {
        let plans = control
            .iter()
            .map(|c| c.map_or_else(Plan::default, Plan::new))
            .collect();
        Tables {
            control,
            plans,
            dictionary,
        }
    }
}

/// The residual of an endpoint byte for each lane symbol: the zigzag value
/// at the position of the field's lowest bit.
const EP_LUT: [[u8; 256]; 8] = {
    let mut t = [[0u8; 256]; 8];
    let mut shift = 0;
    while shift < 8 {
        let mut v = 0;
        while v < 256 {
            t[shift][v] = (format::unzigzag(v as u8) << shift) as u8;
            v += 1;
        }
        shift += 1;
    }
    t
};

const fn ix_residual(code: usize, bi: usize) -> u16 {
    ((format::unzigzag(code as u8) << (2 - bi)) & 0xF) as u16
}

/// The two residuals of an index symbol, left pixel in the low byte, for
/// indices of 2, 3 and 4 bits, and for the rows 0-2 and the row 3.
const IX_LUT: [[[u16; 256]; 2]; 3] = {
    let mut t = [[[0u16; 256]; 2]; 3];
    let mut bi = 0;
    while bi < 3 {
        let mut row3 = 0;
        while row3 < 2 {
            let mut sym = 0;
            while sym < 256 {
                let (mut even, mut odd) = (0usize, 0usize);
                let mut i = 0;
                while i < 4 {
                    even |= (sym >> (2 * i) & 1) << i;
                    odd |= (sym >> (2 * i + 1) & 1) << i;
                    i += 1;
                }
                let (left, right) = if row3 == 0 { (odd, even) } else { (even, odd) };
                t[bi][row3][sym] = ix_residual(left, bi) | ix_residual(right, bi) << 8;
                sym += 1;
            }
            row3 += 1;
        }
        bi += 1;
    }
    t
};

/// Bytewise addition modulo 256.
#[inline]
fn add_bytes(a: u64, b: u64) -> u64 {
    const LOW: u64 = 0x7F7F_7F7F_7F7F_7F7F;
    ((a & LOW) + (b & LOW)) ^ ((a ^ b) & !LOW)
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

/// The channel each stored position holds: a rotation swaps alpha with one.
fn channel_order(rotation: u8) -> [usize; 4] {
    let mut o = [0, 1, 2, 3];
    if rotation != 0 {
        o.swap(3, usize::from(rotation) - 1);
    }
    o
}

/// Rebuilds the blocks of `out`. Every control must exist (see [`validate`]).
pub(crate) fn assemble(rec: &Records, t: &Tables, out: &mut [u8]) {
    let mut ring = [State::default(); 256];
    for (k, st) in t.dictionary.iter().enumerate() {
        ring[255 - k] = *st;
    }
    let zero = State::default();
    for (i, block) in out.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let (even, odd) = (rec.element(2 * i), rec.element(2 * i + 1));
        let (er, xr) = format::references(
            format::interleave(even[0], odd[0]),
            format::interleave(even[1], odd[1]),
        );
        let plan = &t.plans[control_code(even[15], odd[15])];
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
        let subsets = usize::from(plan.subsets);
        let common = subsets.min(usize::from(e.subsets));
        let mut st = State {
            subsets: plan.subsets,
            ..State::default()
        };
        for row in 0..subsets {
            // A subset the reference lacks is predicted from its subset 0.
            let from = if row < common { row } else { 0 };
            let mut res = 0u64;
            for f in &plan.ep[row][..usize::from(plan.ep_count[row])] {
                let lane = usize::from(f.lane);
                let sym = if f.end == 0 { even[lane] } else { odd[lane] };
                res |= u64::from(EP_LUT[usize::from(f.shift)][usize::from(sym)])
                    << (8 * u32::from(f.col));
            }
            let base = u64::from_le_bytes(e.ep[from]) & plan.ep_mask[row];
            st.ep[row] = add_bytes(base, res).to_le_bytes();
        }
        for (set, lanes) in INDEX_LANES.iter().enumerate() {
            let b = usize::from(plan.ix_bits[set]);
            if b == 0 {
                continue;
            }
            let lut = &IX_LUT[b - 2];
            let mut res = [0u16; 8];
            for (row, &lane) in lanes.iter().enumerate() {
                let lut = &lut[usize::from(row == 3)];
                res[2 * row] = lut[usize::from(even[lane])];
                res[2 * row + 1] = lut[usize::from(odd[lane])];
            }
            let res =
                u128::from_le_bytes(std::array::from_fn(|k| (res[k / 2] >> (8 * (k % 2))) as u8));
            let base = u128::from_le_bytes(x.ix[set]) & plan.ix_keep[set];
            st.ix[set] = ((base + res) & NIBBLES).to_le_bytes();
        }
        pack(plan, &st, block);
        ring[i & 255] = st;
    }
}

/// The low four bits of every byte.
const NIBBLES: u128 = u128::from_le_bytes([0x0F; 16]);

/// Eight values of `b` bits, a byte each, as `8 * b` contiguous bits: the
/// values of the neighbours are merged in pairs, then pairs of pairs, and so on.
#[inline]
fn squeeze(v: u64, b: u32) -> u64 {
    let v = (v | v >> (8 - b)) & (((1 << (2 * b)) - 1) * 0x0001_0001_0001_0001);
    let v = (v | v >> (16 - 2 * b)) & (((1 << (4 * b)) - 1) * 0x0000_0001_0000_0001);
    (v | v >> (32 - 4 * b)) & ((1 << (8 * b)) - 1)
}

/// The bits of an index set of `b` bits an index: its top-aligned nibbles as
/// bytes of `b` bits, squeezed together, less the top bit of each anchor
/// (`cuts`, from the last one back).
#[inline]
fn pack_indices(ix: &[u8; 16], b: u32, cuts: &[u8]) -> u64 {
    let keep = ((1 << b) - 1) * 0x0101_0101_0101_0101;
    let half = |at: usize| {
        let v = u64::from_le_bytes(ix[at..at + 8].try_into().expect("8 bytes"));
        squeeze(v >> (4 - b) & keep, b)
    };
    let mut bits = half(0) | half(8) << (8 * b);
    for &cut in cuts {
        let low = (1u64 << cut) - 1;
        bits = bits & low | bits >> (cut + 1) << cut;
    }
    bits
}

/// A state as BC7 block bytes.
#[inline]
fn pack(plan: &Plan, st: &State, out: &mut [u8]) {
    let ep = st.ep.as_flattened();
    let mut v = plan.header;
    for p in &plan.puts {
        v |= u128::from((ep[usize::from(p.src)] >> p.sh) & p.mask) << p.dst;
    }
    for set in 0..2 {
        let b = u32::from(plan.ix_bits[set]);
        if b != 0 {
            let cuts = &plan.ix_cuts[set][..usize::from(plan.subsets)];
            v |= u128::from(pack_indices(&st.ix[set], b, cuts)) << plan.ix_dst[set];
        }
    }
    out[..16].copy_from_slice(&v.to_le_bytes());
}

#[cfg(test)]
mod reference {
    //! The straightforward rebuild, field by field, that `assemble` is held to.
    use super::*;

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
        for (i, block) in out.as_chunks_mut::<16>().0.iter_mut().enumerate() {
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
            for (row, ep) in st.ep.iter_mut().enumerate().take(subsets) {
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
                        ep[col] = base.wrapping_add(res);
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
            for (p, &index) in st.ix[s].iter().enumerate() {
                let anchor = u32::from(anchors >> p & 1);
                w.put(u32::from(index >> (4 - b)), b - anchor);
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
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    /// Every control a BC7 header can hold, on the codes from 0 up.
    fn all_controls() -> Vec<Option<Control>> {
        let mut control = Vec::new();
        for mode in 0..8u8 {
            for partition in 0..1u16 << PARTITION_BITS[usize::from(mode)] {
                for rotation in 0..4 {
                    for index_selection in 0..2 {
                        let c = Control {
                            mode,
                            partition: partition as u8,
                            rotation,
                            index_selection,
                        };
                        if Control::from_word(c.word()) == Some(c) {
                            control.push(Some(c));
                        }
                    }
                }
            }
        }
        control.resize(512, None);
        control
    }

    fn random_state(r: &mut Rng) -> State {
        State {
            subsets: 1 + (r.next() % 3) as u8,
            ep: std::array::from_fn(|_| std::array::from_fn(|_| r.next() as u8)),
            ix: std::array::from_fn(|_| std::array::from_fn(|_| r.next() as u8 & 0xF)),
        }
    }

    #[test]
    fn the_plans_rebuild_what_the_field_by_field_code_does() {
        let controls = all_controls();
        assert_eq!(controls.iter().flatten().count(), 285);
        let mut r = Rng(0x9E37_79B9_7F4A_7C15);
        for round in 0..6 {
            let dictionary = (0..255).map(|_| random_state(&mut r)).collect();
            let t = Tables::new(controls.clone(), dictionary);
            let blocks = 3000;
            let mut data = vec![0u8; blocks * 32];
            for b in data.iter_mut() {
                *b = r.next() as u8;
            }
            for block in 0..blocks {
                // References that reach the zero state, the chunk and the dictionary.
                let code = (r.next() % 285) as usize;
                data[block * 32 + 15] = (code & 31) as u8;
                data[block * 32 + 16 + 15] = (code >> 5) as u8;
                if round % 2 == 1 {
                    for lane in 0..2 {
                        data[block * 32 + lane] &= 0x0F;
                        data[block * 32 + 16 + lane] &= 0x03;
                    }
                }
            }
            let rec = Records::new(&data);
            let (mut fast, mut slow) = (vec![0u8; blocks * 16], vec![0u8; blocks * 16]);
            assemble(&rec, &t, &mut fast);
            reference::assemble(&rec, &t, &mut slow);
            let first = fast.iter().zip(&slow).position(|(a, b)| a != b);
            assert!(
                first.is_none(),
                "round {round}: block {:?} differs",
                first.map(|k| k / 16)
            );
        }
    }
}
