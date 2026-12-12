//! The rebuild in vectors of 32 bytes, without a branch on a block's mode: what
//! the mode does to the fields comes from a table, and so does the place of every
//! bit of them in the block.

use super::{
    super::{
        Ring,
        layout::{header, sources},
        pixels::{Anchors, Indices},
    },
    Control, MODES, REGIONS, ZERO, endpoint_byte,
};
use crate::{
    format,
    simd::{Bytes, Half, Task, Wide},
};

/// 32 bits of a block: the byte of the state that holds each, as a shuffle of its
/// first 16 bytes and one of the next, and its bit there.
#[derive(Clone)]
struct Bits {
    first: Bytes,
    second: Bytes,
    bit: Bytes,
}

impl Bits {
    /// Leaves out the bits from byte 32 of the state on.
    fn new(from: &[(u8, u8); 32]) -> Bits {
        let within = |start: u8| {
            Bytes(from.map(|(byte, _)| match byte.wrapping_sub(start) {
                at @ 0..16 => at,
                _ => 0x80,
            }))
        };
        Bits {
            first: within(0),
            second: within(16),
            bit: Bytes(from.map(|(_, bit)| 1 << bit)),
        }
    }

    /// The bits, from the halves of the endpoints twice each.
    ///
    /// # Safety
    ///
    /// The CPU has the instructions of `W`.
    #[inline(always)]
    unsafe fn of<W: Wide>(&self, first: W, second: W) -> u32 {
        // SAFETY: the caller's.
        unsafe {
            let first = first.shuffle(W::of(&self.first));
            let bytes = first.or(second.shuffle(W::of(&self.second)));
            let bit = W::of(&self.bit);
            bytes.and(bit).equal_bytes(bit).tops()
        }
    }
}

struct Mode {
    /// The endpoints: what aligns a residual to the top, the bits that count of
    /// the sum, and the copies a mode with one region leaves, shuffle and factor.
    align: Bytes,
    keep: Bytes,
    copy: Bytes,
    up: Bytes,
    /// Their place in the block, which has 82 bits of header and endpoints.
    bits: [Bits; 3],
    indices: Indices,
    header: u64,
}

struct Region {
    anchors: Anchors,
    header: u64,
}

pub(super) struct Tables {
    modes: Vec<Mode>,
    /// Those of the partitions, and the one of the modes without.
    regions: Vec<Region>,
}

impl Mode {
    fn new(mode: usize) -> Mode {
        let c = Control { mode, partition: 0 };
        let fields = |f: &dyn Fn(usize, usize) -> u16| {
            Bytes::of_halves(std::array::from_fn(|k| {
                if k < 12 { f(k / 4, k % 4) } else { 0 }
            }))
        };
        let copies = c.copies();
        let sources = sources(&c.fields(), ZERO);
        let mut copy = [0x80; 32];
        for k in 0..24 {
            copy[k] = (endpoint_byte(k / 8, copies[k / 8][k % 8 / 2].0) % 16 + k % 2) as u8;
        }
        let bits = c.index_bits();
        Mode {
            align: fields(&|c_, e| 1 << (16 - c.endpoint_bits(c_, e))),
            keep: fields(&|c_, e| !0 << (16 - c.endpoint_bits(c_, e))),
            copy: Bytes(copy),
            up: fields(&|c_, e| 1 << copies[c_][e].1),
            bits: std::array::from_fn(|k| {
                Bits::new(sources[32 * k..][..32].try_into().expect("32 bits"))
            }),
            indices: Indices::new([bits, 0], [128 - 16 * bits, 0]),
            header: header(&c.fields())[0],
        }
    }
}

impl Tables {
    pub(super) fn new() -> Tables {
        let region = |c: Control| Region {
            anchors: Anchors::new([c.index_bits(), 0], [c.anchors(), 0]),
            header: header(&c.fields())[1],
        };
        let partitions = (0..REGIONS).map(|partition| Control { mode: 0, partition });
        let none = Control {
            mode: 10,
            partition: 0,
        };
        Tables {
            modes: (0..MODES).map(Mode::new).collect(),
            regions: partitions.chain([none]).map(region).collect(),
        }
    }
}

/// The symbols of E and of O in the endpoints: those that interleave in both
/// bytes of their field, the others in the low one.
static SYMBOLS: [Bytes; 2] = [
    Bytes::each(
        [2, 2, 5, 5, 8, -1, -1, -1, 3, 3, 6, 6, 9, -1, -1, -1],
        [4, 4, 7, 7, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    ),
    Bytes::each(
        [2, 2, 5, 5, -1, -1, 8, -1, 3, 3, 6, 6, -1, -1, 9, -1],
        [4, 4, 7, 7, -1, -1, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    ),
];

/// Of those that interleave, the low four bits are for the low byte and the high
/// four for the high byte.
static LOW: Bytes = Bytes::twice([15, 0, 15, 0, 0, 0, 0, 0, 15, 0, 15, 0, 0, 0, 0, 0]);
static HIGH: Bytes = Bytes::twice([0, 15, 0, 15, 0, 0, 0, 0, 0, 15, 0, 15, 0, 0, 0, 0]);
static WHOLE: Bytes = Bytes::twice([0, 0, 0, 0, -1, 0, -1, 0, 0, 0, 0, 0, -1, 0, -1, 0]);

/// The four bits of a symbol of E, and of one of O, in a byte of their field.
static SPREAD: [Bytes; 2] = {
    let mut t = [[0; 32]; 2];
    let mut k = 0;
    while k < 32 {
        t[0][k] = format::interleave(k as u8, 0);
        t[1][k] = format::interleave(0, k as u8);
        k += 1;
    }
    [Bytes(t[0]), Bytes(t[1])]
};

/// The top bits of the fields.
static TOPS: Bytes = Bytes::each(
    [
        0, -128, 0, -128, 0, -128, 0, -128, 0, -128, 0, -128, 0, -128, 0, -128,
    ],
    [0, -128, 0, -128, 0, -128, 0, -128, 0, 0, 0, 0, 0, 0, 0, 0],
);

/// The residuals of the endpoints, not aligned.
///
/// # Safety
///
/// The CPU has the instructions of `W`.
#[inline(always)]
unsafe fn residuals<W: Wide>([e, o]: &[[u8; 16]; 2]) -> W {
    // SAFETY: the caller's.
    unsafe {
        let e = W::splat_16(e).shuffle(W::of(&SYMBOLS[0]));
        let o = W::splat_16(o).shuffle(W::of(&SYMBOLS[1]));
        let (low, high) = (W::of(&LOW), W::of(&HIGH));
        let e_bits = e.and(low).or(e.shift_right_halves::<4>().and(high));
        let o_bits = o.and(low).or(o.shift_right_halves::<4>().and(high));
        let e_bits = W::of(&SPREAD[0]).shuffle(e_bits);
        let o_bits = W::of(&SPREAD[1]).shuffle(o_bits);
        let v = e.or(o).and(W::of(&WHOLE)).or(e_bits).or(o_bits);
        let sign = W::splat(0).sub_halves(v.and(W::splat_halves(1)));
        v.shift_right_halves::<1>().xor(sign)
    }
}

/// The blocks of `records`, whose controls were checked; the first is block
/// `first` of the chunk and goes first in `out`.
pub(super) struct Blocks<'a> {
    pub(super) records: &'a [[[u8; 16]; 2]],
    pub(super) first: usize,
    pub(super) ring: &'a mut Ring,
    pub(super) tables: &'a Tables,
    pub(super) out: &'a mut [[u8; 16]],
}

impl Task for Blocks<'_> {
    type Output = ();

    #[inline(always)]
    unsafe fn run<W: Wide>(self) {
        let ring = self.ring.slots();
        for (i, (block, record)) in self.out.iter_mut().zip(self.records).enumerate() {
            let i = self.first + i;
            let (er, xr) = format::references_of_pair(record);
            ring[i & 255] = [0; 8];
            let [endpoints, _] = super::super::halves(&ring[i.wrapping_sub(er) & 255]);
            let [_, indices] = super::super::halves(&ring[i.wrapping_sub(xr) & 255]);
            let m = &self.tables.modes[usize::from(record[0][15])];
            let region = match record[0][15] {
                0..10 => &self.tables.regions[usize::from(record[1][15])],
                _ => &self.tables.regions[REGIONS],
            };
            // SAFETY: the caller's.
            unsafe {
                let v = residuals::<W>(record).mul_low(W::of(&m.align));
                let v = W::of_words(endpoints).add_halves(v).and(W::of(&m.keep));
                let endpoints = v.shuffle(W::of(&m.copy)).mul_low(W::of(&m.up));
                let indices = m.indices.next(record, W::of_words(indices));

                let (a, b) = ring[i & 255].split_at_mut(4);
                endpoints.store_words(a.try_into().expect("half a state"));
                indices.store_words(b.try_into().expect("half a state"));

                let v = endpoints.xor(W::of(&TOPS));
                let first = W::join(v.low(), v.low());
                let second = W::join(v.high(), v.high());
                let [b0, b1, b2] = [0, 1, 2].map(|k| &m.bits[k]);
                let low = u64::from(b0.of(first, second)) | u64::from(b1.of(first, second)) << 32;
                let high = u64::from(b2.of(first, second));
                // The indices of the second set are none.
                let v = indices.xor(W::splat(0x80));
                let [index_low, index_high] = m.indices.pack(v, &region.anchors);
                let low = low | m.header | index_low.low().words()[0];
                let high = high | region.header | index_high.low().words()[0];
                *block = (u128::from(high) << 64 | u128::from(low)).to_le_bytes();
            }
        }
    }
}
