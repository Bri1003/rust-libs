//! The rebuild in vectors of 32 bytes, without a branch on a block's mode: the
//! mode's masks, multipliers and shifts come from a table.
//!
//! The fields of the block are packed by joining neighbours: two bytes as 16
//! bits, two of those as 32, two of those as 64.

use super::{
    super::{
        Ring, halves,
        layout::{Field, Layout},
        pixels::{Anchors, Indices, Symbols, index_byte, ones, place, symbols},
    },
    CODES, Control, INDEX_BITS, ZERO, control_code, endpoint_byte, endpoint_symbol,
};
use crate::{
    format,
    simd::{Bytes, Half, Ops, Task, Wide},
};

/// What the blocks of a kind share.
#[derive(Clone)]
struct Kind {
    /// The endpoints: their symbols, the bits of a residual that count and
    /// what aligns them to the top, the bits that count of the reference, and
    /// the copies of subset 0.
    symbols: Symbols,
    residual: Bytes,
    align: Bytes,
    keep: Bytes,
    copy: Bytes,
    /// Their packing: the bits of the fields, what joins two bytes (aligned to
    /// the top), the shift down, what joins 16 bits and then 32, the shift down
    /// and the bits there are.
    field: Bytes,
    join_8: Bytes,
    down_16: Bytes,
    join_16: Bytes,
    join_32: Bytes,
    down_32: Bytes,
    bits: Bytes,
    /// Where each channel goes: shifts for the low half of the block, and up
    /// and down for the high half.
    low: Bytes,
    high: Bytes,
    over: Bytes,
    indices: Indices,
    /// The p-bits: the shift that brings them to the top of red's bytes, those
    /// there are, the shift that closes the gap between them, and where they
    /// go: a rotation, and the bits of each half of the block.
    pbit_top: Bytes,
    pbits: u32,
    pbit_gap: u32,
    pbit_at: u32,
    pbit_halves: [u64; 2],
}

/// What a control code fixes.
#[derive(Clone)]
#[repr(C, align(32))]
struct Code {
    anchors: Anchors,
    header: [u64; 2],
    kind: u16,
    undefined: bool,
}

pub(super) struct Tables {
    kinds: Vec<Kind>,
    codes: Box<[Code; CODES]>,
}

impl Kind {
    fn new(c: Control) -> Kind {
        let subsets = c.subsets();
        let precision = c.precision().map(u32::from);
        let fields = c.fields();
        // The first bit of the block that holds byte `byte` of the state.
        let start = |byte: usize, p_bit: bool| {
            let mut at = 0;
            for f in &fields {
                match *f {
                    Field::Header { bits, .. } => at += bits,
                    Field::State { byte: b, bits, .. } if b == byte && bits != 0 => {
                        if !p_bit || bits == 1 {
                            return at;
                        }
                        at += bits;
                    }
                    Field::State { bits, .. } => at += bits,
                }
            }
            // Nowhere.
            128
        };

        let mut symbols = [None; 32];
        let mut copy = [0x80; 32];
        for (ch, &bits) in precision.iter().enumerate() {
            for subset in 0..3 {
                for end in 0..2 {
                    let byte = endpoint_byte(subset, ch, end);
                    if bits != 0 {
                        symbols[byte] = endpoint_symbol(subsets, subset, ch, end);
                    }
                    let from = if subset < subsets { subset } else { 0 };
                    copy[byte] = (endpoint_byte(from, ch, end) % 16) as u8;
                }
            }
        }
        let channel = |f: &dyn Fn(usize) -> u64| Bytes::of_words(std::array::from_fn(f));
        let halves = |f: &dyn Fn(usize) -> u16| Bytes::of_halves(std::array::from_fn(f));
        let bytes = |v: u64| v * 0x0101_0101_0101_0101;
        let stored: [u32; 4] = std::array::from_fn(|ch| c.stored(ch));
        let places: [[u64; 3]; 4] =
            std::array::from_fn(|ch| place(start(endpoint_byte(0, ch, 0), false)));

        let index_bits = INDEX_BITS[usize::from(c.mode)].map(u32::from);
        // With the top bits of their anchors, the sets would start lower.
        let anchors = [c.anchors().count_ones(), 1];
        let first = [0, 1].map(|set| match index_bits[set] {
            0 => 0,
            _ => start(index_byte(set, 0), false) - anchors[set],
        });

        let pbit = start(endpoint_byte(0, 0, 0), true);
        let pbits = if !c.has_pbits() {
            0
        } else if c.mode == 1 {
            0b101
        } else {
            ones(2 * subsets as u32) as u32
        };
        let placed = u128::from(ones(pbits.count_ones())).unbounded_shl(pbit);
        Kind {
            symbols: Symbols::new(symbols),
            residual: channel(&|ch| bytes(ones(precision[ch]))),
            align: halves(&|k| 1 << (8 - precision[k / 4].max(1))),
            keep: channel(&|ch| bytes(0xFF & !ones(8 - precision[ch]))),
            copy: Bytes(copy),
            field: channel(&|ch| bytes(0xFF & !ones(8 - stored[ch])) & ones(16 * subsets as u32)),
            join_8: halves(&|k| (1u16 << (8 - stored[k / 4])) - 1),
            down_16: channel(&|ch| u64::from(16 - 2 * stored[ch])),
            join_16: halves(&|k| {
                if k % 2 == 0 {
                    1
                } else {
                    1 << (2 * stored[k / 4] % 16)
                }
            }),
            join_32: channel(&|ch| ones(32 - 4 * stored[ch])),
            down_32: channel(&|ch| u64::from(32 - 4 * stored[ch])),
            bits: channel(&|ch| ones(2 * subsets as u32 * stored[ch])),
            low: channel(&|ch| places[ch][0]),
            high: channel(&|ch| places[ch][1]),
            over: channel(&|ch| places[ch][2]),
            indices: Indices::new(index_bits, first),
            pbit_top: Bytes::of_words([u64::from(stored[0]); 4]),
            pbits,
            pbit_gap: if c.mode == 1 { 1 } else { 31 },
            pbit_at: pbit % 64,
            pbit_halves: [placed as u64, (placed >> 64) as u64],
        }
    }
}

impl Code {
    const UNDEFINED: Code = Code {
        anchors: Anchors::NONE,
        header: [0; 2],
        kind: 0,
        undefined: true,
    };

    fn new(c: Control, kind: u16) -> Code {
        Code {
            anchors: Anchors::new(
                INDEX_BITS[usize::from(c.mode)].map(u32::from),
                [c.anchors(), 1],
            ),
            header: Layout::new(&c.fields(), ZERO).header_words(),
            kind,
            undefined: false,
        }
    }
}

impl Tables {
    pub(super) fn new(controls: &[Option<Control>]) -> Tables {
        let (kinds, codes) = super::by_kind(controls, Kind::new, Code::new, || Code::UNDEFINED);
        Tables { kinds, codes }
    }

    pub(super) fn defines(&self, code: usize) -> bool {
        !self.codes[code].undefined
    }
}

static FIRST_OF_TWO: Bytes = {
    let mut b = [0; 32];
    let mut k = 0;
    while k < 32 {
        b[k] = 0xFF;
        k += 2;
    }
    Bytes(b)
};

/// The blocks of `records`, the first of which is block `first` of the chunk and
/// goes first in `out`. Tells whether one had no control: what it left for that
/// block and in `ring` is then of no use.
pub(super) struct Blocks<'a> {
    pub(super) records: &'a [[[u8; 16]; 2]],
    pub(super) first: usize,
    pub(super) ring: &'a mut Ring,
    pub(super) tables: &'a Tables,
    pub(super) out: &'a mut [[u8; 16]],
}

impl Task for Blocks<'_> {
    type Output = bool;

    #[inline(always)]
    unsafe fn run<W: Wide>(self) -> bool {
        let mut undefined = false;
        let ring = self.ring.slots();
        for (i, (block, record)) in self.out.iter_mut().zip(self.records).enumerate() {
            let i = self.first + i;
            let (er, xr) = format::references_of_pair(record);
            ring[i & 255] = [0; 8];
            let [endpoints, _] = halves(&ring[i.wrapping_sub(er) & 255]);
            let [_, indices] = halves(&ring[i.wrapping_sub(xr) & 255]);
            let code = &self.tables.codes[control_code(record)];
            undefined |= code.undefined;
            let k = &self.tables.kinds[usize::from(code.kind)];
            // SAFETY: the caller's.
            unsafe {
                let v = symbols::<W>(record, &k.symbols);
                let magnitude = v.shift_right_halves::<1>().and(W::splat(0x7F));
                let sign = W::splat(0).sub_bytes(v.and(W::splat(1)));
                let v = magnitude
                    .xor(sign)
                    .and(W::of(&k.residual))
                    .mul_low(W::of(&k.align));
                let v = W::of_words(endpoints).and(W::of(&k.keep)).add_bytes(v);
                let endpoints = v.shuffle(W::of(&k.copy));

                let indices = k.indices.next(record, W::of_words(indices));

                let (a, b) = ring[i & 255].split_at_mut(4);
                endpoints.store_words(a.try_into().expect("half a state"));
                indices.store_words(b.try_into().expect("half a state"));

                let v = endpoints.and(W::of(&k.field));
                let v = v.add_halves(v.and(W::of(&FIRST_OF_TWO)).mul_low(W::of(&k.join_8)));
                let v = v
                    .shift_right_words(W::of(&k.down_16))
                    .join_halves(W::of(&k.join_16));
                let v = v.add_words(v.mul_words(W::of(&k.join_32)));
                let v = v.shift_right_words(W::of(&k.down_32)).and(W::of(&k.bits));
                let low = v.shift_left_words(W::of(&k.low));
                let high = v
                    .shift_left_words(W::of(&k.high))
                    .or(v.shift_right_words(W::of(&k.over)));

                let [index_low, index_high] = k.indices.pack(indices, &code.anchors);
                let (low, high) = (low.or(index_low), high.or(index_high));

                let red = endpoints.shift_left_words(W::of(&k.pbit_top)).low();
                let p = red.tops() & k.pbits;
                let p = u64::from(p | p >> k.pbit_gap).rotate_left(k.pbit_at);
                let [l0, l1] = low.low().or(low.high()).words();
                let [h0, h1] = high.low().or(high.high()).words();
                let low = l0 | l1 | code.header[0] | p & k.pbit_halves[0];
                let high = h0 | h1 | code.header[1] | p & k.pbit_halves[1];
                *block = (u128::from(high) << 64 | u128::from(low)).to_le_bytes();
            }
        }
        undefined
    }
}
