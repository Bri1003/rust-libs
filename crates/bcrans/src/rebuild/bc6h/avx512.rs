//! The rebuild in registers of 64 bytes, a whole state each, as that of BC7 (see
//! [`super::super::bc7`]).

use core::arch::x86_64::*;

use super::{
    super::{
        avx512::{Bits, Line, matrix},
        pixels::{index_byte, index_residual, index_symbol},
    },
    Control, MODES, REGIONS, endpoint_byte,
};
use crate::format;

/// What the blocks of a mode share.
struct Mode {
    /// The shifts that align the residuals to the top, the bits that count of the
    /// sum, and the copies a mode with one region leaves, shuffle and shifts.
    align: Line,
    keep: Line,
    copy: Line,
    up: Line,
    /// The first half of the block: the partition does not move it.
    low: Bits,
    header: u64,
}

/// What a mode and a partition fix.
struct Code {
    high: Bits,
    header: u64,
}

pub(super) struct Tables {
    modes: Vec<Mode>,
    /// Those of a mode one after another.
    codes: Vec<Code>,
    residuals: Residuals,
}

/// A vector of halves: `fields` for the endpoints and `indices` for the indices.
fn halves(fields: impl Fn(usize, usize) -> u16, indices: u16) -> Line {
    let half = |k| match k {
        0..12 => fields(k / 4, k % 4),
        16..24 => indices,
        _ => 0,
    };
    Line(std::array::from_fn(|k| half(k / 2).to_le_bytes()[k % 2]))
}

impl Mode {
    fn new(mode: usize) -> Mode {
        let c = Control { mode, partition: 0 };
        let copies = c.copies();
        let bits = c.index_bits();
        let mut copy: [u8; 64] = std::array::from_fn(|k| (k % 16) as u8);
        for (k, byte) in copy.iter_mut().enumerate().take(24) {
            *byte = (endpoint_byte(k / 8, copies[k / 8][k % 8 / 2].0) % 16 + k % 2) as u8;
        }
        let layout = c.layout();
        Mode {
            align: halves(|ch, e| 16 - c.endpoint_bits(ch, e) as u16, 4 - bits as u16),
            keep: halves(
                |ch, e| !0 << (16 - c.endpoint_bits(ch, e)),
                0x0101 * (0xFF & 0xFF << (8 - bits)),
            ),
            copy: Line(copy),
            up: halves(|ch, e| copies[ch][e].1 as u16, 0),
            low: Bits::new(layout.from.first_chunk().expect("the first half")),
            header: layout.header_words()[0],
        }
    }
}

/// How the residuals are made of the symbols: a word at a time, each with a matrix
/// for the symbol of E and one for that of O, and then put in their place.
struct Residuals {
    symbols: [Line; 2],
    matrices: [Line; 2],
    place: Line,
}

impl Residuals {
    /// The words: the low and the high bytes of the endpoints 0 and 1, which
    /// interleave two symbols; those of the endpoints 2 and 3; and the indices,
    /// aligned as if all had four bits.
    fn new() -> Residuals {
        let mut symbols = [[0; 64]; 2];
        let mut place = [56; 64];
        for c in 0..3 {
            for e in 0..4 {
                let k = 2 * c + e % 2;
                for high in 0..2 {
                    let word = e / 2 * 2 + high;
                    place[endpoint_byte(c, e) + high] = (8 * word + k) as u8;
                    let lane = (if e < 2 { 2 + 3 * e } else { 8 } + c) as u8;
                    if e < 2 {
                        symbols[0][8 * word + k] = lane;
                        symbols[1][8 * word + k] = lane + 16;
                    } else {
                        symbols[0][8 * word + k] = lane + 16 * (e % 2) as u8;
                    }
                }
            }
        }
        for k in 0..16 {
            symbols[0][32 + k] = index_symbol(0, k % 8);
            place[32 + k] = (32 + k) as u8;
        }
        debug_assert_eq!(index_byte(0, 0), 32);

        // The residual of a field whose bits are `v`.
        let field = |v: u16| v >> 1 ^ 0u16.wrapping_sub(v & 1);
        let spread = |v: u8, odd: u32| {
            (0..8).fold(0u16, |acc, k| acc | u16::from(v >> k & 1) << (2 * k + odd))
        };
        let bytes = |v: u16| v.to_le_bytes();
        let words =
            |words: [u64; 8]| Line(std::array::from_fn(|k| words[k / 8].to_le_bytes()[k % 8]));
        Residuals {
            symbols: symbols.map(Line),
            matrices: [
                words([
                    matrix(|v| bytes(field(spread(v, 0)))[0]),
                    matrix(|v| bytes(field(spread(v, 0)))[1]),
                    matrix(|v| bytes(field(v.into()))[0]),
                    matrix(|v| bytes(field(v.into()))[1]),
                    matrix(|v| index_residual(v, true, 4)),
                    matrix(|v| index_residual(v, false, 4)),
                    0,
                    0,
                ]),
                words([
                    matrix(|v| bytes(field(spread(v, 1)))[0]),
                    matrix(|v| bytes(field(spread(v, 1)))[1]),
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ]),
            ],
            place: Line(place),
        }
    }
}

impl Tables {
    pub(super) fn new() -> Tables {
        let controls = (0..MODES * REGIONS).map(|code| Control {
            mode: code / REGIONS,
            partition: code % REGIONS,
        });
        Tables {
            modes: (0..MODES).map(Mode::new).collect(),
            codes: controls
                .map(|c| {
                    let layout = c.layout();
                    Code {
                        high: Bits::new(layout.from.last_chunk().expect("the second half")),
                        header: layout.header_words()[1],
                    }
                })
                .collect(),
            residuals: Residuals::new(),
        }
    }
}

/// Rebuilds a block a record, as [`super::wide`] does.
#[target_feature(
    enable = "avx512f,avx512bw,avx512vbmi,avx512bitalg,gfni,avx512vl,avx2,popcnt,bmi2"
)]
pub(super) fn rebuild(
    records: &[[[u8; 16]; 2]],
    first: usize,
    ring: &mut [[u64; 8]; 256],
    t: &Tables,
    out: &mut [[u8; 16]],
) {
    let [symbols_e, symbols_o] = [t.residuals.symbols[0].load(), t.residuals.symbols[1].load()];
    let [matrix_e, matrix_o] = [
        t.residuals.matrices[0].load(),
        t.residuals.matrices[1].load(),
    ];
    let place = t.residuals.place.load();
    let tops = halves(|_, _| 0x8000, 0x8080);
    let tops = tops.load();
    for (i, (block, record)) in out.iter_mut().zip(records).enumerate() {
        let i = first + i;
        let (er, xr) = format::references_of_pair(record);
        let (mode, partition) = (usize::from(record[0][15]), usize::from(record[1][15]));
        let m = &t.modes[mode];
        let code = &t.codes[mode * REGIONS + partition];

        ring[i & 255] = [0; 8];
        // SAFETY: a state is 64 bytes and a record 32.
        let (endpoints, indices, symbols) = unsafe {
            (
                _mm512_loadu_si512(ring[i.wrapping_sub(er) & 255].as_ptr().cast()),
                ring[i.wrapping_sub(xr) & 255].as_ptr().cast(),
                _mm256_loadu_si256(record.as_ptr().cast()),
            )
        };
        // SAFETY: as above.
        let reference = unsafe { _mm512_mask_loadu_epi64(endpoints, 0xF0, indices) };

        let symbols = _mm512_castsi256_si512(symbols);
        let e = _mm512_permutexvar_epi8(symbols_e, symbols);
        let o = _mm512_permutexvar_epi8(symbols_o, symbols);
        let e = _mm512_gf2p8affine_epi64_epi8::<0>(e, matrix_e);
        let o = _mm512_gf2p8affine_epi64_epi8::<0>(o, matrix_o);
        let residuals = _mm512_permutexvar_epi8(place, _mm512_xor_si512(e, o));
        let residuals = _mm512_sllv_epi16(residuals, m.align.load());
        // What an index carries into the next stays under the bits that count.
        let state = _mm512_add_epi16(reference, residuals);
        let state = _mm512_and_si512(state, m.keep.load());
        let state = _mm512_shuffle_epi8(state, m.copy.load());
        let state = _mm512_sllv_epi16(state, m.up.load());
        // SAFETY: a state is 64 bytes.
        unsafe { _mm512_storeu_si512(ring[i & 255].as_mut_ptr().cast(), state) };

        let state = _mm512_xor_si512(state, tops);
        let low = m.low.of(state) | m.header;
        let high = code.high.of(state) | code.header;
        block[..8].copy_from_slice(&low.to_le_bytes());
        block[8..].copy_from_slice(&high.to_le_bytes());
    }
}
