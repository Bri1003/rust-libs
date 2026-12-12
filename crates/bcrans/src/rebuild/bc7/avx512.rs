//! The rebuild in registers of 64 bytes, a whole state each.
//!
//! The residual of a byte, zigzag and alignment, is linear over the bits of
//! its symbol, so GFNI makes all of them in one instruction; and the block is
//! a choice of the bits of the state (see [`super::super::avx512`]).

use core::arch::x86_64::*;

use super::{
    super::{
        avx512::{Bits, Line, matrix},
        layout::Layout,
        pixels::{index_residual, index_symbol},
    },
    CODES, Control, INDEX_BITS, ZERO, control_code, endpoint_byte, endpoint_symbol,
};
use crate::format;

/// What the blocks of a kind share.
#[derive(Clone)]
struct Kind {
    /// The symbol of each byte of the state, its residual (a matrix a word),
    /// the bits that count of the reference, and the copies of subset 0.
    symbol: Line,
    residual: Line,
    keep: Line,
    copy: Line,
    /// The first half of the block: the anchors do not move it.
    low: Bits,
}

/// What a control code fixes.
#[derive(Clone)]
struct Code {
    high: Bits,
    header: u64,
    kind: u16,
    undefined: bool,
}

pub(super) struct Tables {
    kinds: Vec<Kind>,
    codes: Box<[Code; CODES]>,
}

fn layout(c: Control) -> Layout {
    Layout::new(&c.fields(), ZERO)
}

impl Kind {
    fn new(c: Control) -> Kind {
        let precision = c.precision().map(u32::from);
        let bits = INDEX_BITS[usize::from(c.mode)].map(u32::from);
        let subsets = c.subsets();
        let mut symbol = [0; 64];
        let mut copy: [u8; 64] = std::array::from_fn(|k| (k % 16) as u8);
        let mut residual = [0; 8];
        let mut keep = [0; 64];
        for ch in 0..4 {
            let p = precision[ch];
            copy[8 * ch + 6..8 * ch + 8].fill(0x80);
            if p == 0 {
                continue;
            }
            residual[ch] = matrix(|v| (format::unzigzag(v) << (8 - p)) as u8);
            keep[8 * ch..8 * ch + 8].fill(!0 << (8 - p));
            for subset in 0..3 {
                for end in 0..2 {
                    let byte = endpoint_byte(subset, ch, end);
                    match endpoint_symbol(subsets, subset, ch, end) {
                        Some(s) => symbol[byte] = s,
                        None => copy[byte] = (endpoint_byte(0, ch, end) % 16) as u8,
                    }
                }
            }
        }
        for set in (0..2).filter(|&set| bits[set] != 0) {
            for even in 0..2 {
                let word = 4 + 2 * set + even;
                residual[word] = matrix(|v| index_residual(v, even == 0, bits[set]));
                keep[8 * word..8 * word + 8].fill(!0 << (8 - bits[set]));
                for k in 0..8 {
                    symbol[8 * word + k] = index_symbol(set, k);
                }
            }
        }
        Kind {
            symbol: Line(symbol),
            residual: Line(std::array::from_fn(|k| {
                residual[k / 8].to_le_bytes()[k % 8]
            })),
            keep: Line(keep),
            copy: Line(copy),
            low: Bits::new(layout(c).from.first_chunk().expect("the first half")),
        }
    }
}

impl Code {
    fn new(c: Control, kind: u16) -> Code {
        let layout = layout(c);
        Code {
            high: Bits::new(layout.from.last_chunk().expect("the second half")),
            header: layout.header_words()[0],
            kind,
            undefined: false,
        }
    }

    fn undefined() -> Code {
        Code {
            high: Bits::new(&[(ZERO as u8, 0); 64]),
            header: 0,
            kind: 0,
            undefined: true,
        }
    }
}

impl Tables {
    pub(super) fn new(controls: &[Option<Control>]) -> Tables {
        let (kinds, codes) = super::by_kind(controls, Kind::new, Code::new, Code::undefined);
        Tables { kinds, codes }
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
) -> bool {
    let mut undefined = false;
    for (i, (block, record)) in out.iter_mut().zip(records).enumerate() {
        let i = first + i;
        let (er, xr) = format::references_of_pair(record);
        let code = &t.codes[control_code(record)];
        undefined |= code.undefined;
        let k = &t.kinds[usize::from(code.kind)];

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
        let symbols = _mm512_permutexvar_epi8(k.symbol.load(), _mm512_castsi256_si512(symbols));
        let residuals = _mm512_gf2p8affine_epi64_epi8::<0>(symbols, k.residual.load());
        let state = _mm512_add_epi8(_mm512_and_si512(reference, k.keep.load()), residuals);
        let state = _mm512_shuffle_epi8(state, k.copy.load());
        // SAFETY: a state is 64 bytes.
        unsafe { _mm512_storeu_si512(ring[i & 255].as_mut_ptr().cast(), state) };

        let low = k.low.of(state) | code.header;
        let high = code.high.of(state);
        block[..8].copy_from_slice(&low.to_le_bytes());
        block[8..].copy_from_slice(&high.to_le_bytes());
    }
    undefined
}
