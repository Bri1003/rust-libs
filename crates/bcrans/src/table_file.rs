//! The constant tables of the format, read from the file the caller supplies.

use std::fmt;

use crate::{
    bc1, bc2, bc6h, bc7,
    bcn::{self, Layout, State as BcnState},
    error::Error,
    model::{MAX_SEGMENTS, MODELS, Model, ModelSet},
};

const DICTIONARY: usize = 255;
/// Bytes of a dictionary entry of BC6H.
const BC6H_ENTRY: usize = 25 + 33;

/// Bytes of a table file.
pub const TABLES_SIZE: usize = MODELS * MAX_SEGMENTS * 2
    + 256
    + 64
    + 256
    + 64
    + 64
    + 512 * 2
    + DICTIONARY * (6 + 16 + 8 + 32 + 2 + 16 + 4 + 32 + BC6H_ENTRY + 50 + 66);

/// The format's constant tables, which every decode reads: the segment
/// frequencies of the rANS models, the rank tables that expand index symbols,
/// the BC7 control codes, and the dictionaries that stand in for the blocks
/// before a chunk. Build it once and share it between threads.
pub struct Tables {
    pub(crate) models: ModelSet,
    pub(crate) bc1: bc1::Tables,
    pub(crate) bcn: [bcn::Tables; 3],
    pub(crate) bc6h: bc6h::Tables,
    pub(crate) bc7: bc7::Tables,
    pub(crate) bc2: Option<bc2::Tables>,
}

impl fmt::Debug for Tables {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tables").finish_non_exhaustive()
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn take<const N: usize>(&mut self) -> [u8; N] {
        let head = &self.bytes[self.at..self.at + N];
        self.at += N;
        head.try_into().expect("N bytes")
    }

    fn u8(&mut self) -> u8 {
        self.take::<1>()[0]
    }

    fn u16(&mut self) -> u16 {
        u16::from_le_bytes(self.take())
    }

    fn i16(&mut self) -> i16 {
        i16::from_le_bytes(self.take())
    }
}

fn dictionary_entry_error(layout: &Layout) -> Error {
    Error::Tables(match layout.mode {
        crate::format::Mode::Bc3 => "a BC3 dictionary entry is out of range",
        crate::format::Mode::Bc4 => "a BC4 dictionary entry is out of range",
        _ => "a BC5 dictionary entry is out of range",
    })
}

impl Tables {
    /// Reads the table file: 128 models of 9 `u16` segment frequencies (alphabet
    /// index major, then model), which must sum to one; the rank tables (BC1
    /// 256 bytes, BC3 alpha 64 and colour 256, BC4 64, BC5 64); 512 `u16` BC7
    /// control words, 0 for an unused code; then 255 dictionary entries per
    /// format, a format after another: BC1 6 + 16 bytes, BC3 8 + 32, BC4
    /// 2 + 16, BC5 4 + 32, BC6H (`u8` mode, 12 `u16`, `u8` mode, 16 `i16`), BC7
    /// (`u16` control, 24 `u16`, 2 bytes, 32 `i16`). Little-endian, no padding.
    pub fn parse(bytes: &[u8]) -> Result<Tables, Error> {
        if bytes.len() != TABLES_SIZE {
            return Err(Error::Tables("the table file has the wrong size"));
        }
        let mut r = Reader { bytes, at: 0 };
        let mut models = Vec::with_capacity(MODELS);
        for m in 0..MODELS {
            let freq: [u16; MAX_SEGMENTS] = std::array::from_fn(|_| r.u16());
            models.push(Model::new(m / 16, freq).map_err(Error::Tables)?);
        }

        let rank1: [u8; 256] = r.take();
        let rank3_alpha: [u8; 64] = r.take();
        let rank3_colour: [u8; 256] = r.take();
        let ranks = [rank3_alpha, r.take(), r.take()];
        let mut control = vec![None; 512];
        for c in &mut control {
            *c = match r.u16() {
                0 => None,
                w => Some(
                    bc7::Control::from_word(w)
                        .ok_or(Error::Tables("a BC7 control word is no BC7 header"))?,
                ),
            };
        }

        let mut bc1_dictionary = Vec::with_capacity(DICTIONARY);
        for _ in 0..DICTIONARY {
            let (e, p) = (r.take::<6>(), r.take::<16>());
            let wide = e.iter().zip([5, 6, 5, 5, 6, 5]).any(|(&v, w)| v >> w != 0);
            if wide || p.iter().any(|&p| p > 3) {
                return Err(Error::Tables("a BC1 dictionary entry is out of range"));
            }
            bc1_dictionary.push((e, p));
        }
        let bc1 = bc1::Tables {
            quads: std::array::from_fn(|s| std::array::from_fn(|k| rank1[s] >> (2 * k) & 3)),
            dictionary: bc1_dictionary,
        };

        let mut tables = Vec::with_capacity(3);
        for (layout, rank) in [&bcn::BC3, &bcn::BC4, &bcn::BC5].into_iter().zip(ranks) {
            let mut dictionary = Vec::with_capacity(DICTIONARY);
            for _ in 0..DICTIONARY {
                let mut st = BcnState::default();
                let n = layout.endpoints();
                st.ep[..n].fill_with(|| r.u8());
                // BC3 stores the colour endpoints before the alpha ones.
                if layout.colour_ix != 0 {
                    st.ep.rotate_right(2);
                }
                st.ix[..layout.indices()].fill_with(|| r.u8());
                let wide = (0..n).any(|j| u32::from(st.ep[j]) >> layout.ep_bits[j] != 0)
                    || (0..layout.indices()).any(|p| u32::from(st.ix[p]) >> layout.ix_bits(p) != 0);
                if wide {
                    return Err(dictionary_entry_error(layout));
                }
                dictionary.push(st);
            }
            let quads = (layout.colour_ix != 0).then_some(&rank3_colour);
            tables.push(bcn::Tables::new(layout, &rank, quads, &dictionary));
        }
        let bcn: [bcn::Tables; 3] = tables.try_into().ok().expect("three modes");

        let mut ring = Box::new([bc6h::Predictors::default(); 256]);
        // The first entry stands for the block -1: slot 255, until a block takes it.
        for k in 0..DICTIONARY {
            // The endpoint entry's mode byte plays no part in decoding.
            r.u8();
            let e: [u16; 12] = std::array::from_fn(|_| r.u16());
            let wide = match r.u8() {
                1..=10 => false,
                11..=14 => true,
                _ => return Err(Error::Tables("a BC6H dictionary entry has no mode")),
            };
            let ix: [i16; 16] = std::array::from_fn(|_| r.i16());
            let limit = if wide { 8 } else { 4 };
            if ix.iter().any(|v| !(-limit..limit).contains(v)) {
                return Err(Error::Tables("a BC6H dictionary entry is out of range"));
            }
            ring[DICTIONARY - k] = bc6h::Predictors {
                // The entry holds the channels of an endpoint together; the
                // rebuild keeps an endpoint's channels apart.
                endpoints: std::array::from_fn(|j| e[3 * (j % 4) + j / 4]),
                // The decoder keeps positions four bits wide.
                indices: ix.iter().enumerate().fold(0, |acc, (p, &v)| {
                    acc | (u64::from((if wide { v } else { v * 2 }) as u16) & 15) << (4 * p)
                }),
            };
        }

        let mut dictionary = Vec::with_capacity(DICTIONARY);
        for _ in 0..DICTIONARY {
            let word = r.u16();
            let rows: [u16; 24] = std::array::from_fn(|_| r.u16());
            let bits: [u8; 2] = r.take();
            let ix: [u16; 32] = std::array::from_fn(|_| r.u16());
            if rows.iter().any(|v| v & 0xFF != 0) || bits.iter().any(|&b| b > 4) {
                return Err(Error::Tables("a BC7 dictionary entry is out of range"));
            }
            dictionary.push(bc7::State {
                // An entry without a subset count builds on its first row alone.
                subsets: ((word & 0xFF) >> 6).max(1) as u8,
                ep: std::array::from_fn(|row| {
                    std::array::from_fn(|c| (rows[8 * row + c] >> 8) as u8)
                }),
                ix: std::array::from_fn(|set| {
                    let b = bits[set];
                    std::array::from_fn(|p| match b {
                        0 => 0,
                        b => ((ix[16 * set + p] as u8) & ((1 << b) - 1)) << (4 - b),
                    })
                }),
            });
        }
        debug_assert_eq!(r.at, TABLES_SIZE);
        Ok(Tables {
            models: ModelSet::new(&models),
            bc1,
            bcn,
            bc6h: bc6h::Tables { ring },
            bc7: bc7::Tables::new(control, dictionary),
            bc2: None,
        })
    }

    /// Adds BC2's rank table and dictionary, which the table file lacks. They
    /// are as ports keep them: the rank table maps a quadrant rank to the
    /// position residuals of its pixels TL, TR, BL, BR, and an entry is 16
    /// alpha values held 8 below the stored ones, R0 G0 B0 R1 G1 B1, and 16
    /// positions on the colour line. Without them BC2 chunks are refused.
    pub fn with_bc2(
        mut self,
        rank: &bc2::Rank,
        dictionary: &bc2::Dictionary,
    ) -> Result<Tables, Error> {
        self.bc2 = Some(bc2::Tables::new(rank, dictionary)?);
        Ok(self)
    }
}
