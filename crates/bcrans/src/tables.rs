//! The constant tables of the format, read from the file the caller supplies.

use std::fmt;

use crate::{
    error::Error,
    model::{MAX_SEGMENTS, MODELS, Model, Models},
    rebuild::{
        bc2::{self, Bc2Dictionary, Bc2Rank},
        bc6h, bc7, bcn, dictionary,
    },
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
    pub(crate) models: Models,
    pub(crate) bc1: bcn::Tables<1>,
    pub(crate) bc2: Option<bcn::Tables<2>>,
    pub(crate) bc3: bcn::Tables<2>,
    pub(crate) bc4: bcn::Tables<1>,
    pub(crate) bc5: bcn::Tables<2>,
    pub(crate) bc6h: bc6h::Tables,
    pub(crate) bc7: bc7::Tables,
}

impl fmt::Debug for Tables {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tables").finish_non_exhaustive()
    }
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn take<const N: usize>(&mut self) -> [u8; N] {
        let (head, rest) = self.0.split_first_chunk().expect("the size was checked");
        self.0 = rest;
        *head
    }

    fn u8(&mut self) -> u8 {
        self.take::<1>()[0]
    }

    fn u16(&mut self) -> u16 {
        u16::from_le_bytes(self.take())
    }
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
        let mut r = Reader(bytes);
        let mut models = Vec::with_capacity(MODELS);
        for m in 0..MODELS {
            let freq: [u16; MAX_SEGMENTS] = std::array::from_fn(|_| r.u16());
            models.push(Model::new(m / 16, freq).map_err(Error::Tables)?);
        }

        let bc1_quads = r.take();
        let bc3_pairs = r.take();
        let bc3_quads = r.take();
        let bc4_pairs = r.take();
        let bc5_pairs = r.take();
        let mut controls = Vec::with_capacity(512);
        for _ in 0..512 {
            controls.push(match r.u16() {
                0 => None,
                w => Some(
                    bc7::Control::from_word(w)
                        .ok_or(Error::Tables("a BC7 control word is no BC7 header"))?,
                ),
            });
        }

        let bc1_dictionary = dictionary(|_| {
            let (ep, ix) = (r.take(), r.take());
            let colour = bcn::colour_state(&ep, &ix);
            Ok([colour.ok_or(Error::Tables("a BC1 dictionary entry is out of range"))?])
        })?;
        let bc3_dictionary = dictionary(|_| {
            let (colour, alpha) = (r.take(), r.take());
            let alpha = bcn::alpha_state(alpha, &r.take());
            let colour = bcn::colour_state(&colour, &r.take());
            alpha
                .zip(colour)
                .map(|(alpha, colour)| [alpha, colour])
                .ok_or(Error::Tables("a BC3 dictionary entry is out of range"))
        })?;
        let bc4_dictionary = dictionary(|_| {
            let alpha = bcn::alpha_state(r.take(), &r.take());
            Ok([alpha.ok_or(Error::Tables("a BC4 dictionary entry is out of range"))?])
        })?;
        let bc5_dictionary = dictionary(|_| {
            let (red, green) = (r.take(), r.take());
            let red = bcn::alpha_state(red, &r.take());
            let green = bcn::alpha_state(green, &r.take());
            red.zip(green)
                .map(|(red, green)| [red, green])
                .ok_or(Error::Tables("a BC5 dictionary entry is out of range"))
        })?;

        let bc6h_dictionary = dictionary(|_| {
            // The endpoint entry's mode byte plays no part in decoding.
            r.u8();
            let e: [u16; 12] = std::array::from_fn(|_| r.u16());
            let wide = match r.u8() {
                1..=10 => false,
                11..=14 => true,
                _ => return Err(Error::Tables("a BC6H dictionary entry has no mode")),
            };
            let ix: [i16; 16] = std::array::from_fn(|_| r.u16().cast_signed());
            let limit = if wide { 8 } else { 4 };
            if ix.iter().any(|v| !(-limit..limit).contains(v)) {
                return Err(Error::Tables("a BC6H dictionary entry is out of range"));
            }
            // The entry holds the channels of an endpoint together, and its
            // indices as wide as its mode has them.
            let endpoints = std::array::from_fn(|c| std::array::from_fn(|k| e[3 * k + c]));
            let indices = ix.map(|v| if wide { v as i8 } else { v as i8 * 2 });
            Ok(bc6h::state(&endpoints, &indices))
        })?;

        let bc7_dictionary = dictionary(|_| {
            let word = r.u16();
            let rows: [u16; 24] = std::array::from_fn(|_| r.u16());
            let bits: [u8; 2] = r.take();
            let ix: [u16; 32] = std::array::from_fn(|_| r.u16());
            if rows.iter().any(|v| v & 0xFF != 0) || bits.iter().any(|&b| b > 4) {
                return Err(Error::Tables("a BC7 dictionary entry is out of range"));
            }
            let state = bc7::State {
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
            };
            Ok(state.words())
        })?;
        debug_assert!(r.0.is_empty());
        Ok(Tables {
            models: Models::new(models),
            bc1: bcn::Tables::new([0; 64], bc1_quads, bc1_dictionary),
            bc2: None,
            bc3: bcn::Tables::new(bc3_pairs, bc3_quads, bc3_dictionary),
            bc4: bcn::Tables::new(bc4_pairs, [0; 256], bc4_dictionary),
            bc5: bcn::Tables::new(bc5_pairs, [0; 256], bc5_dictionary),
            bc6h: bc6h::Tables::new(bc6h_dictionary),
            bc7: bc7::Tables::new(controls, bc7_dictionary),
        })
    }

    /// Adds BC2's rank table and dictionary, which the table file lacks. They
    /// are as ports keep them: the rank table maps a quadrant rank to the
    /// position residuals of its pixels TL, TR, BL, BR, and an entry is 16
    /// alpha values held 8 below the stored ones, R0 G0 B0 R1 G1 B1, and 16
    /// positions on the colour line. Without them BC2 chunks are refused.
    pub fn with_bc2(mut self, rank: &Bc2Rank, dictionary: &Bc2Dictionary) -> Result<Tables, Error> {
        self.bc2 = Some(bc2::tables(rank, dictionary)?);
        Ok(self)
    }
}
