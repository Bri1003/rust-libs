//! What the tests and the benchmark share.

#![allow(dead_code, reason = "each of them uses a part")]

use bcrans::{Error, Format};
use fast_bcpack::{encode, format::Mode};

/// The same tables for the two decoders.
pub struct Pair {
    pub theirs: fast_bcpack::Tables,
    pub ours: bcrans::Tables,
}

/// The synthetic table file, with the subset counts of its BC7 dictionary
/// entries (bits 6-7 of their control word) made to vary: the encoder's
/// tables leave them zero.
pub fn table_bytes(seed: u64) -> Vec<u8> {
    let mut bytes = encode::synthetic_tables(seed);
    let first = bytes.len() - 255 * 116;
    for k in 0..255 {
        let at = first + 116 * k;
        bytes[at] |= ((k as u8).wrapping_mul(7).wrapping_add(seed as u8) % 4) << 6;
    }
    bytes
}

pub fn pair(seed: u64) -> Pair {
    pair_of(&table_bytes(seed), seed)
}

pub fn pair_of(bytes: &[u8], seed: u64) -> Pair {
    let (rank, dictionary) = encode::synthetic_bc2(seed);
    Pair {
        theirs: fast_bcpack::Tables::parse(bytes)
            .and_then(|t| t.with_bc2(&rank, &dictionary))
            .expect("their tables"),
        ours: bcrans::Tables::parse(bytes)
            .and_then(|t| t.with_bc2(&rank, &dictionary))
            .expect("our tables"),
    }
}

/// Each with its BC number and the bytes of a block.
pub const MODES: [(Mode, u8, usize); 7] = [
    (Mode::Bc1, 1, 8),
    (Mode::Bc2, 2, 16),
    (Mode::Bc3, 3, 16),
    (Mode::Bc4, 4, 8),
    (Mode::Bc5, 5, 16),
    (Mode::Bc6h, 6, 16),
    (Mode::Bc7, 7, 16),
];

pub fn format(bc: u8) -> Format {
    Format::try_from(bc).expect("a BC number")
}

/// What fast-bcpack says of the stream that bcrans judged: it also refuses one
/// with anything but zeros after it, of which bcrans tells where it ends.
pub fn verdict(ours: &Result<usize, Error>, stream: &[u8]) -> bool {
    ours.as_ref()
        .is_ok_and(|&end| stream[end..].iter().all(|&b| b == 0))
}
