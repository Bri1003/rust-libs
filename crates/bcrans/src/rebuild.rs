//! The blocks of a chunk, rebuilt from the symbols of its lanes.
//!
//! Every format does the same: a block's *state*, its endpoint fields and its
//! index positions, is the state of an earlier block plus the residuals in the
//! record, field by field; the block is the state's fields in the order of the
//! format. The endpoints and the indices have a reference each (see
//! [`crate::format`]).

#[cfg(target_arch = "x86_64")]
mod avx512;
pub(crate) mod bc2;
pub(crate) mod bc6h;
pub(crate) mod bc7;
pub(crate) mod bcn;
mod layout;
mod pixels;

use bc2::Bc2;
use bcn::{Bc1, Bc3, Bc4, Bc5};

use crate::{Request, error::Error, format::Format, simd::Level, tables::Tables};

/// The states a block can refer to: those of the 255 blocks before it, block
/// `i` in slot `i % 256`. A chunk starts with the entries of the dictionary
/// in the place of the blocks before its first.
///
/// A distance of 0 is the zero state, and the slot it names is the block's own:
/// so it is zeroed before the block is rebuilt, and no reference is special.
#[repr(C, align(64))]
pub(crate) struct Ring([u64; 256 * 8]);

impl Ring {
    pub(crate) const fn new() -> Ring {
        Ring([0; 256 * 8])
    }

    /// The slots for states of `W` words, up to 8.
    fn slots<const W: usize>(&mut self) -> &mut [[u64; W]; 256] {
        let (slots, _) = self.0.as_chunks_mut();
        slots.first_chunk_mut().expect("256 slots of up to 8 words")
    }

    fn start<const W: usize>(&mut self, dictionary: &[[u64; W]; 256]) {
        *self.slots() = *dictionary;
    }
}

/// The endpoints and the indices of a state of BC6H or of BC7.
#[inline(always)]
fn halves(state: &[u64; 8]) -> &[[u64; 4]; 2] {
    state.as_chunks().0.try_into().expect("two halves")
}

/// The words of a state of BC6H or of BC7.
fn words(bytes: &[u8; 64]) -> [u64; 8] {
    let (words, _) = bytes.as_chunks();
    std::array::from_fn(|w| u64::from_le_bytes(words[w]))
}

/// The ring a chunk starts with: entry `k` of the dictionary stands for the
/// block -1 - k, so it is in slot 255 - k; slot 0 is for the first block.
pub(crate) fn dictionary<const W: usize>(
    mut entry: impl FnMut(usize) -> Result<[u64; W], Error>,
) -> Result<Box<[[u64; W]; 256]>, Error> {
    let mut slots = Box::new([[0; W]; 256]);
    for k in 0..255 {
        slots[255 - k] = entry(k)?;
    }
    Ok(slots)
}

/// The blocks of one chunk.
pub(crate) struct Rebuild<'a> {
    level: Level,
    format: Format,
    out: &'a mut [u8],
    /// Blocks rebuilt so far.
    done: usize,
}

impl<'a> Rebuild<'a> {
    pub(crate) fn new(
        level: Level,
        request: &'a mut Request<'_>,
        tables: &Tables,
        ring: &mut Ring,
    ) -> Result<(&'a [u8], Rebuild<'a>), Error> {
        let Request { format, chunk, out } = request;
        let block_bytes = format.block_bytes();
        if out.is_empty() || !out.len().is_multiple_of(block_bytes) {
            return Err(Error::OutputSize {
                len: out.len(),
                block_bytes,
            });
        }
        match format {
            Format::Bc1 => ring.start(&tables.bc1.dictionary),
            Format::Bc2 => ring.start(&tables.bc2.as_ref().ok_or(Error::NoBc2Tables)?.dictionary),
            Format::Bc3 => ring.start(&tables.bc3.dictionary),
            Format::Bc4 => ring.start(&tables.bc4.dictionary),
            Format::Bc5 => ring.start(&tables.bc5.dictionary),
            Format::Bc6h => ring.start(&tables.bc6h.dictionary),
            Format::Bc7 => ring.start(&tables.bc7.dictionary),
        }
        let rebuild = Rebuild {
            level,
            format: *format,
            out,
            done: 0,
        };
        Ok((chunk, rebuild))
    }

    /// The widths of the lanes' symbols (see [`Format::alphabets`]), and how
    /// many each lane makes.
    pub(crate) fn lanes(&self) -> (&'static [u8], usize) {
        let blocks = self.out.len() / self.format.block_bytes();
        (
            self.format.alphabets(),
            blocks * self.format.symbols_per_block(),
        )
    }

    /// Rebuilds the next blocks, as many as `records` has whole, and returns how
    /// many records that took.
    pub(crate) fn blocks(
        &mut self,
        records: &[[u8; 16]],
        ring: &mut Ring,
        tables: &Tables,
    ) -> Result<usize, Error> {
        let (level, first) = (self.level, self.done);
        let out = &mut self.out[first * self.format.block_bytes()..];
        let undefined = |block| Error::Control {
            block: first + block,
        };
        match self.format {
            Format::Bc1 => {
                bcn::blocks::<Bc1, 1, 1>(level, records, first, ring, &tables.bc1, out);
            }
            Format::Bc2 => {
                let tables = tables.bc2.as_ref().expect("checked when the chunk started");
                bcn::blocks::<Bc2, 2, 2>(level, records, first, ring, tables, out);
            }
            Format::Bc3 => {
                bcn::blocks::<Bc3, 2, 2>(level, records, first, ring, &tables.bc3, out);
            }
            Format::Bc4 => {
                bcn::blocks::<Bc4, 1, 1>(level, records, first, ring, &tables.bc4, out);
            }
            Format::Bc5 => {
                bcn::blocks::<Bc5, 2, 2>(level, records, first, ring, &tables.bc5, out);
            }
            Format::Bc6h => {
                bc6h::blocks(level, records, first, ring, &tables.bc6h, out).map_err(undefined)?;
            }
            Format::Bc7 => {
                bc7::blocks(level, records, first, ring, &tables.bc7, out).map_err(undefined)?;
            }
        }
        let whole = records.len() / self.format.symbols_per_block();
        self.done += whole;
        Ok(whole * self.format.symbols_per_block())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Rebuilds the blocks of `records` on every level, which must give `want`.
    pub(crate) fn every_level_gives<const W: usize>(
        want: &[u8],
        format: Format,
        records: &[[u8; 16]],
        dictionary: &[[u64; W]; 256],
        blocks: impl Fn(Level, &[[u8; 16]], usize, &mut Ring, &mut [u8]),
    ) {
        let (size, symbols) = (format.block_bytes(), format.symbols_per_block());
        for level in Level::all() {
            let mut ring = Ring::new();
            ring.start(dictionary);
            let mut got = vec![0; want.len()];
            // In two parts: the second goes on from the ring of the first.
            let half = want.len() / size / 2;
            let (a, b) = got.split_at_mut(size * half);
            let (first, second) = records.split_at(symbols * half);
            blocks(level, first, 0, &mut ring, a);
            blocks(level, second, half, &mut ring, b);
            let mut blocks = got.chunks(size).zip(want.chunks(size));
            let differs = blocks.position(|(a, b)| a != b);
            assert_eq!(differs, None, "{format:?} on {level:?}");
        }
    }

    /// A source of bits for the tests: xorshift.
    pub(crate) struct Rng(u64);

    impl Rng {
        pub(crate) fn new(seed: u64) -> Rng {
            Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
        }

        pub(crate) fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            // The low bits are the weak ones.
            self.0.rotate_left(32)
        }

        pub(crate) fn one_in(&mut self, n: u64) -> bool {
            self.next().is_multiple_of(n)
        }
    }
}
