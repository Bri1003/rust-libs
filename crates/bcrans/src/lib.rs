//! A CPU decoder for BCPack, the entropy codec that the decompression unit of
//! the Xbox Series consoles applies to block-compressed textures.
//!
//! A chunk of a BCPack stream is one byte stream shared by 12 or 16 rANS lanes
//! (the `decoder` module of Microsoft's silicon-rans design, one lane per field
//! of the block). The lanes decode to symbols that, with the format's constant
//! tables, rebuild BC1, BC3, BC4, BC5 and BC7 blocks.
//!
//! The crate holds none of those tables: the caller supplies them as one file,
//! [`Tables::parse`] reads it, and [`decode`] unpacks a chunk.
//!
//! ```no_run
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let tables = bcrans::Tables::parse(&std::fs::read("tables.bin")?)?;
//! let chunk = std::fs::read("chunk.bin")?;
//! let mut blocks = vec![0u8; 4096 * 16]; // 16 bytes a block for BC7; 8 for BC1 and BC4
//! bcrans::decode(7, &chunk, &mut blocks, &tables)?;
//! # Ok(())
//! # }
//! ```

mod bc1;
mod bc7;
mod bcn;
mod engine;
mod error;
mod format;
mod model;
mod table_file;

pub use error::Error;
pub use table_file::{TABLES_SIZE, Tables};

use format::{Mode, Records};

/// The crate's version. Decoded blocks depend on it and on the tables alone, so
/// the two can key a cache of them.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Unpacks `chunk`, a stream of BC format `bc` (1, 3, 4, 5 or 7), into
/// `out`, whose length gives the block count. Zero padding may follow the
/// stream; a stream that runs out, or is followed by anything else, is an
/// error. `out` is left untouched on an error.
pub fn decode(bc: u8, chunk: &[u8], out: &mut [u8], tables: &Tables) -> Result<(), Error> {
    thread_local! {
        static SCRATCH: std::cell::RefCell<Scratch> = const { std::cell::RefCell::new(Scratch::new()) };
    }
    SCRATCH.with(|s| decode_in(&mut s.borrow_mut(), bc, chunk, out, tables))
}

/// Working memory of [`decode_in`]: sixteen bytes per element of the chunk
/// being decoded, kept between calls so that a stream of chunks does not
/// ask the system for fresh pages each time.
#[derive(Debug, Default)]
pub struct Scratch {
    records: Vec<u8>,
}

impl Scratch {
    /// Empty working memory; it grows to the largest chunk it is used on.
    pub const fn new() -> Scratch {
        Scratch {
            records: Vec::new(),
        }
    }
}

/// [`decode`] with working memory of the caller's, to be reused.
pub fn decode_in(
    scratch: &mut Scratch,
    bc: u8,
    chunk: &[u8],
    out: &mut [u8],
    tables: &Tables,
) -> Result<(), Error> {
    decode_with(scratch, bc, chunk, out, tables, Path::Best)
}

/// The code a chunk is decoded with: the vector registers of the CPU, or one
/// of the paths below them. Every path gives the same result; the others are
/// there for the tests and the benchmarks to compare.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Path {
    /// The widest path the CPU has.
    Best,
    /// Clock by clock, a lane at a time.
    Scalar,
    /// Sixteen lanes in AVX2 registers.
    Avx2,
    /// The same on AVX-512 registers.
    Avx512,
}

impl Path {
    /// Whether the CPU has what the path needs.
    #[doc(hidden)]
    pub fn supported(self) -> bool {
        engine::supported(self)
    }
}

/// [`decode`] on a path of the caller's choosing.
#[doc(hidden)]
pub fn decode_on(
    path: Path,
    scratch: &mut Scratch,
    bc: u8,
    chunk: &[u8],
    out: &mut [u8],
    tables: &Tables,
) -> Result<(), Error> {
    decode_with(scratch, bc, chunk, out, tables, path)
}

fn decode_with(
    scratch: &mut Scratch,
    bc: u8,
    chunk: &[u8],
    out: &mut [u8],
    tables: &Tables,
    path: Path,
) -> Result<(), Error> {
    let mode = Mode::from_bc(bc).ok_or(Error::UnsupportedFormat(bc))?;
    let block_bytes = mode.block_bytes();
    let blocks = out.len() / block_bytes;
    let target = blocks * mode.symbols_per_block();
    if out.is_empty() || !out.len().is_multiple_of(block_bytes) || target > (u32::MAX / 2) as usize
    {
        return Err(Error::OutputSize {
            len: out.len(),
            block_bytes,
        });
    }
    let alphabet_bits = mode.alphabet_bits();
    if scratch.records.len() < target * 16 {
        scratch.records.resize(target * 16, 0);
    }
    let symbols = &mut scratch.records[..target * 16];
    let consumed = engine::decode(&tables.models, alphabet_bits, target, chunk, symbols, path)?;
    if chunk[consumed..].iter().any(|&b| b != 0) {
        return Err(Error::TrailingBytes);
    }
    let records = Records::new(symbols);
    match mode {
        Mode::Bc1 => bc1::assemble(&records, &tables.bc1, out),
        Mode::Bc3 => bcn::assemble(&records, &tables.bcn[0], out),
        Mode::Bc4 => bcn::assemble(&records, &tables.bcn[1], out),
        Mode::Bc5 => bcn::assemble(&records, &tables.bcn[2], out),
        Mode::Bc7 => {
            bc7::validate(&records, &tables.bc7)?;
            bc7::assemble(&records, &tables.bc7, out);
        }
    }
    Ok(())
}
