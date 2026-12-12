//! A CPU decoder for BCPack, the entropy codec that the decompression unit of
//! the Xbox Series consoles applies to block-compressed textures.
//!
//! A chunk of a BCPack stream is one byte stream shared by 12 to 16 rANS lanes
//! (the `decoder` module of Microsoft's silicon-rans design, one lane per field
//! of the block). The lanes decode to symbols that, with the format's constant
//! tables, rebuild BC1 to BC7 blocks.
//!
//! The crate holds none of those tables: the caller supplies them as one file,
//! [`Tables::parse`] reads it, and [`decode()`] unpacks a chunk. [`decode_many`]
//! unpacks several at a time, which is faster. BC2 has a rank table and a
//! dictionary that the file lacks: [`Tables::with_bc2`] adds them.
//!
//! ```no_run
//! use bcrans::Format;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let tables = bcrans::Tables::parse(&std::fs::read("tables.bin")?)?;
//! let chunk = std::fs::read("chunk.bin")?;
//! let mut blocks = vec![0u8; 4096 * Format::Bc7.block_bytes()];
//! bcrans::decode(Format::Bc7, &chunk, &mut blocks, &tables)?;
//! # Ok(())
//! # }
//! ```

mod decode;
mod error;
mod format;
mod lanes;
mod model;
mod rebuild;
mod simd;
mod tables;

pub use error::Error;
pub use format::Format;
pub use rebuild::bc2::{Bc2Dictionary, Bc2Rank};
pub use tables::{TABLES_SIZE, Tables};

use simd::Level;

/// The crate's version. Decoded blocks depend on it and on the tables alone, so
/// the two can key a cache of them.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Unpacks `chunk`, a stream of `format`, into `out`, whose length gives the
/// block count, and returns how many bytes of `chunk` the stream has: what
/// follows them is not looked at. On an error the blocks in `out` are of no
/// use. BC2 needs [`Tables::with_bc2`].
///
/// The memory it works in is fixed, whatever the sizes of `chunk` and `out`.
pub fn decode(
    format: Format,
    chunk: &[u8],
    out: &mut [u8],
    tables: &Tables,
) -> Result<usize, Error> {
    decode_on(Path::Best, format, chunk, out, tables)
}

/// A chunk of [`decode_many`]: what [`decode()`] takes.
#[derive(Debug)]
pub struct Request<'a> {
    /// The format of its blocks.
    pub format: Format,
    /// The stream of the chunk.
    pub chunk: &'a [u8],
    /// Where its blocks go; its length gives the block count.
    pub out: &'a mut [u8],
}

/// [`decode()`] on several chunks, two or four of them at a time: the lanes of a
/// chunk are one chain of clocks, and the clocks of other chunks fill what it
/// waits for. Each chunk is decoded as it would be alone, and gets its own
/// result, in the order of `requests`. A request needs no relation to the
/// others.
pub fn decode_many(requests: &mut [Request<'_>], tables: &Tables) -> Vec<Result<usize, Error>> {
    decode_many_on(Path::Best, requests, tables)
}

/// The code a chunk is decoded with. Every path gives the same result; the
/// choice is there for the tests and the benchmarks to compare them.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Path {
    /// The widest path the CPU has.
    Best,
    /// What the compiler makes for any CPU of the target.
    Portable,
    /// SSE4.1.
    Sse41,
    /// AVX2.
    Avx2,
    /// AVX-512 as Ice Lake and Zen 4 have it, up to VBMI2 and GFNI.
    Avx512,
    /// NEON.
    Neon,
}

impl Path {
    pub(crate) const WIDEST_FIRST: [Path; 5] = [
        Path::Avx512,
        Path::Avx2,
        Path::Sse41,
        Path::Neon,
        Path::Portable,
    ];

    /// The paths the CPU has, the widest first.
    #[doc(hidden)]
    pub fn all() -> impl Iterator<Item = Path> {
        Path::WIDEST_FIRST
            .into_iter()
            .filter(|&path| Level::of(path).is_some())
    }
}

/// [`decode()`] on a path of the caller's choosing, which the CPU must have.
#[doc(hidden)]
pub fn decode_on(
    path: Path,
    format: Format,
    chunk: &[u8],
    out: &mut [u8],
    tables: &Tables,
) -> Result<usize, Error> {
    let level = Level::of(path).expect("a path the CPU has");
    let mut result = Ok(0);
    let mut requests = [Request { format, chunk, out }];
    decode::decode_all(level, &mut requests, tables, |_, r| result = r);
    result
}

/// [`decode_many`] on a path of the caller's choosing, which the CPU must have.
#[doc(hidden)]
pub fn decode_many_on(
    path: Path,
    requests: &mut [Request<'_>],
    tables: &Tables,
) -> Vec<Result<usize, Error>> {
    let level = Level::of(path).expect("a path the CPU has");
    let mut results = vec![Ok(0); requests.len()];
    decode::decode_all(level, requests, tables, |i, r| results[i] = r);
    results
}
